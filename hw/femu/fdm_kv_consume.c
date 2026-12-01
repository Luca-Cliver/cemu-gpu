#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "fdm_kv_writer.h"
#include "fdm_kv_attention.h"
#include "backend/backend.h"

static uint64_t profile_clock(void)
{
    return qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
}

static void mark_ranges(FDMKV_Binding_t *binding, bool payload)
{
    uint32_t count = payload ? binding->mrs->numr : 1;
    for (uint32_t index = 0; index < count; index++) {
        MemoryRange *range = &binding->mrs->mr[index];
        backend_cuda_mark_host_dirty(range->backend, range->addr, range->len);
    }
}

static bool prepare_staging(FDMKV_Binding_t *binding)
{
    FDMKV_Buffer_t *buffer = binding->buffer;
    for (uint32_t index = CEMU_FDM_KV_DATA_MR; index < binding->mrs->numr; index++) {
        MemoryRange *range = &binding->mrs->mr[index];
        /* input 是 Host DMA 的目标；只同步暂存页，不碰另一个槽的 payload。 */
        uint64_t skip = index == CEMU_FDM_KV_DATA_MR ? buffer->input_bytes * buffer->input_slots : 0;
        if (skip > range->len || backend_cuda_prepare_host(range->backend,
                (uint8_t *)range->addr + skip, range->len - skip)) {
            return false;
        }
    }
    return true;
}

static FDMKV_ServiceResult fail_consumer(FDMKV_Binding_t *binding)
{
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        if (binding->buffer->slots[index].state != FDM_KV_SLOT_EMPTY) {
            /* 错误清理不能与尚未结束的 DMA 同时收回槽。 */
            g_mutex_lock(&binding->slot_tasks[index].payload_lock);
            fdm_kv_slot_fail(binding->buffer, index);
            g_mutex_unlock(&binding->slot_tasks[index].payload_lock);
        }
        if (binding->slot_tasks && binding->slot_tasks[index].background) {
            FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
            runtime->task.status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            runtime->task.fdm_io_trace.finished_ns = clock_ns();
            fdm_io_trace_background(&runtime->task, runtime->qid);
            runtime->background = false;
        }
    }
    qatomic_set(&binding->buffer->failed, 1);
    mark_ranges(binding, true);
    fdm_kv_attention_publish_locked(binding);
    binding->failure_notified = true;
    g_cond_broadcast(&binding->aggregate_wake);
    return FDM_KV_SERVICE_IDLE;
}

static void report_drain(FDMKV_Binding_t *binding, const char *stage, uint32_t occupied)
{
    const FDMKV_Buffer_t *buffer = binding->buffer;
    femu_log("FDM KV drain: session=%" PRIu64 " cmd=%" PRIu64 " stage=%s"
             " ingress=%u occupied=%u leases=%u draining=%u sealed=%u"
             " staged=%" PRIu64 " inflight=%" PRIu64 " batches=%" PRIu64
             " bytes=%" PRIu64 "\n",
             buffer->identity.session_id, binding->fragment_drain_request->fdm_trace_command_id,
             stage, binding->ingress_request_count, occupied, buffer->leases,
             buffer->draining, buffer->sealed, buffer->stats.staged_pages,
             buffer->stats.inflight_blocks, buffer->stats.write_batches, buffer->stats.write_bytes);
}

/* 整页已自动入队；最终屏障才封住半页，不能把有洞的页按前缀转置。 */
static bool queue_channel_tails(FDMKV_Binding_t *binding)
{
    FDMKV_Buffer_t *buffer = binding->buffer;
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    for (uint32_t bucket = 0; bucket < buffer->hash_size; bucket++) {
        for (uint32_t index = buffer->page_hash[bucket]; index; index = buffer->staged[index].hash_next) {
            FDMKV_StagedPage_t *page = &buffer->staged[index];
            const FDMKV_Coordinate_t *coord = &page->coordinate;
            if (!coord->transpose_link) {
                continue;
            }
            uint64_t stream = ((uint64_t)coord->batch * geometry->layers + coord->layer) *
                              geometry->heads + coord->head;
            uint64_t accepted = buffer->head_states[stream].accepted;
            if (coord->kind != FDM_KV_TOKEN_K || coord->token >= accepted ||
                accepted - coord->token != page->valid_tokens) {
                return false;
            }
            fdm_kv_queue_transpose(buffer, &binding->channel_queue, index);
        }
    }
    binding->channel_tails_queued = true;
    if (binding->channel_queue.first) {
        g_cond_signal(&binding->channel_wake);
    }
    return true;
}

static FDMKV_ServiceResult consume_with_ingress(FDMKV_Binding_t *binding,
                                              uint64_t now_ns)
{
    FDMKV_Buffer_t *buffer = binding->buffer;
    if (binding->aggregate_stop || fdm_kv_buffer_failed(buffer)) {
        /* 错误也可能在 ingress 锁下发生；在元数据锁下补一次通知，避免漏醒 reader。 */
        bool cleanup = fdm_kv_buffer_failed(buffer) && !binding->failure_notified;
        for (uint32_t index = 0; index < buffer->input_slots; index++) {
            cleanup |= buffer->slots[index].state != FDM_KV_SLOT_EMPTY &&
                       buffer->slots[index].state != FDM_KV_SLOT_FAILED;
        }
        if (cleanup) {
            fail_consumer(binding);
        }
        return binding->aggregate_stop ? FDM_KV_SERVICE_STOP : FDM_KV_SERVICE_IDLE;
    }
    if (!buffer->input_slots || !binding->aggregate_fragment_fn) {
        return fail_consumer(binding);
    }
    NvmeRequest *drain = binding->fragment_drain_request;
    if (drain && drain->fdm_fragment_slot == UINT32_MAX) {
        uint32_t occupied = 0;
        for (uint32_t index = 0; index < buffer->input_slots; index++) {
            occupied += buffer->slots[index].state != FDM_KV_SLOT_EMPTY;
        }
        bool eligible = binding->ingress_request_count == 1 && !buffer->leases && !occupied &&
                        !qatomic_read(&binding->attention_jobs);
        if (eligible && binding->deferred_fragment_fn) {
            if (!binding->channel_queue.first && !binding->channel_tails_queued &&
                !queue_channel_tails(binding)) {
                return fail_consumer(binding);
            }
            if (binding->channel_queue.first) {
                return FDM_KV_SERVICE_IDLE;
            }
        }
        bool trace = drain->fdm_trace_command_id != 0;
        if (trace && (now_ns >= binding->drain_next_report_ns || (eligible && !buffer->draining))) {
            report_drain(binding, !eligible ? "wait-gate" :
                         buffer->draining ? "writeback" : "enter-writer", occupied);
            binding->drain_next_report_ns = now_ns + 5 * NANOSECONDS_PER_SECOND;
        }
        if (eligible) {
            bool starting = !buffer->draining;
            /* DRAIN 不占 input 等 NAND；有洞立即失败，不能把缺数据当末页刷下去。 */
            fdm_kv_lock_owner(&binding->lock_trace, FDM_LOCK_WRITEBACK);
            if (!fdm_kv_writer_drain(binding)) {
                if (trace) {
                    report_drain(binding, "writer-rejected", occupied);
                }
                return fail_consumer(binding);
            }
            if (trace && starting) {
                report_drain(binding, "writer-armed", occupied);
            }
            if (buffer->sealed) {
                if (trace && !drain->fdm_fragment_consumed) {
                    report_drain(binding, "sealed", occupied);
                }
                drain->fdm_fragment_consumed = true;
            }
            return FDM_KV_SERVICE_IDLE;
        }
    }
    /* 每轮最多消费一个命令片段，起点轮转；等待 reader／缺口页的包不能独占算子。 */
    for (uint32_t scanned = 0; scanned < buffer->input_slots; scanned++) {
        uint32_t index = binding->consume_cursor++ % buffer->input_slots;
        FDMKV_InputSlot_t *slot = &buffer->slots[index];
        if (slot->state == FDM_KV_SLOT_RECEIVED) {
            if (fdm_kv_slot_publish(buffer, index, now_ns)) {
                uint64_t trace_id = binding->slot_tasks[index].task.fdm_trace_command_id;
                if (trace_id) {
                    fdm_slot_trace_event(binding, trace_id, index, "ready", NULL);
                }
            }
        }
        if (slot->state != FDM_KV_SLOT_READY) {
            continue;
        }
        if (binding->bank_entries) {
            binding->slot_tasks[index].sealed = true;
            if (binding->slot_tasks[index].appending) {
                /* 最后一次预留的 DMA 可以完成；新到命令只能去另一槽。 */
                continue;
            }
        }
        if (slot->receive->operation == FDM_KV_OP_DRAIN) {
            NvmeRequest *pending = binding->slot_tasks[index].pending;
            if (!pending || pending != binding->fragment_drain_request ||
                !fdm_kv_slot_begin_unordered(buffer, index)) {
                return fail_consumer(binding);
            }
            slot->receive->state = FDM_KV_RX_AGGREGATED;
            if (!fdm_kv_fragment_release(buffer, index)) {
                return fail_consumer(binding);
            }
            pending->fdm_fragment_slot = UINT32_MAX;
            if (pending->fdm_trace_command_id) {
                fdm_slot_trace_event(binding, pending->fdm_trace_command_id, index, "consumed", NULL);
            }
            binding->slot_tasks[index].pending = NULL;
            binding->slot_tasks[index].background = false;
            mark_ranges(binding, false);
            return FDM_KV_SERVICE_PROGRESS;
        }
        fdm_kv_lock_owner(&binding->lock_trace, FDM_LOCK_AGGREGATE);
        MemoryRange *meta = &binding->mrs->mr[CEMU_FDM_KV_META_MR];
        if (backend_cuda_prepare_host(meta->backend, meta->addr, meta->len)) {
            return fail_consumer(binding);
        }
        if (!fdm_kv_slot_begin_unordered(buffer, index)) {
            return fail_consumer(binding);
        }
        struct ubpf_jit_args args = {
            .numr = binding->mrs->numr, .mr_addr = binding->mrs->mr_addr,
            .mr_len = binding->mrs->mr_len, .cparam1 = CEMU_FDM_KV_AGGREGATE_COMMAND,
            .cparam2 = now_ns,
        };
        NvmeRequest *task = binding->slot_tasks ? &binding->slot_tasks[index].task : NULL;
        FdmIoTrace *trace = task ? &task->fdm_io_trace : NULL;
        /* 状态交接已结束，慢路径只持当前槽锁及暂存区元数据锁。 */
        GMutex *payload_lock = &binding->slot_tasks[index].payload_lock;
        g_mutex_lock(payload_lock);
        g_mutex_unlock(&binding->fragment_rx_lock);
        if (!prepare_staging(binding)) {
            g_mutex_unlock(payload_lock);
            g_mutex_lock(&binding->fragment_rx_lock);
            return fail_consumer(binding);
        }
        if (trace && !trace->started_ns) {
            trace->started_ns = now_ns;
            uint64_t trace_id = task->fdm_trace_command_id;
            if (trace_id) {
                fdm_slot_trace_event(binding, trace_id, index, "consume_begin", NULL);
            }
        }
        /* 当前槽已标为 CONSUMING。暂存区仍受元数据锁保护，不允许 writer 或读者看到半次聚合。 */
        uint64_t start = profile_clock();
        uint64_t virtual_start = trace && trace->enabled ? clock_ns() : 0;
        long long result;
        if (binding->deferred_fragment_fn) {
            bool idle = !binding->channel_queue.first;
            result = binding->deferred_fragment_fn(&args, binding->fragment_progress, &binding->channel_queue);
            if (idle && binding->channel_queue.first) {
                g_cond_signal(&binding->channel_wake);
            }
        } else {
            result = binding->aggregate_fragment_fn(&args, binding->fragment_progress);
        }
        uint64_t elapsed = profile_clock() - start;
        uint64_t virtual_elapsed = trace && trace->enabled ? clock_ns() - virtual_start : 0;
        g_mutex_unlock(payload_lock);
        /* 仍是 CONSUMING，不会被复用；回到交接锁后才发布结果、处理 pending。 */
        g_mutex_lock(&binding->fragment_rx_lock);
        if (fdm_kv_buffer_failed(buffer)) {
            return fail_consumer(binding);
        }
        binding->aggregate_calls++;
        binding->aggregate_host_ns += elapsed;
        if (trace && trace->enabled) {
            trace->aggregate_calls++;
            trace->aggregate_host_ns += elapsed;
            trace->aggregate_ns += virtual_elapsed;
        }
        bool changed = result == FDM_KV_AGGREGATE_OK || result == FDM_KV_AGGREGATE_PROGRESS;
        bool valid = result == FDM_KV_AGGREGATE_OK ?
            fdm_kv_fragment_release(buffer, index) :
            ((result == FDM_KV_AGGREGATE_PROGRESS || result == FDM_KV_AGGREGATE_BUSY ||
              result == FDM_KV_AGGREGATE_NO_SPACE || result == FDM_KV_AGGREGATE_WAIT_TIME) &&
             fdm_kv_slot_pause_unordered(buffer, index));
        /* 返回前结束本轮 input 访问。READY 保留片段，EMPTY 才允许最终 CQE。 */
        /* BUSY／NO_SPACE 没有复制 payload，不反复把整个暂存数据区标脏。 */
        if (!valid) {
            return fail_consumer(binding);
        }
        if (result == FDM_KV_AGGREGATE_OK) {
            if (task->fdm_trace_command_id) {
                fdm_slot_trace_event(binding, task->fdm_trace_command_id, index, "consumed", NULL);
            }
            /* 先标记原命令已消费再断开槽引用；槽复用不能丢失该命令的完成事实。 */
            NvmeRequest *pending = binding->slot_tasks[index].pending;
            if (pending) {
                pending->fdm_fragment_consumed = true;
                binding->slot_tasks[index].pending = NULL;
            }
        }
        if (result == FDM_KV_AGGREGATE_OK && task) {
            task->status = NVME_SUCCESS;
            trace->finished_ns = clock_ns();
            fdm_io_trace_background(task, binding->slot_tasks[index].qid);
            binding->slot_tasks[index].background = false;
            if (binding->bank_entries) {
                fdm_kv_bank_advance_locked(binding, index);
            }
        } else if (trace && trace->enabled) {
            trace->retry = result == FDM_KV_AGGREGATE_PROGRESS ? FDM_IO_RETRY_AGGREGATE :
                result == FDM_KV_AGGREGATE_NO_SPACE ? FDM_IO_RETRY_SPACE : FDM_IO_RETRY_BUSY;
            trace->space_retries += result == FDM_KV_AGGREGATE_NO_SPACE;
            trace->busy_retries += result == FDM_KV_AGGREGATE_BUSY;
        }
        g_mutex_unlock(&binding->fragment_rx_lock);
        mark_ranges(binding, changed);
        if (changed || result == FDM_KV_AGGREGATE_NO_SPACE) {
            fdm_kv_writer_wake(binding);
        }
        if (changed && fdm_kv_attention_publish_locked(binding)) {
            g_cond_broadcast(&binding->aggregate_wake);
        }
        g_mutex_lock(&binding->fragment_rx_lock);
        /* 这里不释放 NvmeRequest、不写 CQ；原 poller 完成链负责最后一次引用。 */
        return changed ? FDM_KV_SERVICE_PROGRESS : FDM_KV_SERVICE_IDLE;
    }
    return FDM_KV_SERVICE_IDLE;
}

FDMKV_ServiceResult fdm_kv_consume_step_locked(FDMKV_Binding_t *binding, uint64_t now_ns)
{
    g_mutex_lock(&binding->fragment_rx_lock);
    FDMKV_ServiceResult result = consume_with_ingress(binding, now_ns);
    g_mutex_unlock(&binding->fragment_rx_lock);
    fdm_kv_lock_owner(&binding->lock_trace, FDM_LOCK_OTHER);
    return result;
}

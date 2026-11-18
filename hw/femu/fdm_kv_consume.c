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

bool fdm_kv_rescue_eligible_locked(void *opaque,
                                  const FDMKV_AdmissionDescriptor_t *descriptor)
{
    FDMKV_Binding_t *binding = opaque;
    if (!binding->rescue_reserve_fn || !binding->reorder || binding->aggregate_stop ||
        binding->buffer->failed) {
        return false;
    }
    MemoryRange *meta = &binding->mrs->mr[CEMU_FDM_KV_META_MR];
    if (backend_cuda_prepare_host(meta->backend, meta->addr, meta->len)) {
        binding->buffer->failed = 1;
        fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
        g_cond_broadcast(&binding->aggregate_wake);
        return false;
    }
    struct ubpf_jit_args args = {
        .numr = binding->mrs->numr, .mr_addr = binding->mrs->mr_addr,
        .mr_len = binding->mrs->mr_len,
    };
    long long status = binding->rescue_reserve_fn(&args, binding->reorder, descriptor);
    if (status == FDM_KV_AGGREGATE_OK) {
        /* 回调与 admission 分配槽在同一把锁下执行，额度不会被其他包抢走。 */
        mark_ranges(binding, false);
        return true;
    }
    if (status != FDM_KV_AGGREGATE_BUSY && status != FDM_KV_AGGREGATE_NO_SPACE) {
        binding->buffer->failed = 1;
        fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
        mark_ranges(binding, false);
        g_cond_broadcast(&binding->aggregate_wake);
    }
    return false;
}

static FDMKV_ServiceResult fail_consumer(FDMKV_Binding_t *binding)
{
    fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        if (binding->buffer->slots[index].state != FDM_KV_SLOT_EMPTY) {
            g_assert(!binding->buffer->slots[index].dma_active);
            fdm_kv_slot_fail(binding->buffer, index);
        }
        if (binding->slot_tasks && binding->slot_tasks[index].background) {
            FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
            runtime->task.status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            runtime->task.fdm_io_trace.finished_ns = clock_ns();
            fdm_io_trace_background(&runtime->task, runtime->qid);
            runtime->background = false;
        }
    }
    binding->buffer->failed = 1;
    mark_ranges(binding, true);
    fdm_kv_attention_publish_locked(binding);
    g_cond_broadcast(&binding->aggregate_wake);
    return FDM_KV_SERVICE_IDLE;
}

static FDMKV_ServiceResult consume_drain(FDMKV_Binding_t *binding, uint32_t index)
{
    FDMKV_Buffer_t *buffer = binding->buffer;
    FDMKV_InputSlot_t *slot = &buffer->slots[index];
    if (binding->slot_tasks && !binding->slot_tasks[index].task.fdm_io_trace.started_ns) {
        binding->slot_tasks[index].task.fdm_io_trace.started_ns = clock_ns();
        fdm_slot_trace_event(binding, slot->transfer_id, index, "consume_begin", NULL);
    }
    FDMKV_AdmissionStats stats = fdm_kv_admission_stats(fdm_kv_ingress_admission(binding->ingress));
    if (binding->drain_transfer != slot->transfer_id ||
        binding->ingress_highest_transfer > slot->transfer_id) {
        return fail_consumer(binding);
    }
    /* 使用连续退休前缀，不是最大已完成编号；先到的 DRAIN 不挡住补洞槽消费。 */
    if (stats.retired_prefix != slot->transfer_id - 1 || stats.packets != 1 || buffer->leases) {
        return FDM_KV_SERVICE_IDLE;
    }
    /* 无洞检查统一放在 writer 的首次 drain 中，避免两次扫描整份位图。 */
    if (!fdm_kv_writer_drain(binding)) {
        return fail_consumer(binding);
    }
    if (!buffer->sealed) {
        return FDM_KV_SERVICE_IDLE;
    }
    if (buffer->stats.inflight_blocks || buffer->stats.staged_pages) {
        return fail_consumer(binding);
    }
    for (uint64_t head = 0; head < buffer->layout.head_count; head++) {
        for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            if (buffer->head_states[head].committed[kind] != buffer->head_states[head].accepted) {
                return fail_consumer(binding);
            }
        }
    }
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    uint64_t transfer = slot->transfer_id;
    if (!fdm_kv_admission_pin(admission, transfer)) {
        return fail_consumer(binding);
    }
    if (!fdm_kv_slot_begin_unordered(buffer, index)) {
        bool unpinned = fdm_kv_admission_unpin(admission, transfer);
        g_assert(unpinned);
        return fail_consumer(binding);
    }
    slot->receive->state = FDM_KV_RX_AGGREGATED;
    bool released = fdm_kv_slot_release_unordered(buffer, index);
    bool unpinned = fdm_kv_admission_unpin(admission, transfer);
    g_assert(unpinned);
    if (!released) {
        return fail_consumer(binding);
    }
    fdm_slot_trace_event(binding, transfer, index, "consumed", NULL);
    mark_ranges(binding, false);
    if (binding->slot_tasks) {
        FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
        runtime->task.status = NVME_SUCCESS;
        runtime->task.fdm_io_trace.finished_ns = clock_ns();
        fdm_io_trace_background(&runtime->task, runtime->qid);
        runtime->background = false;
    }
    return FDM_KV_SERVICE_PROGRESS;
}

FDMKV_ServiceResult fdm_kv_consume_step_locked(FDMKV_Binding_t *binding,
                                              uint64_t now_ns)
{
    FDMKV_Buffer_t *buffer = binding->buffer;
    bool fragment_mode = binding->fragment_progress != NULL;
    if (!binding->ingress && !fragment_mode) {
        return FDM_KV_SERVICE_IDLE;
    }
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    if (binding->aggregate_stop || buffer->failed || fdm_kv_admission_stats(admission).failed) {
        bool cleanup = !buffer->failed ||
            (!fragment_mode && !fdm_kv_admission_stats(admission).failed);
        for (uint32_t index = 0; index < buffer->input_slots; index++) {
            cleanup |= buffer->slots[index].state != FDM_KV_SLOT_EMPTY &&
                       buffer->slots[index].state != FDM_KV_SLOT_FAILED;
        }
        if (cleanup) {
            fail_consumer(binding);
        }
        return binding->aggregate_stop ? FDM_KV_SERVICE_STOP : FDM_KV_SERVICE_IDLE;
    }
    if (!buffer->input_slots || (fragment_mode ?
        !binding->aggregate_fragment_fn : (!binding->reorder || !binding->aggregate_reorder_fn))) {
        return fail_consumer(binding);
    }
    if (fragment_mode && binding->fragment_drain_request &&
        binding->fragment_drain_request->fdm_fragment_slot == UINT32_MAX &&
        binding->ingress_request_count == 1 && !buffer->leases) {
        bool empty = true;
        for (uint32_t index = 0; index < buffer->input_slots; index++) {
            empty &= buffer->slots[index].state == FDM_KV_SLOT_EMPTY;
        }
        if (empty) {
            /* DRAIN 不占 input 等 NAND；有洞立即失败，不能把缺数据当末页刷下去。 */
            if (!fdm_kv_writer_drain(binding)) {
                return fail_consumer(binding);
            }
            if (buffer->sealed) {
                binding->fragment_drain_request->fdm_fragment_consumed = true;
            }
            return FDM_KV_SERVICE_IDLE;
        }
    }
    /* 每轮最多一个 chunk，起点轮转；等待 reader／缺口页的包不能独占算子。 */
    for (uint32_t scanned = 0; scanned < buffer->input_slots; scanned++) {
        uint32_t index = binding->consume_cursor++ % buffer->input_slots;
        FDMKV_InputSlot_t *slot = &buffer->slots[index];
        if (slot->state == FDM_KV_SLOT_RECEIVED) {
            if (fdm_kv_slot_publish(buffer, index, now_ns)) {
                uint64_t trace_id = fragment_mode ? binding->slot_tasks[index].task.fdm_ingress_transfer : slot->transfer_id;
                if (!fragment_mode || trace_id) {
                    fdm_slot_trace_event(binding, trace_id, index, "ready", NULL);
                }
            }
        }
        if (slot->state != FDM_KV_SLOT_READY) {
            continue;
        }
        if (fragment_mode && slot->receive->header.operation == FDM_KV_OP_DRAIN) {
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
            if (pending->fdm_ingress_transfer) {
                fdm_slot_trace_event(binding, pending->fdm_ingress_transfer, index, "consumed", NULL);
            }
            binding->slot_tasks[index].pending = NULL;
            binding->slot_tasks[index].background = false;
            mark_ranges(binding, false);
            return FDM_KV_SERVICE_PROGRESS;
        }
        FDMKV_AdmissionInfo info;
        uint64_t transfer = slot->transfer_id;
        if (!fragment_mode && (!fdm_kv_admission_info(admission, transfer, &info) ||
            !info.closed || info.slot != index || info.descriptor_reading || info.leases)) {
            return fail_consumer(binding);
        }
        if (!fragment_mode && slot->receive->header.operation == FDM_KV_OP_DRAIN) {
            return consume_drain(binding, index);
        }
        if (!fragment_mode && slot->receive->header.operation != FDM_KV_OP_APPEND) {
            return fail_consumer(binding);
        }
        for (uint32_t range_index = 0; range_index < binding->mrs->numr; range_index++) {
            MemoryRange *range = &binding->mrs->mr[range_index];
            if (backend_cuda_prepare_host(range->backend, range->addr, range->len)) {
                return fail_consumer(binding);
            }
        }
        if (!fragment_mode && !fdm_kv_admission_pin(admission, transfer)) {
            return fail_consumer(binding);
        }
        if (!fdm_kv_slot_begin_unordered(buffer, index)) {
            bool unpinned = fragment_mode || fdm_kv_admission_unpin(admission, transfer);
            g_assert(unpinned);
            return fail_consumer(binding);
        }
        struct ubpf_jit_args args = {
            .numr = binding->mrs->numr, .mr_addr = binding->mrs->mr_addr,
            .mr_len = binding->mrs->mr_len, .cparam1 = CEMU_FDM_KV_AGGREGATE_COMMAND,
            .cparam2 = now_ns,
        };
        NvmeRequest *task = binding->slot_tasks ? &binding->slot_tasks[index].task : NULL;
        FdmIoTrace *trace = task ? &task->fdm_io_trace : NULL;
        if (trace && !trace->started_ns) {
            trace->started_ns = now_ns;
            uint64_t trace_id = fragment_mode ? task->fdm_ingress_transfer : transfer;
            if (!fragment_mode || trace_id) {
                fdm_slot_trace_event(binding, trace_id, index, "consume_begin", NULL);
            }
        }
        if (fragment_mode) {
            /* 当前槽已标为 CONSUMING。暂存区仍受元数据锁保护，不允许 writer 或读者看到半次聚合。 */
            qatomic_store_release(&binding->fragment_rx_parallel, true);
        }
        uint64_t start = profile_clock();
        uint64_t virtual_start = trace && trace->enabled ? clock_ns() : 0;
        long long result = fragment_mode ?
            binding->aggregate_fragment_fn(&args, binding->fragment_progress) :
            binding->aggregate_reorder_fn(&args, binding->reorder,
                trace && trace->enabled ? &trace->aggregate_profile : NULL, profile_clock);
        uint64_t elapsed = profile_clock() - start;
        uint64_t virtual_elapsed = trace && trace->enabled ? clock_ns() - virtual_start : 0;
        if (fragment_mode) {
            qatomic_store_release(&binding->fragment_rx_parallel, false);
            /* 等已进入的接收操作结束后，才能释放槽、处理错误或访问 pending。 */
            g_mutex_lock(&binding->fragment_rx_lock);
            g_mutex_unlock(&binding->fragment_rx_lock);
            if (buffer->failed) {
                return fail_consumer(binding);
            }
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
            (fragment_mode ? fdm_kv_fragment_release(buffer, index) :
                fdm_kv_slot_release_unordered(buffer, index)) :
            ((result == FDM_KV_AGGREGATE_PROGRESS || result == FDM_KV_AGGREGATE_BUSY ||
              result == FDM_KV_AGGREGATE_NO_SPACE || result == FDM_KV_AGGREGATE_WAIT_TIME) &&
             fdm_kv_slot_pause_unordered(buffer, index));
        /* 返回前结束本轮 input 访问。READY 保留整包，EMPTY 才允许最终 CQE。 */
        bool unpinned = fragment_mode || fdm_kv_admission_unpin(admission, transfer);
        g_assert(unpinned);
        /* BUSY／NO_SPACE 没有复制 payload，不反复把整个暂存数据区标脏。 */
        mark_ranges(binding, changed);
        if (!valid) {
            return fail_consumer(binding);
        }
        if (result == FDM_KV_AGGREGATE_OK) {
            if (fragment_mode) {
                if (task->fdm_ingress_transfer) {
                    fdm_slot_trace_event(binding, task->fdm_ingress_transfer, index, "consumed", NULL);
                }
                /* 先标记原命令已消费再断开槽引用；槽复用不能丢失该命令的完成事实。 */
                NvmeRequest *pending = binding->slot_tasks[index].pending;
                if (pending) {
                    pending->fdm_fragment_consumed = true;
                    binding->slot_tasks[index].pending = NULL;
                }
            } else {
                fdm_slot_trace_event(binding, transfer, index, "consumed", NULL);
            }
        }
        if (changed || result == FDM_KV_AGGREGATE_NO_SPACE) {
            fdm_kv_writer_wake(binding);
        }
        if (changed && fdm_kv_attention_publish_locked(binding)) {
            g_cond_broadcast(&binding->aggregate_wake);
        }
        if (result == FDM_KV_AGGREGATE_OK && task) {
            task->status = NVME_SUCCESS;
            trace->finished_ns = clock_ns();
            fdm_io_trace_background(task, binding->slot_tasks[index].qid);
            binding->slot_tasks[index].background = false;
        } else if (trace && trace->enabled) {
            trace->retry = result == FDM_KV_AGGREGATE_PROGRESS ? FDM_IO_RETRY_AGGREGATE :
                result == FDM_KV_AGGREGATE_NO_SPACE ? FDM_IO_RETRY_SPACE : FDM_IO_RETRY_BUSY;
            trace->space_retries += result == FDM_KV_AGGREGATE_NO_SPACE;
            trace->busy_retries += result == FDM_KV_AGGREGATE_BUSY;
        }
        /* 这里不释放 NvmeRequest、不写 CQ；原 poller 完成链负责最后一次引用。 */
        return changed ? FDM_KV_SERVICE_PROGRESS : FDM_KV_SERVICE_IDLE;
    }
    return FDM_KV_SERVICE_IDLE;
}

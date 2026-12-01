#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "csd/memory.h"
#include "backend/backend.h"

bool fdm_kv_fragment_submit_locked(FDMKV_Binding_t *binding, NvmeRequest *request)
{
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint32_t bytes = le32_to_cpu(wire->wl);
    if (!binding->fragment_progress || !binding->slot_tasks ||
        !binding->aggregate_fragment_fn || qatomic_read(&binding->aggregate_stop) ||
        binding->fragment_drain_request || qatomic_read(&binding->buffer->failed) ||
        binding->buffer->draining ||
        request->ns != binding->fdm_ns || le64_to_cpu(wire->sb) != binding->input_sb ||
        bytes < CEMU_FDM_KV_FRAGMENT_HEADER_BYTES || bytes % 512 || bytes > binding->input_bytes ||
        (binding->fragment_completion_policy != FDM_KV_COMPLETE_RECEIVED &&
         binding->fragment_completion_policy != FDM_KV_COMPLETE_CONSUMED) ||
        binding->ingress_request_count >= binding->ingress_command_capacity) {
        return false;
    }
    /* 队列只保留 SQ 请求池中的对象；不复制命令，更不提前复制 KV。 */
    request->status = NVME_SUCCESS;
    request->cqe.n.result = 0;
    request->fdm_fragment_slot = UINT32_MAX;
    request->fdm_fragment_received = false;
    request->fdm_fragment_consumed = false;
    /* 仅诊断序号，不进入 NVMe 命令，不参与准入、寻址或聚合。 */
    request->fdm_trace_command_id = fdm_slot_trace_enabled() ? ++binding->trace_command_sequence : 0;
    if (request->fdm_trace_command_id) {
        fdm_slot_trace_event(binding, request->fdm_trace_command_id, UINT32_MAX, "queued", NULL);
    }
    QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
    binding->ingress_request_count++;
    return true;
}

static void activate_task(FDMKV_Binding_t *binding, uint32_t index,
                          const FDMKV_BankEntry *entry, uint32_t operation)
{
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    runtime->task.ns = binding->fdm_ns;
    runtime->task.status = NVME_SUCCESS;
    runtime->task.fdm_trace_command_id = entry->command_id;
    if (entry->trace_enabled) {
        runtime->task.cmd = entry->cmd;
    }
    runtime->task.fdm_io_trace = (FdmIoTrace){
        .enabled = entry->trace_enabled, .background = true, .async_aggregate = true,
        .input = true, .session = binding->buffer->identity.session_id,
        .packet_bytes = entry->bytes, .operation = operation,
        .token_first = entry->token_first, .accepted_ns = entry->accepted_ns,
    };
    runtime->qid = entry->qid;
    runtime->background = true;
}

void fdm_kv_bank_advance_locked(FDMKV_Binding_t *binding, uint32_t index)
{
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    if (runtime->entry_next == runtime->entry_count) {
        runtime->entry_count = runtime->entry_next = runtime->used_bytes = 0;
        runtime->sealed = false;
        return;
    }
    /* 槽保持封闭；只交接下一片的视图，不移动已 DMA 的数据。 */
    FDMKV_BankEntry *entry = &runtime->entries[runtime->entry_next++];
    runtime->pending = entry->pending;
    entry->pending = NULL;
    FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
    slot->wire_bytes = slot->dma_bytes = entry->bytes;
    slot->dma_offset = entry->offset;
    slot->state = FDM_KV_SLOT_RECEIVED;
    *slot->receive = (FDMKV_ReceiveState_t){.state = FDM_KV_RX_READY,
        .operation = FDM_KV_OP_APPEND, .max_write_ready_ns = entry->ready_ns,
        .received_end = entry->bytes};
    activate_task(binding, index, entry, FDM_KV_OP_APPEND);
    binding->consume_cursor = index;
}

static FDMKV_BankEntry *reserve_tail(FDMKV_Binding_t *binding, uint32_t bytes,
                                     uint32_t *index, uint8_t **destination)
{
    if (!binding->bank_entries || bytes == CEMU_FDM_KV_FRAGMENT_HEADER_BYTES) {
        return NULL;
    }
    for (*index = 0; *index < binding->buffer->input_slots; ++*index) {
        FDMKV_InputSlot_t *slot = &binding->buffer->slots[*index];
        FDMKV_SlotTask_t *runtime = &binding->slot_tasks[*index];
        if ((slot->state != FDM_KV_SLOT_RECEIVED && slot->state != FDM_KV_SLOT_READY) ||
            runtime->sealed || runtime->appending || runtime->entry_count + 1 >= binding->bank_entries ||
            bytes > binding->buffer->input_bytes - runtime->used_bytes) {
            continue;
        }
        FDMKV_BankEntry *entry = &runtime->entries[runtime->entry_count++];
        entry->offset = runtime->used_bytes;
        runtime->used_bytes += bytes;
        runtime->appending = true;
        *destination = slot->input + entry->offset;
        return entry;
    }
    return NULL;
}

static bool receive_fragment(FDMKV_Binding_t *binding, NvmeRequest *request)
{
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint32_t bytes = le32_to_cpu(wire->wl), index;
    uint8_t *destination;
    FDMKV_BankEntry *tail = reserve_tail(binding, bytes, &index, &destination);
    FDMKV_ReceiveResult acquired = tail ? FDM_KV_RECEIVE_ACCEPTED :
        fdm_kv_fragment_acquire(binding->buffer, bytes, &index, &destination);
    if (acquired == FDM_KV_RECEIVE_BUSY) {
        return true;
    }
    if (acquired != FDM_KV_RECEIVE_ACCEPTED) {
        return false;
    }
    request->fdm_fragment_slot = index;
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    if (!tail) {
        g_assert(!runtime->pending && !runtime->background);
        runtime->pending = request;
        runtime->used_bytes = bytes;
    }
    runtime->grant_offset = tail ? tail->offset : 0;
    if (request->fdm_trace_command_id) {
        fdm_slot_trace_event(binding, request->fdm_trace_command_id, index, "granted", NULL);
    }
    /* RECEIVING 已保留本槽；慢拷贝只占本槽，不挡另一槽交接。 */
    g_mutex_lock(&runtime->payload_lock);
    g_mutex_unlock(&binding->fragment_rx_lock);
    FDM_IO_STAMP(request, dma_begin);
    int status = dma_write_prp(binding->fdm_ns->ctrl, destination, bytes,
                               le64_to_cpu(wire->prp1), le64_to_cpu(wire->prp2));
    FDM_IO_STAMP(request, dma_end);
    backend_cuda_mark_host_dirty(binding->fdm_ns->backend, destination, bytes);
    g_mutex_unlock(&runtime->payload_lock);
    g_mutex_lock(&binding->fragment_rx_lock);
    runtime->appending = false;
    /* DMA 是同步宿主拷贝；失败时也先结束 input 的访问，再走统一取消路径。 */
    if (status || qatomic_read(&binding->buffer->failed)) {
        request->status = NVME_DATA_TRAS_ERROR | NVME_DNR;
        fdm_kv_slot_fail(binding->buffer, index);
        return false;
    }
    uint64_t start = MAX((uint64_t)clock_ns(), request->stat.expire_time);
    uint32_t extra_ns = binding->fdm_ns->ctrl->fdm_fragment_copy_only ? 0 : bytes / 2;
    if (start > INT64_MAX - extra_ns) {
        fdm_kv_slot_fail(binding->buffer, index);
        return false;
    }
    uint64_t ready_ns = start + extra_ns;
    FDMKV_Fragment fragment;
    if (tail ? !fdm_kv_received_append(binding->buffer, destination, bytes, &fragment) :
        fdm_kv_fragment_record(binding->buffer, index, bytes, ready_ns, &fragment) != FDM_KV_RECEIVE_READY) {
        request->status = NVME_INVALID_FIELD | NVME_DNR;
        return false;
    }
    request->fdm_fragment_received = true;
    uint32_t operation = tail ? FDM_KV_OP_APPEND : binding->buffer->slots[index].receive->operation;
    if (operation == FDM_KV_OP_DRAIN) {
        if (binding->fragment_drain_request) {
            return false;
        }
        qatomic_set(&binding->fragment_drain_request, request);
    }
    request->cqe.n.result = bytes;
    request->stat.data_size = bytes;
    request->stat.pcie_lat = 0;
    request->stat.expire_time = ready_ns;
    request->stat.reqlat = ready_ns - request->stat.stime;
    if (request->fdm_trace_command_id) {
        fdm_slot_trace_event(binding, request->fdm_trace_command_id, index, "received", &fragment);
    }
    if (request->fdm_io_trace.enabled) {
        request->fdm_io_trace.input = true;
        request->fdm_io_trace.async_aggregate = true;
        request->fdm_io_trace.session = fragment.session_id;
        request->fdm_io_trace.packet_bytes = bytes;
        request->fdm_io_trace.operation = operation;
        request->fdm_io_trace.token_first = fragment.token_first;
        request->fdm_io_trace.model_ready = ready_ns;
    }
    /* 同步 CQE 可以早于聚合；后台计时绝不能借用已经归还池中的 request。 */
    FDMKV_BankEntry head;
    FDMKV_BankEntry *entry = tail ? tail : &head;
    if (tail) {
        entry->pending = binding->fragment_completion_policy == FDM_KV_COMPLETE_CONSUMED ?
                         request : NULL;
    }
    entry->bytes = bytes;
    entry->ready_ns = ready_ns;
    entry->accepted_ns = clock_ns();
    entry->command_id = request->fdm_trace_command_id;
    entry->token_first = fragment.token_first;
    entry->qid = request->sq->sqid;
    entry->trace_enabled = request->fdm_io_trace.enabled;
    if (entry->trace_enabled) {
        entry->cmd = request->cmd;
    }
    if (!tail) {
        activate_task(binding, index, entry, operation);
    }
    backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                 binding->buffer->meta_bytes);
    return true;
}

void fdm_kv_fragment_requests_step_locked(FDMKV_Binding_t *binding, uint32_t budget,
    uint64_t now_ns, FDMKV_RequestFinish finish)
{
    uint32_t count = MIN(budget, binding->ingress_request_count);
    while (count--) {
        NvmeRequest *request = QTAILQ_FIRST(&binding->ingress_requests);
        if (qatomic_read(&binding->aggregate_stop)) {
            qatomic_set(&binding->buffer->failed, 1);
            backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                         binding->buffer->meta_bytes);
        }
        if (!qatomic_read(&binding->buffer->failed) && !request->fdm_fragment_received &&
            !receive_fragment(binding, request)) {
            qatomic_set(&binding->buffer->failed, 1);
            g_cond_broadcast(&binding->aggregate_wake);
        }
        bool failed = qatomic_read(&binding->buffer->failed);
        uint32_t index = request->fdm_fragment_slot;
        bool owns_slot = index != UINT32_MAX && binding->slot_tasks[index].pending == request;
        if (!failed && owns_slot && fdm_kv_slot_publish(binding->buffer, index, now_ns) &&
            request->fdm_trace_command_id) {
            fdm_slot_trace_event(binding, request->fdm_trace_command_id, index, "ready", NULL);
        }
        bool done = request->fdm_fragment_received &&
            ((binding->fragment_completion_policy == FDM_KV_COMPLETE_RECEIVED &&
              request != binding->fragment_drain_request) ||
             request->fdm_fragment_consumed) && now_ns >= request->stat.expire_time;
        bool consuming = owns_slot && binding->buffer->slots[index].state == FDM_KV_SLOT_CONSUMING;
        if (failed ? !consuming : done) {
            if (owns_slot) {
                g_assert(!binding->buffer->slots[index].dma_active);
                /* 同步 CQE 可与本槽聚合重叠；算子只引用独立 task 和 input 副本。 */
                binding->slot_tasks[index].pending = NULL;
            }
            if (failed) {
                if (request->status == NVME_SUCCESS) {
                    request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
                }
                request->cqe.n.result = 0;
            }
            QTAILQ_REMOVE(&binding->ingress_requests, request, fdm_ingress_entry);
            binding->ingress_request_count--;
            if (binding->fragment_drain_request == request) {
                qatomic_set(&binding->fragment_drain_request, NULL);
            }
            request->fdm_fragment_slot = UINT32_MAX;
            if (request->fdm_trace_command_id) {
                fdm_slot_trace_event(binding, request->fdm_trace_command_id, index,
                                     failed ? "failed" : "completed", NULL);
            }
            finish(binding->fdm_ns->ctrl, request);
        } else {
            QTAILQ_REMOVE(&binding->ingress_requests, request, fdm_ingress_entry);
            QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
        }
    }
}

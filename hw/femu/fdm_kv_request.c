#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "csd/memory.h"

FDMKV_AdmissionResult fdm_kv_ingress_submit_locked(FDMKV_Binding_t *binding,
                                                  NvmeRequest *request)
{
    if (!binding || !binding->ingress || !request || request->ns != binding->fdm_ns) {
        return FDM_KV_ADMIT_INVALID;
    }
    if (binding->aggregate_stop || binding->buffer->failed) {
        fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
        return FDM_KV_ADMIT_FAILED;
    }
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint64_t transfer = le32_to_cpu(wire->rsvd13[0]) |
                        ((uint64_t)le32_to_cpu(wire->rsvd13[1]) << 32);
    if (binding->drain_transfer && transfer >= binding->drain_transfer) {
        return FDM_KV_ADMIT_INVALID;
    }
    FDMKV_AdmissionInfo previous;
    bool trace_new = fdm_slot_trace_enabled() &&
        !fdm_kv_admission_info(fdm_kv_ingress_admission(binding->ingress), transfer, &previous);
    /* 只登记请求所有权；不发 payload DMA、不写 CQE，也不在这里推进 SQ。 */
    FDMKV_AdmissionResult result = fdm_kv_ingress_submit(binding->ingress, &request->cmd,
                                                         sizeof(request->cmd), request);
    if (result == FDM_KV_ADMIT_OK || result == FDM_KV_ADMIT_WAIT) {
        /* NvmeRequest 来自复用池，不能沿用上一条命令的失败状态。 */
        request->status = NVME_SUCCESS;
        request->cqe.n.result = 0;
        request->fdm_ingress_transfer = le32_to_cpu(wire->rsvd13[0]) |
            ((uint64_t)le32_to_cpu(wire->rsvd13[1]) << 32);
        request->fdm_ingress_handle = 0;
        request->fdm_ingress_final = false;
        QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
        binding->ingress_request_count++;
        binding->ingress_highest_transfer = MAX(binding->ingress_highest_transfer, transfer);
        if (trace_new) {
            fdm_slot_trace_event(binding, transfer, UINT32_MAX, "queued", NULL);
        }
    }
    return result;
}

static void fail_binding(FDMKV_Binding_t *binding)
{
    fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
    qatomic_set(&binding->buffer->failed, 1);
    g_cond_broadcast(&binding->aggregate_wake);
}

static GMutex *lock_ingress(MemoryNamespace *memory, FDMKV_Binding_t *binding)
{
    if (binding->fragment_progress && qatomic_load_acquire(&binding->fragment_rx_parallel)) {
        g_mutex_lock(&binding->fragment_rx_lock);
        /* 等锁期间算子可能已结束，此时槽的释放、复用重新受元数据锁保护。 */
        if (qatomic_load_acquire(&binding->fragment_rx_parallel)) {
            return &binding->fragment_rx_lock;
        }
        g_mutex_unlock(&binding->fragment_rx_lock);
    }
    g_mutex_lock(&memory->fdm_kv_lock);
    return &memory->fdm_kv_lock;
}

FDMKV_RequestClaim fdm_kv_request_claim(NvmeRequest *request)
{
    if (request->cmd.opcode != NVME_CMD_MEMORY_WRITE ||
        request->ns->csi != NVME_CSI_MEMORY) {
        return FDM_KV_REQUEST_LEGACY;
    }
    MemoryNamespace *memory = request->ns->private;
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint64_t offset = le64_to_cpu(wire->sb);
    FDMKV_RequestClaim claimed = FDM_KV_REQUEST_LEGACY;
    g_rw_lock_reader_lock(&memory->fdm_kv_binding_lock);
    FDMKV_Binding_t *binding = memory->fdm_kv_binding;
    if (binding && (binding->ingress || binding->fragment_progress) && offset >= binding->input_sb &&
        offset - binding->input_sb < binding->input_bytes) {
        GMutex *lock = lock_ingress(memory, binding);
        FDMKV_AdmissionResult result = binding->fragment_progress ?
            (fdm_kv_fragment_submit_locked(binding, request) ? FDM_KV_ADMIT_OK : FDM_KV_ADMIT_INVALID) :
            fdm_kv_ingress_submit_locked(binding, request);
        if (result == FDM_KV_ADMIT_OK || result == FDM_KV_ADMIT_WAIT) {
            claimed = FDM_KV_REQUEST_OWNED;
        } else {
            /* 超预算不是暂时成功，也不能堵住 SQ；明确失败并终止本会话。 */
            fail_binding(binding);
            request->status = NVME_INVALID_FIELD | NVME_DNR;
            request->cqe.n.result = 0;
            claimed = FDM_KV_REQUEST_REJECTED;
        }
        g_mutex_unlock(lock);
    }
    g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
    return claimed;
}

static bool consumer_idle(FDMKV_Binding_t *binding, const FDMKV_AdmissionInfo *info)
{
    if (info->leases || info->descriptor_reading) {
        return false;
    }
    if (info->slot == UINT32_MAX) {
        return true;
    }
    const FDMKV_InputSlot_t *slot = &binding->buffer->slots[info->slot];
    return !slot->dma_active && slot->state != FDM_KV_SLOT_CONSUMING;
}

bool fdm_kv_request_abort(FemuCtrl *ctrl, uint16_t sqid, uint16_t cid)
{
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        MemoryNamespace *memory = binding->fdm_ns->private;
        g_mutex_lock(&memory->fdm_kv_lock);
        NvmeRequest *request;
        if (binding->ingress || binding->fragment_progress) {
            QTAILQ_FOREACH(request, &binding->ingress_requests, fdm_ingress_entry) {
                if (request->sq->sqid == sqid && le16_to_cpu(request->cmd.cid) == cid) {
                    /* 取消一个片段会破坏整包；会话失败，消费者退出后再结束命令。 */
                    request->status = NVME_CMD_ABORT_REQ;
                    fail_binding(binding);
                    g_mutex_unlock(&memory->fdm_kv_lock);
                    return true;
                }
            }
        }
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
    return false;
}

static void finish_request(FDMKV_Binding_t *binding, NvmeRequest *request,
                           FDMKV_RequestFinish finish)
{
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    uint64_t transfer = request->fdm_ingress_transfer;
    bool completed = fdm_kv_admission_complete(admission, request->fdm_ingress_handle);
    g_assert(completed);
    QTAILQ_REMOVE(&binding->ingress_requests, request, fdm_ingress_entry);
    binding->ingress_request_count--;
    request->fdm_ingress_handle = 0;
    request->fdm_ingress_transfer = 0;
    request->fdm_ingress_final = false;
    FDMKV_AdmissionInfo info;
    if (fdm_kv_admission_info(admission, transfer, &info) && consumer_idle(binding, &info) &&
        (fdm_kv_admission_stats(admission).failed ||
         (info.closed && binding->buffer->slots[info.slot].state == FDM_KV_SLOT_EMPTY))) {
        /* 可能仍有别的片段引用；最后一个完成者才真正归还槽所有权。 */
        if (fdm_kv_admission_retire(admission, transfer)) {
            fdm_slot_trace_event(binding, transfer, info.slot, "retired", NULL);
        }
    }
    finish(binding->fdm_ns->ctrl, request);
}

void fdm_kv_requests_step_locked(FDMKV_Binding_t *binding, uint32_t budget,
    uint64_t now_ns, FDMKV_RequestFinish finish)
{
    if (!budget || !finish) {
        return;
    }
    if (binding->fragment_progress) {
        fdm_kv_fragment_requests_step_locked(binding, budget, now_ns, finish);
        return;
    }
    if (!binding->ingress) {
        return;
    }
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    if (binding->buffer->failed || binding->aggregate_stop) {
        fail_binding(binding);
    }
    if (!fdm_kv_admission_stats(admission).failed) {
        FDMKV_AdmissionInfo granted;
        FDMKV_IngressStep step = fdm_kv_ingress_step_locked(binding,
            fdm_kv_rescue_eligible_locked, binding, &granted);
        if (step == FDM_KV_INGRESS_FAILED) {
            fail_binding(binding);
        } else if (step == FDM_KV_INGRESS_SLOT) {
            fdm_slot_trace_event(binding, granted.transfer_id, granted.slot, "granted", NULL);
        }
    }
    uint32_t count = MIN(budget, binding->ingress_request_count);
    while (count--) {
        NvmeRequest *request = QTAILQ_FIRST(&binding->ingress_requests);
        FDMKV_AdmissionInfo info;
        bool found = fdm_kv_admission_info(admission, request->fdm_ingress_transfer, &info);
        g_assert(found);
        if (!request->fdm_ingress_handle) {
            FDMKV_AdmissionCommand command = {0};
            FDMKV_ReceiveResult result = FDM_KV_RECEIVE_INVALID;
            if (fdm_kv_admission_stats(admission).failed) {
                fdm_kv_admission_pop(admission, info.transfer_id, &command);
            } else {
                result = fdm_kv_ingress_receive_locked(binding, info.transfer_id, &command);
            }
            if (command.handle) {
                /* 按包 FIFO 出队，返回的片段不一定就是当前轮转到的 request。 */
                NvmeRequest *received = command.request;
                g_assert(!received->fdm_ingress_handle);
                received->fdm_ingress_handle = command.handle;
                received->fdm_ingress_final = result == FDM_KV_RECEIVE_READY;
                if (received->fdm_ingress_final && binding->reorder &&
                    binding->buffer->slots[command.slot].receive->header.operation == FDM_KV_OP_DRAIN) {
                    if ((binding->drain_transfer && binding->drain_transfer != command.transfer_id) ||
                        binding->ingress_highest_transfer > command.transfer_id) {
                        fail_binding(binding);
                    }
                    binding->drain_transfer = command.transfer_id;
                }
                if (received->fdm_ingress_final && binding->slot_tasks) {
                    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[command.slot];
                    const FDMKV_AppendHeader_t *header =
                        &binding->buffer->slots[command.slot].receive->header;
                    /* 后台记录独立保存，不能继续引用可能先完成的片段请求。 */
                    runtime->task = (NvmeRequest){ .ns = binding->fdm_ns };
                    runtime->task.fdm_io_trace = (FdmIoTrace){
                        .enabled = received->fdm_io_trace.enabled,
                        .background = true, .async_aggregate = true,
                        .session = binding->buffer->identity.session_id,
                        .packet_id = header->request_id, .packet_bytes = header->wire_bytes,
                        .operation = header->operation, .token_first = header->token_first,
                        .accepted_ns = clock_ns(),
                    };
                    runtime->qid = received->sq->sqid;
                    runtime->background = true;
                    fdm_slot_trace_event(binding, command.transfer_id, command.slot, "received", header);
                }
                if (result == FDM_KV_RECEIVE_INVALID) {
                    fail_binding(binding);
                }
            }
        }
        bool failed = fdm_kv_admission_stats(admission).failed;
        found = fdm_kv_admission_info(admission, request->fdm_ingress_transfer, &info);
        g_assert(found);
        bool done = failed ? consumer_idle(binding, &info) :
            (!request->fdm_ingress_final ||
             (consumer_idle(binding, &info) && info.closed &&
              binding->buffer->slots[info.slot].state == FDM_KV_SLOT_EMPTY));
        if (request->fdm_ingress_handle && done &&
            (failed || now_ns >= request->stat.expire_time)) {
            if (failed) {
                if (request->status == NVME_SUCCESS) {
                    request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
                }
                request->cqe.n.result = 0;
            }
            finish_request(binding, request, finish);
        } else {
            /* 有界轮转，未就绪包不能阻塞后面的已准入包。 */
            QTAILQ_REMOVE(&binding->ingress_requests, request, fdm_ingress_entry);
            QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
        }
    }
}

void fdm_kv_requests_poll(FemuCtrl *ctrl, FDMKV_RequestFinish finish)
{
    /* 调用者持有 native_lock，绑定列表和 SQ 请求池在本轮不会被释放。 */
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        if (!binding->ingress && !binding->fragment_progress) {
            continue;
        }
        MemoryNamespace *memory = binding->fdm_ns->private;
        g_rw_lock_reader_lock(&memory->fdm_kv_binding_lock);
        if (binding->ingress || binding->fragment_progress) {
            GMutex *lock = lock_ingress(memory, binding);
            fdm_kv_requests_step_locked(binding, 32, clock_ns(), finish);
            g_mutex_unlock(lock);
        }
        g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
    }
}

void fdm_kv_requests_cancel_locked(FDMKV_Binding_t *binding, FDMKV_RequestFinish finish)
{
    if (binding->fragment_progress) {
        for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
            g_assert(!binding->buffer->slots[index].dma_active);
            g_assert(binding->buffer->slots[index].state != FDM_KV_SLOT_CONSUMING);
        }
        fail_binding(binding);
        while (binding->ingress_request_count) {
            fdm_kv_fragment_requests_step_locked(binding, 32, UINT64_MAX, finish);
        }
        return;
    }
    if (!binding->ingress) {
        return;
    }
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    uint32_t cursor = 0;
    FDMKV_AdmissionInfo info;
    /* 不能靠清掉引用计数来假装 DMA／算子已经停止。 */
    while (fdm_kv_admission_next(admission, &cursor, &info)) {
        g_assert(consumer_idle(binding, &info));
    }
    fail_binding(binding);
    while (binding->ingress_request_count) {
        fdm_kv_requests_step_locked(binding, 32, UINT64_MAX, finish);
    }
    cursor = 0;
    while (fdm_kv_admission_next(admission, &cursor, &info)) {
        bool retired = fdm_kv_admission_retire(admission, info.transfer_id);
        g_assert(retired);
    }
}

static void reset_request(FemuCtrl *ctrl, NvmeRequest *request)
{
    g_assert(ctrl->native_inflight);
    ctrl->native_inflight--;
    pthread_spin_lock(&request->sq->lock);
    QTAILQ_INSERT_TAIL(&request->sq->req_list, request, entry);
    pthread_spin_unlock(&request->sq->lock);
}

void fdm_kv_requests_reset(FemuCtrl *ctrl)
{
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        MemoryNamespace *memory = binding->fdm_ns->private;
        g_mutex_lock(&memory->fdm_kv_lock);
        fdm_kv_requests_cancel_locked(binding, reset_request);
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
}

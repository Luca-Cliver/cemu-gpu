#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "csd/memory.h"
#include "backend/backend.h"

bool fdm_kv_fragment_submit_locked(FDMKV_Binding_t *binding, NvmeRequest *request)
{
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint32_t bytes = le32_to_cpu(wire->wl);
    if (!binding->fragment_progress || binding->ingress || !binding->slot_tasks ||
        !binding->aggregate_fragment_fn || binding->aggregate_stop || binding->fragment_drain_request ||
        binding->buffer->failed || binding->buffer->draining || binding->buffer->sealed ||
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
    request->fdm_ingress_transfer = fdm_slot_trace_enabled() ? ++binding->ingress_highest_transfer : 0;
    if (request->fdm_ingress_transfer) {
        fdm_slot_trace_event(binding, request->fdm_ingress_transfer, UINT32_MAX, "queued", NULL);
    }
    QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
    binding->ingress_request_count++;
    return true;
}

static bool receive_fragment(FDMKV_Binding_t *binding, NvmeRequest *request)
{
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint32_t bytes = le32_to_cpu(wire->wl), index;
    uint8_t *destination;
    FDMKV_ReceiveResult acquired = fdm_kv_fragment_acquire(binding->buffer, bytes,
                                                          &index, &destination);
    if (acquired == FDM_KV_RECEIVE_BUSY) {
        return true;
    }
    if (acquired != FDM_KV_RECEIVE_ACCEPTED) {
        return false;
    }
    request->fdm_fragment_slot = index;
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    g_assert(!runtime->pending && !runtime->background);
    runtime->pending = request;
    runtime->task.fdm_ingress_transfer = request->fdm_ingress_transfer;
    if (request->fdm_ingress_transfer) {
        fdm_slot_trace_event(binding, request->fdm_ingress_transfer, index, "granted", NULL);
    }
    FDM_IO_STAMP(request, dma_begin);
    int status = dma_write_prp(binding->fdm_ns->ctrl, destination, bytes,
                               le64_to_cpu(wire->prp1), le64_to_cpu(wire->prp2));
    FDM_IO_STAMP(request, dma_end);
    backend_cuda_mark_host_dirty(binding->fdm_ns->backend, destination, bytes);
    /* DMA 是同步宿主拷贝；失败时也先结束 input 的访问，再走统一取消路径。 */
    if (status) {
        request->status = NVME_DATA_TRAS_ERROR | NVME_DNR;
        fdm_kv_slot_fail(binding->buffer, index);
        return false;
    }
    uint64_t start = MAX((uint64_t)clock_ns(), request->stat.expire_time);
    if (start > INT64_MAX - bytes / 2) {
        fdm_kv_slot_fail(binding->buffer, index);
        return false;
    }
    uint64_t ready_ns = start + bytes / 2;
    FDMKV_Fragment fragment;
    if (fdm_kv_fragment_record(binding->buffer, index, bytes, ready_ns, &fragment) !=
        FDM_KV_RECEIVE_READY) {
        request->status = NVME_INVALID_FIELD | NVME_DNR;
        return false;
    }
    request->fdm_fragment_received = true;
    uint32_t operation = binding->buffer->slots[index].receive->header.operation;
    if (operation == FDM_KV_OP_DRAIN) {
        if (binding->fragment_drain_request) {
            return false;
        }
        binding->fragment_drain_request = request;
    }
    request->cqe.n.result = bytes;
    request->stat.data_size = bytes;
    request->stat.pcie_lat = 0;
    request->stat.expire_time = ready_ns;
    request->stat.reqlat = ready_ns - request->stat.stime;
    if (request->fdm_ingress_transfer) {
        FDMKV_AppendHeader_t summary = {
            .wire_bytes = bytes, .payload_bytes = fragment.payload_length,
            .operation = operation, .batch = fragment.batch,
            .layer = fragment.layer, .token_first = fragment.token_first,
            .token_count = fragment.token_count,
        };
        fdm_slot_trace_event(binding, request->fdm_ingress_transfer, index, "received", &summary);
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
    runtime->task.ns = binding->fdm_ns;
    runtime->task.status = NVME_SUCCESS;
    if (request->fdm_io_trace.enabled) {
        runtime->task.cmd = request->cmd;
    }
    runtime->task.fdm_io_trace = (FdmIoTrace){
        .enabled = request->fdm_io_trace.enabled, .background = true,
        .async_aggregate = true, .input = true, .session = fragment.session_id,
        .packet_bytes = bytes, .operation = operation,
        .token_first = fragment.token_first, .accepted_ns = clock_ns(),
    };
    runtime->qid = request->sq->sqid;
    runtime->background = true;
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
        if (binding->aggregate_stop) {
            qatomic_set(&binding->buffer->failed, 1);
            backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                         binding->buffer->meta_bytes);
        }
        if (!binding->buffer->failed && !request->fdm_fragment_received &&
            !receive_fragment(binding, request)) {
            qatomic_set(&binding->buffer->failed, 1);
            g_cond_broadcast(&binding->aggregate_wake);
        }
        bool failed = binding->buffer->failed;
        uint32_t index = request->fdm_fragment_slot;
        bool owns_slot = index != UINT32_MAX && binding->slot_tasks[index].pending == request;
        if (!failed && owns_slot && fdm_kv_slot_publish(binding->buffer, index, now_ns) &&
            request->fdm_ingress_transfer) {
            fdm_slot_trace_event(binding, request->fdm_ingress_transfer, index, "ready", NULL);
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
                binding->fragment_drain_request = NULL;
            }
            request->fdm_fragment_slot = UINT32_MAX;
            if (request->fdm_ingress_transfer) {
                fdm_slot_trace_event(binding, request->fdm_ingress_transfer, index,
                                     failed ? "failed" : "completed", NULL);
            }
            finish(binding->fdm_ns->ctrl, request);
        } else {
            QTAILQ_REMOVE(&binding->ingress_requests, request, fdm_ingress_entry);
            QTAILQ_INSERT_TAIL(&binding->ingress_requests, request, fdm_ingress_entry);
        }
    }
}

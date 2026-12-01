#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "csd/memory.h"

static void fail_binding(FDMKV_Binding_t *binding)
{
    qatomic_set(&binding->buffer->failed, 1);
    g_cond_broadcast(&binding->aggregate_wake);
}

typedef struct IngressTiming {
    uint64_t enter, rx, meta, acquired, end;
} IngressTiming;

static FILE *ingress_log(void)
{
    static gsize initialized;
    static FILE *file;
    if (g_once_init_enter(&initialized)) {
        const char *path = getenv("CEMU_FDM_INGRESS_TRACE");
        if (path && *path) {
            file = fopen(path, "ae");
            if (!file) {
                femu_err("Cannot open FDM ingress trace %s: %s\n", path, strerror(errno));
            }
        }
        g_once_init_leave(&initialized, 1);
    }
    return file;
}

void fdm_kv_flush_ingress_log(void)
{
    FILE *log = ingress_log();
    if (log) {
        fflush(log);
    }
}

static void log_ingress(FILE *file, FDMKV_Binding_t *binding, const char *source,
                        const IngressTiming *timing)
{
    fprintf(file, "%" PRIu64 ",%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64
            ",%" PRIu64 ",%" PRIu64 "\n", (uint64_t)binding->buffer->identity.session_id,
            source, timing->enter, timing->rx, timing->meta, timing->acquired, timing->end);
}

static GMutex *lock_ingress(FDMKV_Binding_t *binding,
                            IngressTiming *timing)
{
    if (timing) {
        timing->rx = clock_ns();
    }
    g_mutex_lock(&binding->fragment_rx_lock);
    return &binding->fragment_rx_lock;
}

FDMKV_RequestClaim fdm_kv_request_claim(NvmeRequest *request)
{
    if (request->cmd.opcode != NVME_CMD_MEMORY_WRITE ||
        request->ns->csi != NVME_CSI_MEMORY) {
        return FDM_KV_REQUEST_UNCLAIMED;
    }
    MemoryNamespace *memory = request->ns->private;
    const NvmeMemoryWriteCmd *wire = (const void *)&request->cmd;
    uint64_t offset = le64_to_cpu(wire->sb);
    FDMKV_RequestClaim claimed = FDM_KV_REQUEST_UNCLAIMED;
    g_rw_lock_reader_lock(&memory->fdm_kv_binding_lock);
    FDMKV_Binding_t *binding = memory->fdm_kv_binding;
    if (binding && offset >= binding->input_sb &&
        offset - binding->input_sb < binding->input_bytes) {
        FILE *log = ingress_log();
        IngressTiming timing = {0};
        if (log) {
            timing.enter = clock_ns();
        }
        GMutex *lock = lock_ingress(binding, log ? &timing : NULL);
        if (log) {
            timing.acquired = clock_ns();
        }
        if (fdm_kv_fragment_submit_locked(binding, request)) {
            claimed = FDM_KV_REQUEST_OWNED;
        } else {
            /* 超预算不是暂时成功，也不能堵住 SQ；明确失败并终止本会话。 */
            fail_binding(binding);
            request->status = NVME_INVALID_FIELD | NVME_DNR;
            request->cqe.n.result = 0;
            claimed = FDM_KV_REQUEST_REJECTED;
        }
        if (log) {
            timing.end = clock_ns();
        }
        g_mutex_unlock(lock);
        if (log) {
            log_ingress(log, binding, "claim", &timing);
        }
    }
    g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
    return claimed;
}

bool fdm_kv_request_abort(FemuCtrl *ctrl, uint16_t sqid, uint16_t cid)
{
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        g_mutex_lock(&binding->fragment_rx_lock);
        NvmeRequest *request;
        QTAILQ_FOREACH(request, &binding->ingress_requests, fdm_ingress_entry) {
            if (request->sq->sqid == sqid && le16_to_cpu(request->cmd.cid) == cid) {
                /* 取消一个片段会破坏整包；会话失败，消费者退出后再结束命令。 */
                request->status = NVME_CMD_ABORT_REQ;
                fail_binding(binding);
                g_mutex_unlock(&binding->fragment_rx_lock);
                return true;
            }
        }
        g_mutex_unlock(&binding->fragment_rx_lock);
    }
    return false;
}

void fdm_kv_requests_poll(FemuCtrl *ctrl, FDMKV_RequestFinish finish)
{
    /* 调用者持有 native_lock，绑定列表和 SQ 请求池在本轮不会被释放。 */
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        MemoryNamespace *memory = binding->fdm_ns->private;
        /* native_lock 串行化入队和出队；没有在途命令时无需竞争交接锁。 */
        if (!binding->ingress_request_count) {
            continue;
        }
        FILE *log = ingress_log();
        IngressTiming timing = {0};
        if (log) {
            timing.enter = clock_ns();
        }
        g_rw_lock_reader_lock(&memory->fdm_kv_binding_lock);
        GMutex *lock = lock_ingress(binding, log ? &timing : NULL);
        uint64_t now = clock_ns();
        fdm_kv_fragment_requests_step_locked(binding, 32, now, finish);
        if (log) {
            timing.acquired = now;
            timing.end = clock_ns();
        }
        g_mutex_unlock(lock);
        g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
        if (log) {
            log_ingress(log, binding, "poll", &timing);
        }
    }
}

void fdm_kv_requests_cancel_locked(FDMKV_Binding_t *binding, FDMKV_RequestFinish finish)
{
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        g_assert(!binding->buffer->slots[index].dma_active);
        g_assert(binding->buffer->slots[index].state != FDM_KV_SLOT_CONSUMING);
    }
    fail_binding(binding);
    while (binding->ingress_request_count) {
        fdm_kv_fragment_requests_step_locked(binding, 32, UINT64_MAX, finish);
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

#include "qemu/osdep.h"
#include "hw/femu/nvme.h"
#include "hw/femu/csd/memory.h"
#include "fdm_io_trace.h"
#include "fdm_kv_fragment.h"
#include "fdm_kv_protocol.h"
#include "fdm_kv_binding.h"

static GMutex trace_lock;
static FILE *trace_file;
static gsize trace_initialized;

static GMutex slot_trace_lock;
static FILE *slot_trace_file;
static gsize slot_trace_initialized;

bool fdm_slot_trace_enabled(void)
{
    if (g_once_init_enter(&slot_trace_initialized)) {
        const char *path = getenv("CEMU_FDM_SLOT_TRACE");
        if (path && *path) {
            slot_trace_file = fopen(path, "ae");
            if (!slot_trace_file) {
                femu_err("cannot open FDM slot trace %s: %s\n", path, strerror(errno));
            } else {
                setvbuf(slot_trace_file, NULL, _IOLBF, 0);
            }
        }
        g_once_init_leave(&slot_trace_initialized, 1);
    }
    return slot_trace_file != NULL;
}

void fdm_slot_trace_event(const FDMKV_Binding_t *binding, uint64_t command_id,
    uint32_t slot, const char *event, const FDMKV_Fragment *header)
{
    if (!fdm_slot_trace_enabled()) {
        return;
    }
    const FDMKV_Buffer_t *buffer = binding->buffer;
    uint64_t now = clock_ns();
    g_mutex_lock(&slot_trace_lock);
    int written = fprintf(slot_trace_file,
        "{\"version\":%u,\"protocol\":\"%s\",\"clock\":\"device_virtual_ns\",\"event\":\"%s\","
        "\"ns\":%llu,\"controller\":%d,\"session\":%llu,\"generation\":%llu,"
        "\"command_id\":%llu,\"slot\":%u,\"slots\":%u,\"completion_policy\":%u,\"failed\":%s,"
        "\"packet_id\":%llu,\"bytes\":%llu,\"payload_bytes\":%llu,\"operation\":%u,\"batch\":%u,"
        "\"layer\":%u,\"token_first\":%llu,\"token_count\":%u,"
        "\"bank_entries\":%u,\"slot_bytes\":%llu,\"grant_offset\":%u",
        3U, "fragment", event,
        (unsigned long long)now, binding->fdm_ns->ctrl->drive_id,
        (unsigned long long)buffer->identity.session_id,
        (unsigned long long)buffer->identity.generation,
        (unsigned long long)command_id, slot, buffer->input_slots, binding->fragment_completion_policy,
        fdm_kv_buffer_failed(buffer) ? "true" : "false",
        0ULL,
        (unsigned long long)(header ? (header->payload_length + 1023) & ~511ULL : 0),
        (unsigned long long)(header ? header->payload_length : 0),
        header ? (header->token_count ? FDM_KV_OP_APPEND : FDM_KV_OP_DRAIN) : 0, header ? header->batch : 0,
        header ? header->layer : 0,
        (unsigned long long)(header ? header->token_first : 0),
        header ? header->token_count : 0, binding->bank_entries,
        (unsigned long long)buffer->input_bytes,
        slot < buffer->input_slots && !strcmp(event, "granted") ?
            binding->slot_tasks[slot].grant_offset : 0);
    if (header && header->decode_rows) {
        /* 只记录本片实际触及的行，不能将整包的行都算成本片的依赖。 */
        uint64_t half = header->payload_bytes / 2, width = half / header->batch_count;
        uint64_t begin = header->payload_offset, end = begin + header->payload_length;
        const char *separator = "";
        fputs(",\"decode_rows\":[", slot_trace_file);
        for (uint32_t row = 0; row < header->batch_count; row++) {
            uint64_t start = row * width;
            if ((begin < start + width && start < end) ||
                (begin < half + start + width && half + start < end)) {
                fprintf(slot_trace_file, "%s[%u,%u]", separator,
                        fdm_kv_wire_u32(header->decode_rows, row * 8),
                        fdm_kv_wire_u32(header->decode_rows, row * 8 + 4));
                separator = ",";
            }
        }
        fputc(']', slot_trace_file);
    }
    if (fputs("}\n", slot_trace_file) == EOF || written < 0) {
        femu_err("FDM slot trace write failed\n");
    }
    g_mutex_unlock(&slot_trace_lock);
}

void fdm_io_trace_begin(NvmeRequest *request)
{
    FdmIoTrace *trace = &request->fdm_io_trace;
    FemuCtrl *ctrl = request->sq->ctrl;
    uint32_t nsid = le32_to_cpu(request->cmd.nsid);
    memset(trace, 0, sizeof(*trace));
    if (!nsid || nsid > ctrl->num_namespaces) {
        return;
    }
    enum NvmeCsi csi = ctrl->namespaces[nsid - 1].csi;
    if (!((csi == NVME_CSI_MEMORY &&
           (request->cmd.opcode == NVME_CMD_MEMORY_WRITE ||
            request->cmd.opcode == NVME_CMD_MEMORY_READ)) ||
          (csi == NVME_CSI_COMPUTE &&
           request->cmd.opcode == NVME_CMD_COMPUTE_EXEC))) {
        return;
    }
    if (g_once_init_enter(&trace_initialized)) {
        const char *path = getenv("CEMU_FDM_IO_TRACE");
        if (path && *path) {
            trace_file = fopen(path, "ae");
            if (!trace_file) {
                femu_err("cannot open FDM IO trace %s: %s\n", path, strerror(errno));
            } else {
                setvbuf(trace_file, NULL, _IOLBF, 0);
            }
        }
        g_once_init_leave(&trace_initialized, 1);
    }
    trace->enabled = trace_file != NULL;
    FDM_IO_STAMP(request, sq_seen);
}

uint64_t fdm_io_trace_check_begin(NvmeRequest *request)
{
    FdmIoTrace *trace = &request->fdm_io_trace;
    if (!trace->enabled) {
        return 0;
    }
    uint64_t now = clock_ns();
    if (!trace->checks) {
        trace->first_check = now;
    } else {
        uint64_t elapsed = now - trace->last_check;
        switch (trace->retry) {
        case FDM_IO_RETRY_SPACE: trace->space_retry_ns += elapsed; break;
        case FDM_IO_RETRY_BUSY: trace->busy_retry_ns += elapsed; break;
        case FDM_IO_RETRY_DRAIN: trace->drain_retry_ns += elapsed; break;
        case FDM_IO_RETRY_MODEL: trace->model_retry_ns += elapsed; break;
        case FDM_IO_RETRY_AGGREGATE: trace->aggregate_yield_ns += elapsed; break;
        default: break;
        }
    }
    trace->retry = FDM_IO_RETRY_NONE;
    return now;
}

void fdm_io_trace_check_end(NvmeRequest *request, uint64_t start)
{
    FdmIoTrace *trace = &request->fdm_io_trace;
    if (trace->enabled) {
        trace->last_check = clock_ns();
        trace->check_ns += trace->last_check - start;
        trace->checks++;
    }
}

static void emit_trace(NvmeRequest *request, FemuCtrl *ctrl, uint16_t qid)
{
    FdmIoTrace *trace = &request->fdm_io_trace;
    if (!trace->enabled) {
        return;
    }
    NvmeMemoryWriteCmd *command = (void *)&request->cmd;
    GString *line = g_string_new(NULL);
    g_string_append_printf(line,
        "{\"version\":2,\"opcode\":%u,\"source\":\"%s\",\"pid\":%d,\"controller\":%d,"
        "\"async_aggregate\":%s,\"accepted_ns\":%llu,\"started_ns\":%llu,\"finished_ns\":%llu,"
        "\"qid\":%u,\"cid\":%u,\"nsid\":%u,\"offset\":%llu,\"bytes\":%u,"
        "\"status\":%u,\"input\":%s,\"operation\":%u,\"session\":%llu,\"packet_id\":%llu,"
        "\"token_first\":%llu,\"virtual\":{",
        request->cmd.opcode, trace->background ? "background_aggregate" : "device", getpid(), ctrl->drive_id,
        trace->async_aggregate ? "true" : "false",
        (unsigned long long)trace->accepted_ns, (unsigned long long)trace->started_ns,
        (unsigned long long)trace->finished_ns, qid,
        le16_to_cpu(command->cid), le32_to_cpu(command->nsid),
        (unsigned long long)le64_to_cpu(command->sb), le32_to_cpu(command->wl),
        request->status, trace->input ? "true" : "false", trace->operation,
        (unsigned long long)trace->session,
        (unsigned long long)trace->packet_id, (unsigned long long)trace->token_first);
#define APPEND_FIELD(field) g_string_append_printf(line, "\"" #field "\":%llu,", \
                                                  (unsigned long long)trace->field)
    APPEND_FIELD(sq_seen);
    APPEND_FIELD(memory_enter);
    APPEND_FIELD(locked);
    APPEND_FIELD(dma_begin);
    APPEND_FIELD(dma_end);
    APPEND_FIELD(memory_done);
    APPEND_FIELD(model_ready);
    APPEND_FIELD(first_check);
    APPEND_FIELD(last_check);
    APPEND_FIELD(exec_enter);
    APPEND_FIELD(exec_admitted);
    APPEND_FIELD(exec_started);
    APPEND_FIELD(exec_ready);
    APPEND_FIELD(cq_begin);
    g_string_append_printf(line, "\"cq_end\":%llu},", (unsigned long long)trace->cq_end);
    APPEND_FIELD(check_ns);
    APPEND_FIELD(input_slot_wait_ns);
    APPEND_FIELD(packet_bytes);
    APPEND_FIELD(aggregate_ns);
    APPEND_FIELD(aggregate_host_ns);
    APPEND_FIELD(checks);
    APPEND_FIELD(aggregate_calls);
    APPEND_FIELD(aggregate_probe_calls);
    APPEND_FIELD(aggregate_thread_cpu_ns);
    APPEND_FIELD(aggregate_minor_faults);
    APPEND_FIELD(aggregate_major_faults);
    APPEND_FIELD(aggregate_voluntary_switches);
    APPEND_FIELD(aggregate_involuntary_switches);
    if (trace->aggregate_probe_calls) {
        g_string_append_printf(line,
            "\"aggregate_location\":{\"tid\":%d,\"cpu_begin\":%d,\"cpu_end\":%d,"
            "\"cpu_changes\":%llu,\"host_begin_ns\":%llu,\"host_end_ns\":%llu,"
            "\"batch\":%u,\"layer\":%u,\"head_first\":%u,\"head_count\":%u},",
            trace->aggregate_tid, trace->aggregate_cpu_begin, trace->aggregate_cpu_end,
            (unsigned long long)trace->aggregate_cpu_changes,
            (unsigned long long)trace->aggregate_first_host_ns,
            (unsigned long long)trace->aggregate_last_host_ns,
            trace->aggregate_batch, trace->aggregate_layer,
            trace->aggregate_head_first, trace->aggregate_head_count);
    }
    APPEND_FIELD(space_retries);
    APPEND_FIELD(busy_retries);
    APPEND_FIELD(space_retry_ns);
    APPEND_FIELD(busy_retry_ns);
    APPEND_FIELD(drain_retry_ns);
    APPEND_FIELD(model_retry_ns);
    APPEND_FIELD(aggregate_yield_ns);
    g_string_append_printf(line, "\"cq_full\":%llu}\n", (unsigned long long)trace->cq_full);
#undef APPEND_FIELD
    g_mutex_lock(&trace_lock);
    if (fwrite(line->str, 1, line->len, trace_file) != line->len) {
        femu_err("FDM IO trace write failed\n");
    }
    g_mutex_unlock(&trace_lock);
    g_string_free(line, true);
    trace->enabled = false;
}

void fdm_io_trace_end(NvmeRequest *request)
{
    emit_trace(request, request->sq->ctrl, request->sq->sqid);
}

void fdm_io_trace_background(NvmeRequest *request, uint16_t qid)
{
    emit_trace(request, request->ns->ctrl, qid);
}

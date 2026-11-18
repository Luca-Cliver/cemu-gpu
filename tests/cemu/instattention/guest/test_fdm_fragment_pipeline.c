#include "qemu/osdep.h"
#include "hw/femu/fdm_kv_binding.h"
#include "hw/femu/fdm_kv_writer.h"
#include "hw/femu/fdm_kv_attention.h"
#include "hw/femu/csd/memory.h"
#include "hw/femu/backend/backend.h"
#include <dlfcn.h>
#undef assert
#include <assert.h>

typedef struct FragmentFixture {
    FemuCtrl ctrl;
    MemoryNamespace memory;
    NvmeNamespace ns;
    NvmeSQueue sq;
    MemoryRangeSet mrs;
    MemoryRange ranges[2];
    void *addresses[2];
    long long lengths[2];
    FDMKV_Binding_t binding;
    FDMKV_SlotTask_t tasks[2];
    NvmeRequest requests[8];
    uint8_t *sources[8];
    bool completed[8];
    uint32_t completions, reads, traces, wakes, notifications;
    bool dma_error, prepare_error;
} FragmentFixture;

static FragmentFixture *fixture;
static uint64_t virtual_now, host_now;
static long long (*aggregate)(void *, FDMKV_FragmentProgress *);

int64_t qemu_clock_get_ns(QEMUClockType type)
{
    return type == QEMU_CLOCK_VIRTUAL ? virtual_now : ++host_now;
}

uint16_t dma_write_prp(FemuCtrl *ctrl, uint8_t *destination, uint32_t bytes,
                        uint64_t prp1, uint64_t prp2)
{
    assert(ctrl == &fixture->ctrl && prp1 && !prp2);
    fixture->reads++;
    memcpy(destination, (void *)(uintptr_t)prp1, bytes);
    return fixture->dma_error ? NVME_DATA_TRAS_ERROR : NVME_SUCCESS;
}

int backend_cuda_prepare_host(SsdBackend *backend, void *address, uint64_t bytes)
{
    return fixture->prepare_error ? -1 : 0;
}

void backend_cuda_mark_host_dirty(SsdBackend *backend, void *address, uint64_t bytes)
{
}

void fdm_kv_writer_wake(FDMKV_Binding_t *binding)
{
    fixture->wakes++;
}

bool fdm_kv_writer_drain(FDMKV_Binding_t *binding)
{
    assert(false);
    return false;
}

bool fdm_kv_attention_publish_locked(FDMKV_Binding_t *binding)
{
    fixture->notifications++;
    return true;
}

void fdm_io_trace_background(NvmeRequest *request, uint16_t qid)
{
    assert(qid == 1 && request->ns == &fixture->ns);
    if (request->status == NVME_SUCCESS) {
        assert(request->fdm_io_trace.aggregate_calls);
        assert(request->fdm_io_trace.finished_ns >= request->fdm_io_trace.started_ns);
    }
    fixture->traces++;
}

bool fdm_slot_trace_enabled(void)
{
    return false;
}

void fdm_slot_trace_event(const FDMKV_Binding_t *binding, uint64_t transfer,
    uint32_t slot, const char *event, const FDMKV_AppendHeader_t *header)
{
    assert(false);
}

FDMKV_IngressStep fdm_kv_ingress_step_locked(FDMKV_Binding_t *binding,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *granted)
{
    assert(false);
    return FDM_KV_INGRESS_FAILED;
}

FDMKV_ReceiveResult fdm_kv_ingress_receive_locked(FDMKV_Binding_t *binding,
    uint64_t transfer, FDMKV_AdmissionCommand *completed)
{
    assert(false);
    return FDM_KV_RECEIVE_INVALID;
}

static void setup(uint32_t completion)
{
    fixture = g_new0(FragmentFixture, 1);
    FDMKV_Binding_t *binding = &fixture->binding;
    FDMKV_InitParams_t params = {
        .identity = {.namespace_id = 1, .session_id = 17, .generation = 29},
        .geometry = {.batches = 1, .layers = 1, .heads = 1, .head_dim = 128,
            .max_tokens = 512, .channels_per_page = 8, .element_bytes = 2, .page_bytes = 4096},
        .meta_addr = g_malloc0(256 * 1024), .meta_bytes = 256 * 1024,
        .data_addr = g_malloc0(8 * 1024 * 1024), .data_bytes = 8 * 1024 * 1024,
        .input_bytes = 4096, .input_slots = 2,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
        .fragment_window_tokens = 512, .fragment_progress = &binding->fragment_progress,
    };
    assert(fdm_kv_buffer_init(&params, &binding->buffer));
    fixture->addresses[0] = params.meta_addr;
    fixture->addresses[1] = params.data_addr;
    fixture->lengths[0] = params.meta_bytes;
    fixture->lengths[1] = params.data_bytes;
    for (uint32_t index = 0; index < 2; index++) {
        fixture->ranges[index].addr = fixture->addresses[index];
        fixture->ranges[index].len = fixture->lengths[index];
    }
    fixture->mrs = (MemoryRangeSet){.numr = 2, .mr = fixture->ranges,
        .mr_addr = fixture->addresses, .mr_len = fixture->lengths};
    fixture->ns = (NvmeNamespace){.id = 2, .csi = NVME_CSI_MEMORY,
        .ctrl = &fixture->ctrl, .private = &fixture->memory};
    fixture->sq.sqid = 1;
    binding->mrs = &fixture->mrs;
    binding->fdm_ns = &fixture->ns;
    binding->slot_tasks = fixture->tasks;
    binding->aggregate_fragment_fn = aggregate;
    binding->fragment_completion_policy = completion;
    binding->input_sb = 4096;
    binding->input_bytes = params.input_bytes;
    binding->ingress_command_capacity = 8;
    fixture->memory.fdm_kv_binding = binding;
    fixture->ctrl.fdm_kv_bindings = g_list_append(NULL, binding);
    g_cond_init(&binding->aggregate_wake);
    g_mutex_init(&binding->fragment_rx_lock);
    g_mutex_init(&fixture->memory.fdm_kv_lock);
    g_rw_lock_init(&fixture->memory.fdm_kv_binding_lock);
    QTAILQ_INIT(&binding->ingress_requests);
    virtual_now = 100;
}

static void teardown(void)
{
    assert(!fixture->binding.ingress_request_count);
    for (uint32_t index = 0; index < 8; index++) {
        g_free(fixture->sources[index]);
    }
    for (uint32_t index = 0; index < 2; index++) {
        assert(!fixture->tasks[index].pending);
        g_free(fixture->addresses[index]);
    }
    g_list_free(fixture->ctrl.fdm_kv_bindings);
    g_cond_clear(&fixture->binding.aggregate_wake);
    g_mutex_clear(&fixture->binding.fragment_rx_lock);
    g_mutex_clear(&fixture->memory.fdm_kv_lock);
    g_rw_lock_clear(&fixture->memory.fdm_kv_binding_lock);
    g_free(fixture);
}

static NvmeRequest *command(uint32_t index, uint32_t token, bool values)
{
    FDMKV_Fragment fragment = {.session_id = 17, .generation = 29,
        .payload_bytes = 512, .payload_offset = values ? 256 : 0, .payload_length = 256,
        .token_first = token, .head_count = 1, .token_count = 1, .batch_count = 1,
        .head_dim = 128, .element_bytes = 2};
    uint32_t bytes;
    uint8_t *source = g_malloc0(1024);
    assert(fdm_kv_fragment_encode(&fragment, source, 512, &bytes) && bytes == 1024);
    memset(source + 512, 0x30 + index, 256);
    fixture->sources[index] = source;
    NvmeRequest *request = &fixture->requests[index];
    *request = (NvmeRequest){.ns = &fixture->ns, .sq = &fixture->sq};
    NvmeMemoryWriteCmd *wire = (void *)&request->cmd;
    *wire = (NvmeMemoryWriteCmd){.opcode = NVME_CMD_MEMORY_WRITE,
        .nsid = cpu_to_le32(2), .cid = cpu_to_le16(index),
        .sb = cpu_to_le64(4096), .wl = cpu_to_le32(bytes),
        .prp1 = cpu_to_le64((uintptr_t)source)};
    request->fdm_io_trace.enabled = true;
    return request;
}

static void finished(FemuCtrl *ctrl, NvmeRequest *request)
{
    ptrdiff_t index = request - fixture->requests;
    assert(index >= 0 && index < 8 && !fixture->completed[index]);
    fixture->completed[index] = true;
    fixture->completions++;
    /* 模拟 CQE 后客户端立即归还源数据，ASan 能抓出后台误用源缓冲区。 */
    g_free(fixture->sources[index]);
    fixture->sources[index] = NULL;
}

static void poll_requests(void)
{
    fdm_kv_requests_poll(&fixture->ctrl, finished);
}

static void consume(void)
{
    uint32_t calls = 0;
    while (fdm_kv_consume_step_locked(&fixture->binding, virtual_now) == FDM_KV_SERVICE_PROGRESS) {
        assert(++calls < 100);
    }
}

static void test_completion(uint32_t policy)
{
    setup(policy);
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    for (uint32_t index = 0; index < 4; index++) {
        assert(fdm_kv_request_claim(command(index, index / 2, index % 2)) == FDM_KV_REQUEST_OWNED);
    }
    poll_requests();
    assert(fixture->reads == 2 && !fixture->completions);
    assert(!fdm_kv_fragment_drain_valid(buffer, fixture->binding.fragment_progress));
    consume();
    assert(buffer->head_states[0].accepted == 0);
    virtual_now = 10000;
    poll_requests();
    assert(fixture->reads == 2);
    assert(fixture->completions == (policy == FDM_KV_COMPLETE_RECEIVED ? 2 : 0));
    assert(buffer->slots[0].state != FDM_KV_SLOT_EMPTY);
    consume();
    assert(buffer->head_states[0].accepted == 1);
    assert(!fixture->tasks[0].pending && !fixture->tasks[1].pending);
    /* 消费完成但旧 CQE 尚未发布时允许复用槽；完成事实留在原 request。 */
    poll_requests();
    assert(fixture->reads == 4 && fixture->completions == 2);
    virtual_now = 20000;
    consume();
    poll_requests();
    assert(fixture->completions == 4 && fixture->traces == 4);
    assert(buffer->head_states[0].accepted == 2 && buffer->stats.append_commands == 4);
    assert(fdm_kv_fragment_drain_valid(buffer, fixture->binding.fragment_progress));
    for (uint32_t index = 0; index < 4; index++) {
        assert(fixture->requests[index].status == NVME_SUCCESS);
        assert(fixture->requests[index].cqe.n.result == 1024);
    }
    teardown();
}

static void test_failure(uint32_t reason)
{
    setup(FDM_KV_COMPLETE_CONSUMED);
    NvmeRequest *request = command(0, 0, false);
    if (reason == 0) {
        fixture->sources[0][0] ^= 1;
    }
    assert(fdm_kv_request_claim(request) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    fixture->dma_error = reason == 1;
    if (reason == 2) {
        assert(fdm_kv_request_abort(&fixture->ctrl, 1, 0));
    }
    poll_requests();
    if (reason == 3) {
        virtual_now = 10000;
        fixture->prepare_error = true;
        consume();
        poll_requests();
    }
    assert(fixture->completions == 2 && fixture->binding.buffer->failed);
    consume();
    for (uint32_t index = 0; index < 2; index++) {
        assert(fixture->requests[index].status != NVME_SUCCESS);
        assert(!fixture->requests[index].cqe.n.result);
    }
    teardown();
}

static GAsyncQueue *entered_operator, *resume_operator;

static long long paused_operator(void *args, FDMKV_FragmentProgress *progress)
{
    g_async_queue_push(entered_operator, fixture);
    assert(g_async_queue_timeout_pop(resume_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    return aggregate(args, progress);
}

static gpointer consume_one(gpointer opaque)
{
    g_mutex_lock(&fixture->memory.fdm_kv_lock);
    fdm_kv_consume_step_locked(&fixture->binding, virtual_now);
    g_mutex_unlock(&fixture->memory.fdm_kv_lock);
    return NULL;
}

static void test_cross_slot_dma(uint32_t policy, bool dma_error)
{
    setup(policy);
    entered_operator = g_async_queue_new();
    resume_operator = g_async_queue_new();
    fixture->binding.aggregate_fragment_fn = paused_operator;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    virtual_now = 10000;
    GThread *worker = g_thread_new("consume-one", consume_one, NULL);
    assert(g_async_queue_timeout_pop(entered_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    FDMKV_InputSlot_t *slots = fixture->binding.buffer->slots;
    assert(slots[0].state == FDM_KV_SLOT_CONSUMING);
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    fixture->dma_error = dma_error;
    poll_requests();
    assert(fixture->reads == 2 && slots[0].state == FDM_KV_SLOT_CONSUMING);
    virtual_now = 20000;
    poll_requests();
    assert(slots[1].state == (dma_error ? FDM_KV_SLOT_FAILED : FDM_KV_SLOT_READY));
    if (!dma_error) {
        assert(fixture->completions == (policy == FDM_KV_COMPLETE_RECEIVED ? 2 : 0));
    }
    g_async_queue_push(resume_operator, fixture);
    g_thread_join(worker);
    fixture->binding.aggregate_fragment_fn = aggregate;
    consume();
    poll_requests();
    assert(fixture->completions == 2);
    if (dma_error) {
        assert(fixture->binding.buffer->failed && fixture->requests[0].status &&
               fixture->requests[1].status);
    } else {
        assert(fixture->binding.buffer->head_states[0].accepted == 1);
        assert(!fixture->requests[0].status && !fixture->requests[1].status);
    }
    g_async_queue_unref(entered_operator);
    g_async_queue_unref(resume_operator);
    teardown();
}

static void test_limit_and_cancel(void)
{
    setup(FDM_KV_COMPLETE_RECEIVED);
    fixture->binding.ingress_command_capacity = 2;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(2, 1, false)) == FDM_KV_REQUEST_REJECTED);
    fdm_kv_requests_cancel_locked(&fixture->binding, finished);
    assert(fixture->completions == 2 && fixture->reads == 0);
    teardown();

    setup(FDM_KV_COMPLETE_CONSUMED);
    for (uint32_t index = 0; index < 3; index++) {
        assert(fdm_kv_request_claim(command(index, index / 2, index % 2)) == FDM_KV_REQUEST_OWNED);
    }
    poll_requests();
    assert(fixture->reads == 2);
    fixture->binding.aggregate_stop = true;
    assert(fdm_kv_consume_step_locked(&fixture->binding, virtual_now) == FDM_KV_SERVICE_STOP);
    fdm_kv_requests_cancel_locked(&fixture->binding, finished);
    assert(fixture->completions == 3);
    teardown();
}

static void test_kind_completion_and_reader(void)
{
    setup(FDM_KV_COMPLETE_CONSUMED);
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    virtual_now = 10000;
    buffer->leases = 1;
    buffer->head_states[0].readers = 1;
    consume();
    poll_requests();
    assert(!fixture->completions);
    buffer->leases = 0;
    buffer->head_states[0].readers = 0;
    consume();
    poll_requests();
    assert(fixture->completions == 1 && !buffer->head_states[0].accepted);
    assert(buffer->slots[0].state == FDM_KV_SLOT_EMPTY);
    assert(!fdm_kv_fragment_drain_valid(buffer, fixture->binding.fragment_progress));
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    virtual_now = 20000;
    consume();
    poll_requests();
    assert(fixture->completions == 2 && buffer->head_states[0].accepted == 1);
    assert(fdm_kv_fragment_drain_valid(buffer, fixture->binding.fragment_progress));
    teardown();
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    aggregate = dlsym(library, "fdm_kv_aggregate_fragment_v1");
    assert(aggregate);
    test_completion(FDM_KV_COMPLETE_RECEIVED);
    test_completion(FDM_KV_COMPLETE_CONSUMED);
    test_cross_slot_dma(FDM_KV_COMPLETE_RECEIVED, false);
    test_cross_slot_dma(FDM_KV_COMPLETE_CONSUMED, false);
    test_cross_slot_dma(FDM_KV_COMPLETE_CONSUMED, true);
    for (uint32_t reason = 0; reason < 4; reason++) {
        test_failure(reason);
    }
    test_limit_and_cancel();
    test_kind_completion_and_reader();
    dlclose(library);
    puts("fragment request/receive/aggregate/CQ pipeline: PASS (mock DMA and NAND)");
    return 0;
}

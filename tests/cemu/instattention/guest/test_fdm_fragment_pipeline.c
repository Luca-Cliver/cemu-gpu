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
    bool dma_error, prepare_error, expect_drain;
} FragmentFixture;

static FragmentFixture *fixture;
static GAsyncQueue *dma_entered, *resume_dma;
static uint64_t virtual_now, host_now;
static FDMKV_OperatorInit init_operator;
static long long (*aggregate)(void *, void *);

int64_t qemu_clock_get_ns(QEMUClockType type)
{
    return type == QEMU_CLOCK_VIRTUAL ? virtual_now : ++host_now;
}

uint16_t dma_write_prp(FemuCtrl *ctrl, uint8_t *destination, uint32_t bytes,
                        uint64_t prp1, uint64_t prp2)
{
    assert(ctrl == &fixture->ctrl && prp1 && !prp2);
    fixture->reads++;
    if (dma_entered) {
        g_async_queue_push(dma_entered, fixture);
        assert(g_async_queue_timeout_pop(resume_dma, 5 * G_TIME_SPAN_SECOND) == fixture);
    }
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
    assert(fixture->expect_drain && !binding->buffer->leases);
    assert(fdm_kv_fragment_drain_valid(binding->buffer, binding->fragment_progress));
    assert(binding->buffer->head_states[0].accepted == 3);
    binding->buffer->sealed = 1;
    return true;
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
    uint32_t slot, const char *event, const FDMKV_Fragment *header)
{
    assert(false);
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
        g_mutex_init(&fixture->tasks[index].payload_lock);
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
    assert(init_operator(CEMU_FDM_KV_SERVICE_VERSION, sizeof(binding->ops), &binding->ops,
                         binding->buffer, binding->fragment_progress));
    aggregate = binding->ops.consume;
    g_cond_init(&binding->background_wake);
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
    fixture->binding.ops.destroy(fixture->binding.ops.state);
    g_cond_clear(&fixture->binding.background_wake);
    for (uint32_t index = 0; index < 8; index++) {
        g_free(fixture->sources[index]);
    }
    for (uint32_t index = 0; index < 2; index++) {
        assert(!fixture->tasks[index].pending);
        g_free(fixture->tasks[index].entries);
        g_free(fixture->addresses[index]);
    }
    g_list_free(fixture->ctrl.fdm_kv_bindings);
    g_cond_clear(&fixture->binding.aggregate_wake);
    g_mutex_clear(&fixture->binding.fragment_rx_lock);
    for (uint32_t index = 0; index < 2; index++) {
        g_mutex_clear(&fixture->tasks[index].payload_lock);
    }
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

static void test_copy_only(void)
{
    setup(FDM_KV_COMPLETE_RECEIVED);
    fixture->ctrl.fdm_fragment_copy_only = true;
    NvmeRequest *request = command(0, 0, false);
    request->stat.expire_time = virtual_now + 100;
    assert(fdm_kv_request_claim(request) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    assert(fixture->reads == 1 && !fixture->completions);
    assert(request->fdm_fragment_received && request->stat.expire_time == virtual_now + 100);
    virtual_now += 100;
    poll_requests();
    assert(fixture->completions == 1 && request->status == NVME_SUCCESS);
    consume();
    teardown();
}

static GAsyncQueue *entered_operator, *resume_operator;

static long long paused_operator(void *state, void *args)
{
    g_async_queue_push(entered_operator, fixture);
    assert(g_async_queue_timeout_pop(resume_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    return aggregate(state, args);
}

static gpointer consume_one(gpointer opaque)
{
    g_mutex_lock(&fixture->memory.fdm_kv_lock);
    fdm_kv_consume_step_locked(&fixture->binding, virtual_now);
    g_mutex_unlock(&fixture->memory.fdm_kv_lock);
    return NULL;
}

static void choose_second(void *opaque, const FDMKV_InputWindow *inputs)
{
    assert(inputs->count == 2);
    assert(inputs->try_consume(inputs->opaque, 1) == FDM_KV_SERVICE_PROGRESS);
}

static void test_operator_selection(void)
{
    setup(FDM_KV_COMPLETE_CONSUMED);
    FDMKV_Operator *ops = &fixture->binding.ops;
    FDMKV_Operator rejected = {0};
    assert(!init_operator(CEMU_FDM_KV_SERVICE_VERSION - 1, sizeof(rejected), &rejected,
                          fixture->binding.buffer, fixture->binding.fragment_progress));
    assert(!init_operator(CEMU_FDM_KV_SERVICE_VERSION, sizeof(rejected) - 1, &rejected,
                          fixture->binding.buffer, fixture->binding.fragment_progress));
    assert(!rejected.state);
    assert(!ops->background_step && !ops->flush && !ops->token_fallback);
    void (*original)(void *, const FDMKV_InputWindow *) = ops->dispatch;
    fixture->ctrl.fdm_fragment_copy_only = true;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    ops->dispatch = choose_second;
    consume_one(NULL);
    poll_requests();
    assert(!fixture->completed[0] && fixture->completed[1]);
    assert(!fixture->binding.buffer->head_states[0].accepted);
    ops->dispatch = original;
    consume_one(NULL);
    poll_requests();
    assert(fixture->completed[0] && fixture->binding.buffer->head_states[0].accepted == 1);
    teardown();
}

static void choose_invalid_slot(void *opaque, const FDMKV_InputWindow *inputs)
{
    assert(inputs->try_consume(inputs->opaque, inputs->count) == FDM_KV_SERVICE_IDLE);
}

static void test_invalid_selection(void)
{
    setup(FDM_KV_COMPLETE_CONSUMED);
    fixture->ctrl.fdm_fragment_copy_only = true;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    fixture->binding.ops.dispatch = choose_invalid_slot;
    consume_one(NULL);
    poll_requests();
    assert(fixture->binding.buffer->failed && !fixture->binding.aggregate_calls);
    assert(fixture->completions == 1 && fixture->requests[0].status != NVME_SUCCESS);
    teardown();
}

static void test_cross_slot_dma(uint32_t policy, bool dma_error)
{
    setup(policy);
    entered_operator = g_async_queue_new();
    resume_operator = g_async_queue_new();
    fixture->binding.ops.consume = paused_operator;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    virtual_now = 10000;
    GThread *worker = g_thread_new("consume-one", consume_one, NULL);
    assert(g_async_queue_timeout_pop(entered_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    FDMKV_InputSlot_t *slots = fixture->binding.buffer->slots;
    assert(slots[0].state == FDM_KV_SLOT_CONSUMING);
    assert(!g_mutex_trylock(&fixture->tasks[0].payload_lock));
    assert(g_mutex_trylock(&fixture->tasks[1].payload_lock));
    g_mutex_unlock(&fixture->tasks[1].payload_lock);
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
    fixture->binding.ops.consume = aggregate;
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

static gpointer hold_metadata(gpointer opaque)
{
    g_mutex_lock(&fixture->memory.fdm_kv_lock);
    g_async_queue_push(entered_operator, fixture);
    assert(g_async_queue_timeout_pop(resume_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    g_mutex_unlock(&fixture->memory.fdm_kv_lock);
    return NULL;
}

static void check_background_lock(void *opaque, bool acquire)
{
    bool *held = opaque;
    assert(*held != acquire);
    assert(fixture->binding.ops.background_pending(fixture->binding.ops.state));
    *held = acquire;
}

static void check_tail_pages(void *opaque, const uint32_t *pages, uint32_t count,
                             bool wake_writer)
{
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    assert(*(bool *)opaque && !wake_writer);
    assert(count == buffer->layout.channel_group_pages);
    for (uint32_t index = 0; index < count; index++) {
        assert(buffer->staged[pages[index]].valid_tokens == 3);
    }
}

static void test_packed_banks(uint32_t policy, bool deferred)
{
    setup(policy);
    FDMKV_Binding_t *binding = &fixture->binding;
    assert(binding->ops.token_fallback == deferred);
    binding->bank_entries = 4;
    for (uint32_t index = 0; index < 2; index++) {
        fixture->tasks[index].entries = g_new0(FDMKV_BankEntry, binding->bank_entries);
    }
    fixture->ctrl.fdm_fragment_copy_only = true;
    entered_operator = g_async_queue_new();
    resume_operator = g_async_queue_new();
    binding->ops.consume = paused_operator;
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    GThread *worker = g_thread_new("consume-bank-a", consume_one, NULL);
    assert(g_async_queue_timeout_pop(entered_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    for (uint32_t index = 1; index <= 5; ++index) {
        assert(fdm_kv_request_claim(command(index, index / 2, index % 2)) == FDM_KV_REQUEST_OWNED);
    }
    poll_requests();
    /* A 正在消费，B 已收四片。异步此时一个 CQE 都不能回。 */
    assert(fixture->reads == 5 && fixture->completions ==
           (policy == FDM_KV_COMPLETE_RECEIVED ? 5 : 0));
    assert(binding->slot_tasks[1].used_bytes == 4096 && binding->slot_tasks[1].entry_count == 3);
    assert(binding->buffer->slots[0].state == FDM_KV_SLOT_CONSUMING);
    g_async_queue_push(resume_operator, fixture);
    g_thread_join(worker);
    binding->ops.consume = aggregate;
    poll_requests();
    assert(fixture->completions == (policy == FDM_KV_COMPLETE_RECEIVED ? 6 : 1));
    if (policy == FDM_KV_COMPLETE_CONSUMED) {
        assert(fixture->completed[0]);
        /* 逐片交接到槽首：每次只准完成刚消费的那一条，不能整槽提前返回。 */
        while (fixture->completions < 6) {
            unsigned before = fixture->completions;
            consume_one(NULL);
            poll_requests();
            assert(fixture->completions == before + 1);
            for (unsigned index = 0; index < 6; index++) {
                assert(fixture->completed[index] == fixture->requests[index].fdm_fragment_consumed);
            }
        }
    }
    NvmeRequest *drain = command(6, 0, false);
    NvmeMemoryWriteCmd *wire = (void *)&drain->cmd;
    FDMKV_FragmentHeader *header = (void *)fixture->sources[6];
    *header = (FDMKV_FragmentHeader){.magic = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_MAGIC),
        .version = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_VERSION), .header_bytes = cpu_to_le32(512),
        .operation = cpu_to_le32(FDM_KV_OP_DRAIN), .session_id = cpu_to_le64(17),
        .generation = cpu_to_le64(29)};
    wire->wl = cpu_to_le32(sizeof(*header));
    fixture->expect_drain = true;
    assert(fdm_kv_request_claim(drain) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    assert(!fixture->completed[6] && !binding->buffer->sealed);
    consume();
    poll_requests();
    if (deferred) {
        FDMKV_Operator *ops = &binding->ops;
        consume();
        poll_requests();
        assert(binding->operator_flushed && ops->background_pending(ops->state));
        consume();
        poll_requests();
        assert(!fixture->completed[6] && !binding->buffer->sealed);
        bool held = true;
        FDMKV_BackgroundRuntime runtime = {
            .opaque = &held, .set_lock = check_background_lock, .publish = check_tail_pages,
        };
        assert(ops->background_step(ops->state, &runtime));
        assert(held && !ops->background_pending(ops->state));
    }
    consume();
    poll_requests();
    assert(fixture->completed[6] && !drain->status && binding->buffer->sealed);
    assert(binding->buffer->head_states[0].accepted == 3 && fixture->traces == 6);
    assert(binding->buffer->stats.append_commands == 6);
    assert(fdm_kv_fragment_drain_valid(binding->buffer, binding->fragment_progress));
    FDMKV_Buffer_t *buffer = binding->buffer;
    uint32_t token_pages = DIV_ROUND_UP(buffer->layout.geometry.max_tokens, buffer->layout.token_group_tokens);
    uint32_t verified = 0;
    for (uint32_t bucket = 0; bucket < buffer->hash_size; bucket++) {
        for (uint32_t page = buffer->page_hash[bucket]; page; page = buffer->staged[page].hash_next) {
            uint64_t key = buffer->staged[page].key;
            if (key && key != buffer->layout.pages_per_head - token_pages) {
                continue;
            }
            const uint8_t *data = fdm_kv_page_data(buffer, page);
            for (uint32_t byte = 0; byte < 3 * buffer->row_bytes; byte++) {
                assert(data[byte] == 0x30 + 2 * (byte / buffer->row_bytes) + (key != 0));
            }
            verified++;
        }
    }
    assert(verified == 2);
    g_async_queue_unref(entered_operator);
    g_async_queue_unref(resume_operator);
    teardown();
}

static gpointer poll_one(gpointer opaque)
{
    poll_requests();
    return NULL;
}

static void test_consume_during_dma(void)
{
    setup(FDM_KV_COMPLETE_CONSUMED);
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    virtual_now = 10000;
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    dma_entered = g_async_queue_new();
    resume_dma = g_async_queue_new();
    GThread *worker = g_thread_new("hold-slot-dma", poll_one, NULL);
    assert(g_async_queue_timeout_pop(dma_entered, 5 * G_TIME_SPAN_SECOND) == fixture);
    assert(!g_mutex_trylock(&fixture->tasks[1].payload_lock));
    consume_one(NULL);
    assert(fixture->binding.buffer->slots[0].state == FDM_KV_SLOT_EMPTY);
    assert(fixture->binding.buffer->slots[1].state == FDM_KV_SLOT_RECEIVING);
    g_async_queue_push(resume_dma, fixture);
    g_thread_join(worker);
    g_clear_pointer(&dma_entered, g_async_queue_unref);
    g_clear_pointer(&resume_dma, g_async_queue_unref);
    virtual_now = 20000;
    consume();
    poll_requests();
    assert(fixture->completions == 2 && fixture->binding.buffer->head_states[0].accepted == 1);
    teardown();
}

static void test_ingress_before_operator(uint32_t policy)
{
    setup(policy);
    entered_operator = g_async_queue_new();
    resume_operator = g_async_queue_new();
    assert(fdm_kv_request_claim(command(0, 0, false)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    GThread *worker = g_thread_new("hold-metadata", hold_metadata, NULL);
    assert(g_async_queue_timeout_pop(entered_operator, 5 * G_TIME_SPAN_SECOND) == fixture);
    /* 元数据已上锁，算子还没开始：第二片也必须在释放元数据锁之前到达槽 B。 */
    assert(fdm_kv_request_claim(command(1, 0, true)) == FDM_KV_REQUEST_OWNED);
    poll_requests();
    assert(fixture->reads == 2 && fixture->requests[1].fdm_fragment_slot == 1);
    virtual_now = 10000;
    poll_requests();
    assert(fixture->completions == (policy == FDM_KV_COMPLETE_RECEIVED ? 2 : 0));
    g_async_queue_push(resume_operator, fixture);
    g_thread_join(worker);
    consume();
    poll_requests();
    assert(fixture->completions == 2 && fixture->binding.buffer->head_states[0].accepted == 1);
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

static void test_lock_owner_intervals(void)
{
    FdmKvLockTrace trace = { .enabled = true };
    virtual_now = 10;
    fdm_kv_lock_owner(&trace, FDM_LOCK_AGGREGATE);
    virtual_now = 17;
    FdmKvLockSnapshot before = fdm_kv_lock_snapshot(&trace);
    virtual_now = 21;
    fdm_kv_lock_owner(&trace, FDM_LOCK_OTHER);
    virtual_now = 23;
    fdm_kv_lock_owner(&trace, FDM_LOCK_WRITEBACK);
    virtual_now = 30;
    fdm_kv_lock_owner(&trace, FDM_LOCK_AGGREGATE);
    virtual_now = 36;
    FdmKvLockSnapshot after = fdm_kv_lock_snapshot(&trace);
    assert(after.now - before.now == 19 && after.aggregate - before.aggregate == 10 &&
           after.writeback - before.writeback == 7);
    virtual_now = 0;
}

int main(int argc, char **argv)
{
    test_lock_owner_intervals();
    assert(argc == 2);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    init_operator = dlsym(library, "fdm_kv_aggregate_init_v3");
    assert(init_operator);
    g_unsetenv("CEMU_FDM_DEFER_CHANNEL_K");
    test_operator_selection();
    test_invalid_selection();
    test_completion(FDM_KV_COMPLETE_RECEIVED);
    test_completion(FDM_KV_COMPLETE_CONSUMED);
    test_copy_only();
    test_consume_during_dma();
    test_ingress_before_operator(FDM_KV_COMPLETE_RECEIVED);
    test_ingress_before_operator(FDM_KV_COMPLETE_CONSUMED);
    test_cross_slot_dma(FDM_KV_COMPLETE_RECEIVED, false);
    test_cross_slot_dma(FDM_KV_COMPLETE_CONSUMED, false);
    test_cross_slot_dma(FDM_KV_COMPLETE_CONSUMED, true);
    for (uint32_t reason = 0; reason < 4; reason++) {
        test_failure(reason);
    }
    test_limit_and_cancel();
    test_kind_completion_and_reader();
    test_packed_banks(FDM_KV_COMPLETE_RECEIVED, false);
    test_packed_banks(FDM_KV_COMPLETE_CONSUMED, false);
    g_setenv("CEMU_FDM_DEFER_CHANNEL_K", "1", true);
    test_packed_banks(FDM_KV_COMPLETE_RECEIVED, true);
    test_packed_banks(FDM_KV_COMPLETE_CONSUMED, true);
    dlclose(library);
    puts("fragment request/receive/aggregate/CQ pipeline: PASS (mock DMA and NAND)");
    return 0;
}

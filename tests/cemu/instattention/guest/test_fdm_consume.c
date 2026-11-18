#include "qemu/osdep.h"
#include "hw/femu/fdm_kv_binding.h"
#include "hw/femu/fdm_kv_writer.h"
#include "hw/femu/fdm_kv_attention.h"
#include "hw/femu/csd/memory.h"
#include "hw/femu/backend/backend.h"
#include <dlfcn.h>
#undef assert
#include <assert.h>

typedef struct ConsumeFixture {
    FemuCtrl ctrl;
    MemoryNamespace memory;
    NvmeNamespace ns;
    NvmeSQueue sq;
    FDMKV_Binding_t binding;
    MemoryRangeSet mrs;
    MemoryRange ranges[2];
    void *addresses[2];
    long long lengths[2];
    FDMKV_SlotTask_t tasks[2];
    NvmeRequest requests[8];
    uint8_t *packets[3];
    FDMKV_AdmissionDescriptor_t descriptors[3];
    bool completed[8];
    bool prepare_error;
    bool operator_error;
    uint32_t completions;
    uint32_t notifications;
    uint32_t write_wakes;
    uint32_t traces;
    uint32_t failed_traces;
    uint32_t service_steps;
    uint32_t drain_calls;
} ConsumeFixture;

static ConsumeFixture *fixture;
static FDMKV_ReorderFunction aggregate;
static FDMKV_ServiceFunction service;
static FDMKV_RescueFunction rescue;
static uint64_t virtual_now;
static uint64_t host_now;

bool fdm_slot_trace_enabled(void)
{
    return false;
}

void fdm_slot_trace_event(const FDMKV_Binding_t *binding, uint64_t transfer,
    uint32_t slot, const char *event, const FDMKV_AppendHeader_t *header)
{
    assert(binding == &fixture->binding && transfer);
    assert(slot < binding->buffer->input_slots || slot == UINT32_MAX);
    if (!strcmp(event, "received")) {
        assert(header && header->wire_bytes);
    }
}

int64_t qemu_clock_get_ns(QEMUClockType type)
{
    return type == QEMU_CLOCK_VIRTUAL ? virtual_now : ++host_now;
}

int backend_cuda_prepare_host(SsdBackend *backend, void *address, uint64_t bytes)
{
    return fixture->prepare_error ? -1 : 0;
}

void backend_cuda_mark_host_dirty(SsdBackend *backend, void *address, uint64_t bytes)
{
}

#ifndef CEMU_TEST_REAL_WRITER
void fdm_kv_writer_wake(FDMKV_Binding_t *binding)
{
    fixture->write_wakes++;
}

bool fdm_kv_writer_drain(FDMKV_Binding_t *binding)
{
    if (!binding->buffer->draining && !fdm_kv_reorder_drain_valid(binding->buffer, binding->reorder)) {
        return false;
    }
    binding->buffer->draining = 1;
    fixture->drain_calls++;
    return true;
}
#endif

bool fdm_kv_attention_publish_locked(FDMKV_Binding_t *binding)
{
    fixture->notifications++;
    return true;
}

void fdm_io_trace_background(NvmeRequest *request, uint16_t qid)
{
    assert(qid == 1);
    if (request->status != NVME_SUCCESS) {
        fixture->failed_traces++;
        return;
    }
    assert(request->fdm_io_trace.operation == FDM_KV_OP_DRAIN ||
           request->fdm_io_trace.aggregate_profile.calls > 0);
    fixture->traces++;
}

static bool read_descriptor(void *opaque, uint64_t address, void *data, size_t bytes)
{
    assert(address >= 4096 && address <= 8192 && bytes == 96);
    memcpy(data, &fixture->descriptors[address / 4096], bytes);
    return true;
}

FDMKV_IngressStep fdm_kv_ingress_step_locked(FDMKV_Binding_t *binding,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *granted)
{
    return fdm_kv_ingress_step(binding->ingress, read_descriptor, NULL,
                               eligible, opaque, granted);
}

static bool read_payload(void *opaque, const FDMKV_AdmissionCommand *command,
                           uint8_t *destination, uint64_t *ready_ns)
{
    memcpy(destination, fixture->packets[command->transfer_id] + command->offset,
           command->bytes);
    *ready_ns = 100;
    NvmeRequest *request = command->request;
    request->stat.expire_time = 100;
    return true;
}

FDMKV_ReceiveResult fdm_kv_ingress_receive_locked(FDMKV_Binding_t *binding,
    uint64_t transfer, FDMKV_AdmissionCommand *completed)
{
    return fdm_kv_ingress_receive(binding->ingress, binding->buffer, transfer,
                                  read_payload, NULL, completed);
}

static long long checked_aggregate(void *args, FDMKV_Reorder *reorder,
    FDMKV_AggregateProfile *profile, FDMKV_ProfileClock clock)
{
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    FDMKV_InputSlot_t *slot = &buffer->slots[buffer->active_slot];
    FDMKV_Admission *admission = fdm_kv_ingress_admission(fixture->binding.ingress);
    FDMKV_AdmissionInfo info;
    assert(fdm_kv_admission_info(admission, slot->transfer_id, &info));
    assert(info.closed && info.leases == 1 && slot->state == FDM_KV_SLOT_CONSUMING);
    assert(!fdm_kv_admission_retire(admission, slot->transfer_id));
    return fixture->operator_error ? FDM_KV_AGGREGATE_INVALID :
        aggregate(args, reorder, profile, clock);
}

static void setup(void)
{
    fixture = g_new0(ConsumeFixture, 1);
    FDMKV_Binding_t *binding = &fixture->binding;
    FDMKV_InitParams_t params = {
        .identity = { .namespace_id = 1, .session_id = 1, .generation = 1 },
        .geometry = { .batches = 2, .layers = 1, .heads = 1, .head_dim = 128,
            .max_tokens = 512, .channels_per_page = 8, .element_bytes = 2, .page_bytes = 4096 },
        .meta_addr = g_malloc0(256 * 1024), .meta_bytes = 256 * 1024,
        .data_addr = g_malloc0(8 * 1024 * 1024), .data_bytes = 8 * 1024 * 1024,
        .input_bytes = 1024 * 1024, .input_slots = 2,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
        .reorder_window_tokens = 512, .reorder = &binding->reorder,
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
    fixture->mrs.numr = 2;
    fixture->mrs.mr = fixture->ranges;
    fixture->mrs.mr_addr = fixture->addresses;
    fixture->mrs.mr_len = fixture->lengths;
    fixture->ns = (NvmeNamespace){ .csi = NVME_CSI_MEMORY, .id = 2,
        .ctrl = &fixture->ctrl, .private = &fixture->memory };
    binding->mrs = &fixture->mrs;
    binding->fdm_ns = &fixture->ns;
    binding->slot_tasks = fixture->tasks;
    binding->aggregate_reorder_fn = checked_aggregate;
    binding->rescue_reserve_fn = rescue;
    g_cond_init(&binding->aggregate_wake);
    g_mutex_init(&fixture->memory.fdm_kv_lock);
    QTAILQ_INIT(&binding->ingress_requests);
    fixture->sq.sqid = 1;
    FDMKV_AdmissionConfig config = {
        .identity = params.identity, .geometry = params.geometry,
        .packets = 4, .commands = 8, .normal_slots = 1,
        .identity_window = 16, .max_packet_bytes = params.input_bytes,
        .memory_budget = 1024 * 1024,
    };
    binding->ingress = fdm_kv_ingress_create(&config, 2, 4096);
    assert(binding->ingress);
    virtual_now = 0;
}

static void packet(uint32_t transfer, uint32_t batch, uint32_t batches,
                     uint32_t first, uint32_t tokens)
{
    uint32_t payload = batches * tokens * 512;
    fixture->packets[transfer] = g_malloc0(512 + payload);
    FDMKV_AppendHeader_t header = {
        .magic = CEMU_FDM_KV_PACKET_MAGIC, .version = CEMU_FDM_KV_LAYER_PACKET_VERSION,
        .header_bytes = 512, .operation = FDM_KV_OP_APPEND,
        .session_id = 1, .generation = 1, .request_id = transfer * 100,
        .wire_bytes = 512 + payload, .payload_bytes = payload,
        .batch = batch, .batch_count = batches, .head_count = 1,
        .token_first = first, .token_count = tokens,
    };
    memcpy(fixture->packets[transfer], &header, sizeof(header));
    memset(fixture->packets[transfer] + 512, transfer, payload);
    fixture->descriptors[transfer] = (FDMKV_AdmissionDescriptor_t){
        .magic = CEMU_FDM_KV_ADMISSION_MAGIC, .version = 1, .bytes = 96,
        .operation = FDM_KV_OP_APPEND, .session_id = 1, .generation = 1,
        .transfer_id = transfer, .request_id = header.request_id,
        .wire_bytes = header.wire_bytes, .token_first = first, .token_count = tokens,
        .batch = batch, .batch_count = batches, .head_count = 1,
    };
}

static void submit(uint32_t index, uint32_t transfer, uint32_t offset, uint32_t bytes)
{
    NvmeRequest *request = &fixture->requests[index];
    *request = (NvmeRequest){ .ns = &fixture->ns, .sq = &fixture->sq };
    request->fdm_io_trace.enabled = true;
    NvmeMemoryWriteCmd *wire = (void *)&request->cmd;
    *wire = (NvmeMemoryWriteCmd){ .opcode = NVME_CMD_MEMORY_WRITE,
        .cid = index + 1, .nsid = 2, .prp1 = 8192, .sb = 4096 + offset, .wl = bytes };
    wire->rsvd2[0] = transfer * 4096;
    wire->rsvd13[0] = transfer;
    wire->rsvd13[2] = fixture->descriptors[transfer].wire_bytes;
    FDMKV_AdmissionResult result = fdm_kv_ingress_submit_locked(&fixture->binding, request);
    assert(result == FDM_KV_ADMIT_OK || result == FDM_KV_ADMIT_WAIT);
}

static void finished(FemuCtrl *ctrl, NvmeRequest *request)
{
    ptrdiff_t index = request - fixture->requests;
    assert(index >= 0 && index < 8 && !fixture->completed[index]);
    fixture->completed[index] = true;
    fixture->completions++;
}

static void pump(uint64_t now)
{
    virtual_now = now;
    fdm_kv_requests_step_locked(&fixture->binding, 32, now, finished);
}

static FDMKV_ServiceResult consume(uint64_t now)
{
    virtual_now = now;
    return fdm_kv_consume_step_locked(&fixture->binding, now);
}

static void teardown(void)
{
    fixture->binding.aggregate_stop = true;
    assert(consume(1000) == FDM_KV_SERVICE_STOP);
    fdm_kv_requests_cancel_locked(&fixture->binding, finished);
    assert(fdm_kv_ingress_destroy(fixture->binding.ingress));
    g_cond_clear(&fixture->binding.aggregate_wake);
    g_mutex_clear(&fixture->memory.fdm_kv_lock);
    for (uint32_t index = 0; index < 2; index++) {
        g_free(fixture->addresses[index]);
        g_free(fixture->packets[index + 1]);
    }
    g_free(fixture);
}

static void test_completion(void)
{
    setup();
    packet(2, 0, 1, 1, 1);
    submit(0, 2, 512, 512);
    submit(1, 2, 0, 512);
    pump(99);
    assert(consume(99) == FDM_KV_SERVICE_IDLE && !fixture->completions);
    pump(100);
    assert(fixture->completed[0] && !fixture->completed[1]);
    assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
    assert(!fixture->binding.buffer->head_states[0].accepted);
    assert(fdm_kv_token_done(fixture->binding.reorder, 0, 1));
    assert(!fixture->completed[1]);
    pump(100);
    assert(fixture->completed[1]);
    assert(fixture->requests[1].status == NVME_SUCCESS);
    packet(1, 0, 1, 0, 1);
    submit(2, 1, 0, 1024);
    pump(100);
    assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
    assert(fixture->binding.buffer->head_states[0].accepted == 2);
    pump(100);
    assert(fixture->completed[2] && fixture->traces == 2);
    assert(fdm_kv_admission_stats(fdm_kv_ingress_admission(fixture->binding.ingress)).retired_prefix == 2);
    teardown();
}

static void test_rotate_and_pause(void)
{
    setup();
    packet(2, 1, 1, 64, 32);
    packet(1, 0, 1, 0, 1);
    submit(0, 2, 0, fixture->descriptors[2].wire_bytes);
    pump(100);
    submit(1, 1, 0, fixture->descriptors[1].wire_bytes);
    pump(100);
    fixture->binding.buffer->head_states[1].readers = 1;
    assert(consume(100) == FDM_KV_SERVICE_IDLE);
    assert(fixture->binding.buffer->slots[0].state == FDM_KV_SLOT_READY);
    assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
    pump(100);
    assert(fixture->completed[1] && !fixture->completed[0]);
    fixture->binding.buffer->head_states[1].readers = 0;
    for (uint32_t index = 0; index < 32 && !fixture->completed[0]; index++) {
        consume(100);
        pump(100);
    }
    assert(fixture->completed[0] && fixture->traces == 2);
    teardown();
}

static void test_chunk_and_failures(void)
{
    for (uint32_t failure = 0; failure < 4; failure++) {
        setup();
        packet(1, 0, 2, 0, 64);
        submit(0, 1, 0, fixture->descriptors[1].wire_bytes);
        pump(100);
        assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
        pump(100);
        assert(!fixture->completed[0]);
        assert(fixture->binding.buffer->slots[0].state == FDM_KV_SLOT_READY);
        FDMKV_AdmissionInfo info;
        assert(fdm_kv_admission_info(fdm_kv_ingress_admission(fixture->binding.ingress), 1, &info));
        assert(!info.leases);
        if (failure == 0) {
            fixture->prepare_error = true;
        } else if (failure == 1) {
            fixture->operator_error = true;
        } else if (failure == 2) {
            fixture->binding.aggregate_stop = true;
        } else {
            fixture->binding.buffer->failed = 1;
        }
        consume(100);
        pump(100);
        assert(fixture->completed[0] && fixture->requests[0].status != NVME_SUCCESS);
        assert(fixture->binding.buffer->failed && !fixture->traces);
        assert(fixture->failed_traces == 1);
        teardown();
    }
}

static FDMKV_ServiceResult service_step(void *opaque, FDMKV_ProfileFunction unused)
{
    assert(++fixture->service_steps < 64);
    return fixture->completed[0] ? FDM_KV_SERVICE_STOP : consume(100);
}

static void service_relax(void *opaque, FDMKV_ServiceResult result)
{
    pump(100);
}

static void test_persistent_loop(void)
{
    setup();
    packet(1, 0, 2, 0, 64);
    submit(0, 1, 0, fixture->descriptors[1].wire_bytes);
    pump(100);
    FDMKV_ServiceRuntime runtime = {
        .version = CEMU_FDM_KV_SERVICE_VERSION, .bytes = sizeof(runtime),
        .step = service_step, .relax = service_relax,
    };
    assert(service(&runtime) == 0);
    assert(fixture->completed[0] && fixture->service_steps > 2);
    assert(fixture->binding.buffer->head_states[0].accepted == 64);
    assert(fixture->binding.buffer->head_states[1].accepted == 64);
    assert(fixture->traces == 1 && fixture->write_wakes > 1);
    assert(fixture->tasks[0].task.fdm_io_trace.aggregate_profile.copied_bytes == 3 * 128 * 256);
    teardown();
}

static void drain_packet(uint32_t transfer)
{
    fixture->packets[transfer] = g_malloc0(512);
    FDMKV_AppendHeader_t header = {
        .magic = CEMU_FDM_KV_PACKET_MAGIC, .version = CEMU_FDM_KV_PACKET_VERSION,
        .header_bytes = 512, .operation = FDM_KV_OP_DRAIN, .session_id = 1,
        .generation = 1, .request_id = transfer * 100, .wire_bytes = 512,
    };
    memcpy(fixture->packets[transfer], &header, sizeof(header));
    fixture->descriptors[transfer] = (FDMKV_AdmissionDescriptor_t){
        .magic = CEMU_FDM_KV_ADMISSION_MAGIC, .version = 1, .bytes = 96,
        .operation = FDM_KV_OP_DRAIN, .session_id = 1, .generation = 1,
        .transfer_id = transfer, .request_id = header.request_id, .wire_bytes = 512,
    };
}

static void test_drain(void)
{
    setup();
    drain_packet(2);
    submit(0, 2, 0, 512);
    pump(100);
    assert(consume(100) == FDM_KV_SERVICE_IDLE && !fixture->drain_calls);
    packet(1, 0, 1, 0, 1);
    submit(1, 1, 0, 1024);
    pump(100);
    assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
    pump(100);
    assert(fixture->completed[1] && !fixture->completed[0]);
    fixture->binding.buffer->leases = 1;
    assert(consume(100) == FDM_KV_SERVICE_IDLE && !fixture->drain_calls);
    fixture->binding.buffer->leases = 0;
    assert(consume(100) == FDM_KV_SERVICE_IDLE && fixture->drain_calls == 1);
    pump(100);
    assert(!fixture->completed[0]);
    /* 此夹具只替代 NAND 的完成事件；真实 writer 回收另有测试。 */
    fixture->binding.buffer->sealed = 1;
    fixture->binding.buffer->stats.staged_pages = 0;
    for (uint64_t head = 0; head < fixture->binding.buffer->layout.head_count; head++) {
        for (uint32_t kind = 0; kind < 3; kind++) {
            fixture->binding.buffer->head_states[head].committed[kind] =
                fixture->binding.buffer->head_states[head].accepted;
        }
    }
    for (uint32_t index = 0; index < 2 && !fixture->completed[0]; index++) {
        consume(100);
        pump(100);
    }
    assert(fixture->completed[0] && fixture->requests[0].status == NVME_SUCCESS);
    teardown();

    setup();
    packet(1, 0, 1, 1, 1);
    submit(0, 1, 0, 1024);
    pump(100);
    consume(100);
    pump(100);
    drain_packet(2);
    submit(1, 2, 0, 512);
    pump(100);
    consume(100);
    pump(100);
    assert(fixture->binding.buffer->failed && !fixture->drain_calls);
    assert(fixture->completed[1] && fixture->requests[1].status != NVME_SUCCESS);
    teardown();
}

static void test_rescue_budget(void)
{
    setup();
    packet(1, 0, 2, 0, 1);
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    FDMKV_Reorder *reorder = fixture->binding.reorder;
    uint32_t free_before = buffer->free_pages;
    buffer->head_states[1].readers = 1;
    assert(!fdm_kv_rescue_eligible_locked(&fixture->binding, &fixture->descriptors[1]));
    buffer->head_states[1].readers = 0;
    fixture->descriptors[1].token_first = 1;
    buffer->head_states[0].accepted = 1;
    assert(!fdm_kv_rescue_eligible_locked(&fixture->binding, &fixture->descriptors[1]));
    buffer->head_states[0].accepted = 0;
    fixture->descriptors[1].token_first = 0;
    buffer->free_pages = 1;
    assert(!fdm_kv_rescue_eligible_locked(&fixture->binding, &fixture->descriptors[1]));
    assert(!reorder->rescue_transfer && !buffer->stats.staged_pages);
    buffer->free_pages = free_before;
    assert(fdm_kv_rescue_eligible_locked(&fixture->binding, &fixture->descriptors[1]));
    assert(reorder->rescue_transfer == 1 && reorder->rescue_pages == 36);
    assert(buffer->free_pages == free_before && !buffer->stats.staged_pages);
    assert(!fdm_kv_reorder_drain_valid(buffer, reorder));
    teardown();

    setup();
    packet(1, 0, 1, 0, 1);
    packet(2, 1, 1, 0, 1);
    buffer = fixture->binding.buffer;
    reorder = fixture->binding.reorder;
    assert(fdm_kv_rescue_eligible_locked(&fixture->binding, &fixture->descriptors[1]));
    /* 模拟页池只剩补洞预算：普通包必须等待，不能把这部分页用掉。 */
    buffer->free_pages = reorder->rescue_pages;
    submit(0, 2, 0, 1024);
    pump(100);
    assert(consume(100) == FDM_KV_SERVICE_IDLE);
    assert(!buffer->failed && !buffer->stats.staged_pages && reorder->rescue_pages == 18);
    teardown();

    setup();
    packet(2, 0, 1, 1, 1);
    submit(0, 2, 0, 1024);
    pump(100);
    consume(100);
    buffer = fixture->binding.buffer;
    free_before = buffer->free_pages;
    buffer->free_pages = 0;
    packet(1, 0, 1, 0, 1);
    submit(1, 1, 0, 1024);
    pump(100);
    FDMKV_AdmissionInfo info;
    assert(fdm_kv_admission_info(fdm_kv_ingress_admission(fixture->binding.ingress), 1, &info));
    assert(info.slot == 1 && fixture->binding.reorder->rescue_transfer == 1);
    assert(!fixture->binding.reorder->rescue_pages);
    assert(consume(100) == FDM_KV_SERVICE_PROGRESS);
    assert(buffer->head_states[0].accepted == 2 && !buffer->free_pages);
    assert(!fixture->binding.reorder->rescue_transfer);
    buffer->free_pages = free_before;
    pump(100);
    assert(fixture->completed[1]);
    teardown();
}

static void test_drain_order_errors(void)
{
    setup();
    drain_packet(1);
    submit(0, 1, 0, 512);
    pump(100);
    NvmeRequest *late = &fixture->requests[1];
    *late = (NvmeRequest){ .ns = &fixture->ns, .sq = &fixture->sq };
    NvmeMemoryWriteCmd *wire = (void *)&late->cmd;
    wire->rsvd13[0] = 2;
    assert(fdm_kv_ingress_submit_locked(&fixture->binding, late) == FDM_KV_ADMIT_INVALID);
    teardown();

    setup();
    packet(2, 0, 1, 0, 1);
    submit(0, 2, 0, 1024);
    pump(100);
    consume(100);
    pump(100);
    drain_packet(1);
    submit(1, 1, 0, 512);
    pump(100);
    assert(fixture->binding.buffer->failed);
    assert(fixture->completed[1] && fixture->requests[1].status != NVME_SUCCESS);
    teardown();
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    aggregate = dlsym(library, "fdm_kv_aggregate_reorder_profile_v1");
    service = dlsym(library, "fdm_kv_aggregate_service_v1");
    rescue = dlsym(library, "fdm_kv_rescue_reserve_v1");
    assert(aggregate && service && rescue);
    test_completion();
    test_rotate_and_pause();
    test_chunk_and_failures();
    test_persistent_loop();
    test_drain();
    test_rescue_budget();
    test_drain_order_errors();
    dlclose(library);
    return 0;
}

#include "qemu/osdep.h"
#include "hw/femu/fdm_kv_binding.h"
#include "hw/femu/csd/memory.h"
#include "hw/femu/backend/backend.h"

void backend_cuda_mark_host_dirty(SsdBackend *backend, void *address, uint64_t bytes)
{
    g_assert_not_reached();
}

typedef struct RequestFixture {
    FemuCtrl ctrl;
    MemoryNamespace memory;
    NvmeNamespace ns;
    NvmeSQueue sq;
    FDMKV_Buffer_t buffer;
    FDMKV_InputSlot_t slots[2];
    FDMKV_Binding_t binding;
    NvmeRequest requests[12];
    uint32_t received[2];
    uint32_t completions;
    uint32_t reads;
    bool fail_receive;
    bool completed[12];
    uint32_t queued_traces, granted_traces, retired_traces;
} RequestFixture;

static RequestFixture *fixture;

bool fdm_slot_trace_enabled(void)
{
    return true;
}

void fdm_slot_trace_event(const FDMKV_Binding_t *binding, uint64_t transfer,
    uint32_t slot, const char *event, const FDMKV_AppendHeader_t *header)
{
    assert(binding == &fixture->binding && transfer);
    if (!strcmp(event, "queued")) {
        assert(slot == UINT32_MAX);
        fixture->queued_traces++;
    } else if (!strcmp(event, "granted")) {
        assert(slot < binding->buffer->input_slots);
        fixture->granted_traces++;
    } else if (!strcmp(event, "retired")) {
        fixture->retired_traces++;
    }
}

bool fdm_kv_rescue_eligible_locked(void *opaque,
                                  const FDMKV_AdmissionDescriptor_t *descriptor)
{
    return false;
}

int64_t qemu_clock_get_ns(QEMUClockType type)
{
    return 100;
}

/* 本测试替代 DMA/聚合，不替代真实准入表、请求队列和完成／取消实现。 */
FDMKV_IngressStep fdm_kv_ingress_step_locked(FDMKV_Binding_t *binding,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *granted)
{
    return fdm_kv_admission_schedule(fdm_kv_ingress_admission(binding->ingress),
        eligible, opaque, granted) ? FDM_KV_INGRESS_SLOT : FDM_KV_INGRESS_IDLE;
}

FDMKV_ReceiveResult fdm_kv_ingress_receive_locked(FDMKV_Binding_t *binding,
    uint64_t transfer, FDMKV_AdmissionCommand *completed)
{
    FDMKV_Admission *admission = fdm_kv_ingress_admission(binding->ingress);
    FDMKV_AdmissionInfo info;
    *completed = (FDMKV_AdmissionCommand){0};
    assert(fdm_kv_admission_info(admission, transfer, &info));
    if (info.slot == UINT32_MAX || !fdm_kv_admission_pop(admission, transfer, completed)) {
        return FDM_KV_RECEIVE_BUSY;
    }
    fixture->reads++;
    NvmeRequest *request = completed->request;
    request->stat.expire_time = 100;
    request->cqe.n.result = completed->bytes;
    if (fixture->fail_receive) {
        request->status = NVME_DATA_TRAS_ERROR | NVME_DNR;
        return FDM_KV_RECEIVE_INVALID;
    }
    fixture->received[info.slot] += completed->bytes;
    fixture->slots[info.slot].transfer_id = transfer;
    fixture->slots[info.slot].state = FDM_KV_SLOT_RECEIVING;
    if (fixture->received[info.slot] == info.wire_bytes) {
        assert(fdm_kv_admission_close(admission, transfer));
        fixture->slots[info.slot].state = FDM_KV_SLOT_RECEIVED;
        return FDM_KV_RECEIVE_READY;
    }
    return FDM_KV_RECEIVE_ACCEPTED;
}

static void finished(FemuCtrl *ctrl, NvmeRequest *request)
{
    assert(ctrl == &fixture->ctrl);
    ptrdiff_t index = request - fixture->requests;
    assert(index >= 0 && index < G_N_ELEMENTS(fixture->requests));
    assert(!fixture->completed[index]);
    assert(!request->fdm_ingress_handle && !request->fdm_ingress_transfer);
    fixture->completed[index] = true;
    fixture->completions++;
}

static void setup(void)
{
    fixture = g_new0(RequestFixture, 1);
    fixture->ns = (NvmeNamespace){ .csi = NVME_CSI_MEMORY, .id = 2,
        .ctrl = &fixture->ctrl, .private = &fixture->memory };
    fixture->buffer.slots = fixture->slots;
    fixture->buffer.input_slots = 2;
    fixture->binding.fdm_ns = &fixture->ns;
    fixture->binding.buffer = &fixture->buffer;
    fixture->binding.input_sb = 4096;
    fixture->binding.input_bytes = 4096;
    fixture->memory.fdm_kv_binding = &fixture->binding;
    g_mutex_init(&fixture->memory.fdm_kv_lock);
    g_rw_lock_init(&fixture->memory.fdm_kv_binding_lock);
    g_cond_init(&fixture->binding.aggregate_wake);
    QTAILQ_INIT(&fixture->binding.ingress_requests);
    QTAILQ_INIT(&fixture->sq.req_list);
    pthread_spin_init(&fixture->sq.lock, PTHREAD_PROCESS_PRIVATE);
    fixture->sq.sqid = 1;
    FDMKV_AdmissionConfig config = {
        .identity = { .session_id = 1, .generation = 1 },
        .geometry = { .batches = 1, .layers = 1, .heads = 1, .head_dim = 128,
                      .element_bytes = 2, .max_tokens = 4096 },
        .packets = 4, .commands = 8, .normal_slots = 1,
        .identity_window = 16, .max_packet_bytes = 4096, .memory_budget = 65536,
    };
    fixture->binding.ingress = fdm_kv_ingress_create(&config, 2, 4096);
    assert(fixture->binding.ingress);
    fixture->ctrl.fdm_kv_bindings = g_list_append(NULL, &fixture->binding);
}

static NvmeRequest *command(uint32_t index, uint64_t transfer, uint32_t offset,
                             uint32_t total)
{
    NvmeRequest *request = &fixture->requests[index];
    *request = (NvmeRequest){ .ns = &fixture->ns, .sq = &fixture->sq,
                             .status = NVME_INVALID_FIELD };
    NvmeMemoryWriteCmd *wire = (void *)&request->cmd;
    *wire = (NvmeMemoryWriteCmd){ .opcode = NVME_CMD_MEMORY_WRITE,
        .cid = cpu_to_le16(index + 1), .nsid = cpu_to_le32(2),
        .prp1 = cpu_to_le64(8192), .sb = cpu_to_le64(4096 + offset),
        .wl = cpu_to_le32(512) };
    wire->rsvd2[0] = cpu_to_le64(0x10000 + transfer * 128);
    wire->rsvd13[0] = cpu_to_le32(transfer);
    wire->rsvd13[1] = cpu_to_le32(transfer >> 32);
    wire->rsvd13[2] = cpu_to_le32(total);
    return request;
}

static void step(uint32_t budget, uint64_t now)
{
    fdm_kv_requests_step_locked(&fixture->binding, budget, now, finished);
}

static void teardown(void)
{
    fdm_kv_requests_cancel_locked(&fixture->binding, finished);
    assert(!fixture->binding.ingress_request_count);
    assert(fdm_kv_ingress_destroy(fixture->binding.ingress));
    g_list_free(fixture->ctrl.fdm_kv_bindings);
    g_cond_clear(&fixture->binding.aggregate_wake);
    g_rw_lock_clear(&fixture->memory.fdm_kv_binding_lock);
    g_mutex_clear(&fixture->memory.fdm_kv_lock);
    pthread_spin_destroy(&fixture->sq.lock);
    g_free(fixture);
}

static void test_receive_deadline_and_consumed(void)
{
    setup();
    assert(fdm_kv_request_claim(command(0, 1, 0, 1024)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 1, 512, 1024)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(2, 2, 0, 512)) == FDM_KV_REQUEST_OWNED);
    assert(fixture->requests[0].status == NVME_SUCCESS);
    step(1, 0);
    assert(fixture->reads == 1 && !fixture->completions);
    step(32, 99);
    assert(fixture->reads == 2 && !fixture->completions);
    step(32, 100);
    assert(fixture->completions == 1 && fixture->completed[0]);
    assert(fixture->requests[1].fdm_ingress_final);
    assert(!fixture->requests[2].fdm_ingress_handle);
    for (uint32_t iteration = 0; iteration < 5; iteration++) {
        step(32, 1000);
    }
    assert(fixture->completions == 1 && fixture->reads == 2);
    /* 模拟消费者确已结束 input 访问；仅收齐或过了 deadline 不得完成最终片段。 */
    fixture->slots[0].state = FDM_KV_SLOT_EMPTY;
    fixture->received[0] = 0;
    step(32, 1000);
    assert(fixture->completed[1]);
    step(32, 1000);
    assert(fixture->reads == 3 && fixture->requests[2].fdm_ingress_final);
    fixture->slots[0].state = FDM_KV_SLOT_EMPTY;
    step(32, 1000);
    assert(fixture->completions == 3);
    assert(!fdm_kv_admission_stats(fdm_kv_ingress_admission(fixture->binding.ingress)).packets);
    assert(fixture->queued_traces == 2 && fixture->granted_traces == 2 &&
           fixture->retired_traces == 2);
    step(32, 1000);
    assert(fixture->completions == 3);
    teardown();
}

static void test_abort_waits_for_consumer(void)
{
    setup();
    assert(fdm_kv_request_claim(command(0, 1, 0, 512)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 2, 0, 512)) == FDM_KV_REQUEST_OWNED);
    step(32, 1000);
    FDMKV_Admission *admission = fdm_kv_ingress_admission(fixture->binding.ingress);
    assert(fdm_kv_admission_pin(admission, 1));
    fixture->slots[0].state = FDM_KV_SLOT_CONSUMING;
    assert(!fdm_kv_request_abort(&fixture->ctrl, 9, 1));
    assert(fdm_kv_request_abort(&fixture->ctrl, 1, 1));
    step(32, 1000);
    assert(!fixture->completed[0] && fixture->completed[1]);
    assert(fdm_kv_admission_unpin(admission, 1));
    step(32, 1000);
    assert(!fixture->completed[0]);
    fixture->slots[0].state = FDM_KV_SLOT_FAILED;
    step(32, 1000);
    assert(fixture->completed[0] && fixture->requests[0].status == NVME_CMD_ABORT_REQ);
    assert(fixture->reads == 1);
    teardown();
}

static void test_capacity_and_reset(void)
{
    setup();
    for (uint32_t index = 0; index < 8; index++) {
        assert(fdm_kv_request_claim(command(index, 1, index * 512, 4096)) == FDM_KV_REQUEST_OWNED);
    }
    assert(fdm_kv_request_claim(command(8, 2, 0, 512)) == FDM_KV_REQUEST_REJECTED);
    assert(fixture->buffer.failed && fixture->binding.ingress_request_count == 8);
    step(2, 1000);
    assert(fixture->completions == 2 && !fixture->reads);
    teardown();

    setup();
    assert(fdm_kv_request_claim(command(0, 1, 0, 512)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 2, 0, 512)) == FDM_KV_REQUEST_OWNED);
    step(32, 1000);
    assert(fixture->reads == 1 && !fixture->completions);
    fixture->ctrl.native_inflight = 2;
    fdm_kv_requests_reset(&fixture->ctrl);
    assert(!fixture->ctrl.native_inflight && !fixture->completions);
    uint32_t returned = 0;
    NvmeRequest *request;
    QTAILQ_FOREACH(request, &fixture->sq.req_list, entry) {
        returned++;
    }
    assert(returned == 2);
    fdm_kv_requests_reset(&fixture->ctrl);
    teardown();
}

static void test_dma_failure_and_legacy(void)
{
    setup();
    NvmeRequest *request = command(0, 1, 0, 512);
    request->cmd.opcode = NVME_CMD_MEMORY_READ;
    assert(fdm_kv_request_claim(request) == FDM_KV_REQUEST_LEGACY);
    command(0, 1, 0, 512);
    ((NvmeMemoryWriteCmd *)&request->cmd)->sb = cpu_to_le64(16384);
    assert(fdm_kv_request_claim(request) == FDM_KV_REQUEST_LEGACY);
    assert(fdm_kv_request_claim(command(0, 1, 0, 512)) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 2, 0, 512)) == FDM_KV_REQUEST_OWNED);
    fixture->fail_receive = true;
    step(32, 1000);
    assert(fixture->completions == 2 && fixture->reads == 1);
    assert(fixture->requests[0].status == (NVME_DATA_TRAS_ERROR | NVME_DNR));
    assert(!fixture->requests[0].cqe.n.result && !fixture->requests[1].cqe.n.result);
    teardown();
}

static void test_packet_fifo_differs_from_round_robin(void)
{
    setup();
    NvmeRequest *first = command(0, 1, 0, 1024);
    assert(fdm_kv_request_claim(first) == FDM_KV_REQUEST_OWNED);
    assert(fdm_kv_request_claim(command(1, 1, 512, 1024)) == FDM_KV_REQUEST_OWNED);
    QTAILQ_REMOVE(&fixture->binding.ingress_requests, first, fdm_ingress_entry);
    QTAILQ_INSERT_TAIL(&fixture->binding.ingress_requests, first, fdm_ingress_entry);
    step(1, 1000);
    assert(first->fdm_ingress_handle && !fixture->requests[1].fdm_ingress_handle);
    assert(!fixture->completions);
    step(32, 1000);
    assert(fixture->completed[0] && !fixture->completed[1]);
    fixture->slots[0].state = FDM_KV_SLOT_EMPTY;
    step(32, 1000);
    assert(fixture->completions == 2);
    teardown();
}

int main(void)
{
    test_receive_deadline_and_consumed();
    test_abort_waits_for_consumer();
    test_capacity_and_reset();
    test_dma_failure_and_legacy();
    test_packet_fifo_differs_from_round_robin();
    return 0;
}

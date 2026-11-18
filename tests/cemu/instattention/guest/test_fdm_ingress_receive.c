#include "qemu/osdep.h"
#include "qemu/bswap.h"
#include "hw/femu/fdm_kv_buffer.h"
#include "hw/femu/fdm_kv_receive.h"
#undef assert
#include <assert.h>

typedef struct ReceiveTest {
    uint8_t *meta;
    uint8_t *data;
    FDMKV_Buffer_t *buffer;
    FDMKV_Ingress *ingress;
    uint8_t packets[3][1024];
    FDMKV_AdmissionDescriptor_t descriptors[3];
    uint64_t ready_ns;
    unsigned reads;
    bool fail_dma;
} ReceiveTest;

static void setup(ReceiveTest *test)
{
    memset(test, 0, sizeof(*test));
    test->meta = g_malloc0(128 * 1024);
    test->data = g_malloc0(4 * 1024 * 1024);
    FDMKV_InitParams_t params = {
        .identity = {.namespace_id = 1, .session_id = 1, .generation = 1},
        .geometry = {.batches = 2, .layers = 2, .heads = 2, .head_dim = 128,
                     .max_tokens = 531, .channels_per_page = 8,
                     .element_bytes = 2, .page_bytes = 4096},
        .meta_addr = test->meta, .meta_bytes = 128 * 1024,
        .data_addr = test->data, .data_bytes = 4 * 1024 * 1024,
        .input_bytes = 64 * 1024 + 512, .input_slots = 2,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
    };
    assert(fdm_kv_buffer_init(&params, &test->buffer));
    FDMKV_AdmissionConfig config = {
        .identity = params.identity, .geometry = params.geometry,
        .packets = 4, .commands = 8, .normal_slots = 1,
        .identity_window = 16, .max_packet_bytes = params.input_bytes,
        .memory_budget = 1024 * 1024,
    };
    test->ingress = fdm_kv_ingress_create(&config, 2, 4096);
    assert(test->ingress);
    for (uint32_t index = 1; index <= 2; index++) {
        FDMKV_AppendHeader_t header = {
            .magic = cpu_to_le32(CEMU_FDM_KV_PACKET_MAGIC),
            .version = cpu_to_le32(CEMU_FDM_KV_PACKET_VERSION),
            .header_bytes = cpu_to_le32(512), .operation = cpu_to_le32(FDM_KV_OP_APPEND),
            .session_id = cpu_to_le64(1), .generation = cpu_to_le64(1),
            .request_id = cpu_to_le64(index * 100),
            .wire_bytes = cpu_to_le64(1024), .payload_bytes = cpu_to_le64(512),
            .head_count = cpu_to_le32(1), .token_first = cpu_to_le64(index - 1),
            .token_count = cpu_to_le32(1),
        };
        memcpy(test->packets[index], &header, sizeof(header));
        memset(test->packets[index] + 512, index, 512);
        test->descriptors[index] = (FDMKV_AdmissionDescriptor_t){
            .magic = cpu_to_le32(CEMU_FDM_KV_ADMISSION_MAGIC),
            .version = cpu_to_le32(1), .bytes = cpu_to_le32(96),
            .operation = cpu_to_le32(FDM_KV_OP_APPEND),
            .session_id = cpu_to_le64(1), .generation = cpu_to_le64(1),
            .transfer_id = cpu_to_le64(index), .request_id = header.request_id,
            .wire_bytes = header.wire_bytes, .token_first = header.token_first,
            .head_count = header.head_count, .token_count = header.token_count,
            .batch_count = cpu_to_le32(1),
        };
    }
}

static void teardown(ReceiveTest *test)
{
    FDMKV_Admission *admission = fdm_kv_ingress_admission(test->ingress);
    fdm_kv_admission_fail(admission);
    uint32_t cursor = 0;
    FDMKV_AdmissionInfo info;
    while (fdm_kv_admission_next(admission, &cursor, &info)) {
        FDMKV_AdmissionCommand command;
        while (fdm_kv_admission_pop(admission, info.transfer_id, &command)) {
            assert(command.cancelled);
            assert(fdm_kv_admission_complete(admission, command.handle));
        }
        assert(fdm_kv_admission_retire(admission, info.transfer_id));
    }
    assert(fdm_kv_ingress_destroy(test->ingress));
    g_free(test->data);
    g_free(test->meta);
}

static void submit(ReceiveTest *test, uint64_t transfer, uint64_t offset, uint32_t bytes)
{
    FDMKV_AdmissionResult result = fdm_kv_admission_push(
        fdm_kv_ingress_admission(test->ingress), &test->buffer->identity,
        transfer, transfer * 4096, 1024, offset, bytes, test->packets[transfer]);
    assert(result == FDM_KV_ADMIT_OK || result == FDM_KV_ADMIT_WAIT);
}

static bool descriptor_read(void *opaque, uint64_t address, void *destination, size_t bytes)
{
    ReceiveTest *test = opaque;
    assert(bytes == 96 && address / 4096 >= 1 && address / 4096 <= 2);
    memcpy(destination, &test->descriptors[address / 4096], bytes);
    return true;
}

static bool eligible(void *opaque, const FDMKV_AdmissionDescriptor_t *descriptor)
{
    (void)opaque;
    return descriptor->token_first == 0;
}

static void schedule(ReceiveTest *test, uint64_t transfer, uint32_t slot)
{
    FDMKV_AdmissionInfo granted;
    assert(fdm_kv_ingress_step(test->ingress, descriptor_read, test, eligible, NULL,
                               &granted) == FDM_KV_INGRESS_SLOT);
    assert(granted.transfer_id == transfer && granted.slot == slot);
}

static bool payload_read(void *opaque, const FDMKV_AdmissionCommand *command,
                          uint8_t *destination, uint64_t *ready_ns)
{
    ReceiveTest *test = opaque;
    test->reads++;
    assert(destination == test->buffer->slots[command->slot].input + command->offset);
    memcpy(destination, (uint8_t *)command->request + command->offset,
            test->fail_dma ? 4 : command->bytes);
    *ready_ns = test->ready_ns;
    return !test->fail_dma;
}

static FDMKV_AdmissionCommand receive(ReceiveTest *test, uint64_t transfer,
                                      FDMKV_ReceiveResult expected)
{
    FDMKV_AdmissionCommand command;
    assert(fdm_kv_ingress_receive(test->ingress, test->buffer, transfer,
                                  payload_read, test, &command) == expected);
    return command;
}

static void complete(ReceiveTest *test, FDMKV_AdmissionCommand command)
{
    assert(command.handle);
    assert(fdm_kv_admission_complete(fdm_kv_ingress_admission(test->ingress), command.handle));
}

static void test_interleaved_receive(void)
{
    ReceiveTest test;
    setup(&test);
    submit(&test, 2, 512, 512);
    FDMKV_AdmissionCommand command = receive(&test, 2, FDM_KV_RECEIVE_BUSY);
    assert(!command.handle && !test.reads);
    schedule(&test, 2, 0);
    test.ready_ns = 200;
    complete(&test, receive(&test, 2, FDM_KV_RECEIVE_ACCEPTED));
    assert(!test.buffer->slots[0].receive->header_valid);
    submit(&test, 1, 512, 512);
    schedule(&test, 1, 1);
    complete(&test, receive(&test, 1, FDM_KV_RECEIVE_ACCEPTED));
    submit(&test, 2, 0, 512);
    test.ready_ns = 100;
    FDMKV_AdmissionCommand final = receive(&test, 2, FDM_KV_RECEIVE_READY);
    assert(final.offset == 0 && final.slot == 0);
    assert(fdm_kv_admission_stats(fdm_kv_ingress_admission(test.ingress)).commands == 1);
    assert(!fdm_kv_admission_retire(fdm_kv_ingress_admission(test.ingress), 2));
    submit(&test, 1, 0, 512);
    command = receive(&test, 1, FDM_KV_RECEIVE_READY);
    assert(command.slot == 1);
    assert(!fdm_kv_slot_publish(test.buffer, 0, 199));
    assert(fdm_kv_slot_publish(test.buffer, 0, 200));
    assert(fdm_kv_slot_publish(test.buffer, 1, 200));
    assert(!memcmp(test.buffer->slots[0].input, test.packets[2], 1024));
    assert(!memcmp(test.buffer->slots[1].input, test.packets[1], 1024));
    assert(test.buffer->next_receive_id == 1 && test.buffer->next_aggregate_id == 1);
    for (uint64_t index = 0; index < test.buffer->layout.head_count; index++) {
        assert(!test.buffer->received_heads[index] && !test.buffer->head_states[index].accepted);
    }
    complete(&test, final);
    complete(&test, command);
    teardown(&test);
}

static void test_receive_failures(void)
{
    for (unsigned failure = 0; failure < 5; failure++) {
        ReceiveTest test;
        setup(&test);
        submit(&test, 2, 512, 512);
        schedule(&test, 2, 0);
        complete(&test, receive(&test, 2, FDM_KV_RECEIVE_ACCEPTED));
        if (failure == 0) {
            submit(&test, 2, 512, 512);
            memset(test.packets[2] + 512, 0xee, 512);
            unsigned reads = test.reads;
            complete(&test, receive(&test, 2, FDM_KV_RECEIVE_INVALID));
            assert(test.reads == reads && test.buffer->slots[0].input[512] == 2);
        } else if (failure == 1) {
            submit(&test, 1, 0, 1024);
            schedule(&test, 1, 1);
            FDMKV_AppendHeader_t *header = (void *)test.packets[1];
            header->token_first = cpu_to_le64(1);
            complete(&test, receive(&test, 1, FDM_KV_RECEIVE_INVALID));
        } else if (failure == 2) {
            submit(&test, 2, 0, 512);
            test.fail_dma = true;
            uint64_t units = test.buffer->slots[0].receive->received_units;
            complete(&test, receive(&test, 2, FDM_KV_RECEIVE_INVALID));
            assert(test.buffer->slots[0].receive->received_units == units);
        } else if (failure == 3) {
            submit(&test, 2, 0, 512);
            submit(&test, 2, 0, 512);
            complete(&test, receive(&test, 2, FDM_KV_RECEIVE_INVALID));
        } else {
            submit(&test, 2, 0, 512);
            test.packets[2][511] = 1;
            complete(&test, receive(&test, 2, FDM_KV_RECEIVE_INVALID));
        }
        assert(test.buffer->failed);
        assert(fdm_kv_admission_stats(fdm_kv_ingress_admission(test.ingress)).failed);
        assert(!fdm_kv_slot_publish(test.buffer, 0, UINT64_MAX));
        teardown(&test);
    }
}

static void test_descriptor_read_fence(void)
{
    ReceiveTest test;
    setup(&test);
    submit(&test, 2, 0, 1024);
    FDMKV_Admission *admission = fdm_kv_ingress_admission(test.ingress);
    FDMKV_AdmissionInfo info;
    assert(fdm_kv_admission_descriptor_begin(admission, &info));
    schedule(&test, 2, 0);
    FDMKV_AdmissionCommand command = receive(&test, 2, FDM_KV_RECEIVE_BUSY);
    assert(!command.handle && !test.reads);
    assert(fdm_kv_admission_stats(admission).commands == 1);
    assert(fdm_kv_admission_descriptor_end(admission, 2, &test.descriptors[2], 96));
    complete(&test, receive(&test, 2, FDM_KV_RECEIVE_READY));
    assert(test.reads == 1);
    teardown(&test);
}

int main(void)
{
    test_interleaved_receive();
    test_receive_failures();
    test_descriptor_read_fence();
    puts("PASS: ingress -> assigned input -> payload copy -> bitmap/header checks -> held final command");
    return 0;
}

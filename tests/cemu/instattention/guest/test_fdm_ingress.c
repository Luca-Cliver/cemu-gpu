#include "fdm_kv_ingress.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define INPUT_BASE (UINT64_C(1) << 33)
#define DESCRIPTOR_BASE (UINT64_C(1) << 36)

typedef struct TestDma {
    uint8_t descriptors[4][96];
    uint32_t reads;
    bool fail;
} TestDma;

static int requests[4];

static void put_le(uint8_t *wire, size_t offset, uint64_t value, size_t bytes)
{
    for (size_t index = 0; index < bytes; index++) {
        wire[offset + index] = value >> (8 * index);
    }
}

static FDMKV_Ingress *create(void)
{
    FDMKV_AdmissionConfig config = {
        .identity = {.session_id = 1, .generation = 2},
        .geometry = {.batches = 1, .layers = 1, .heads = 1, .head_dim = 128,
                     .element_bytes = 2, .max_tokens = 4096},
        .packets = 4, .commands = 8, .normal_slots = 1,
        .identity_window = 16, .max_packet_bytes = 4096,
        .memory_budget = 1024 * 1024,
    };
    CHECK(!fdm_kv_ingress_create(&config, 0, INPUT_BASE));
    CHECK(!fdm_kv_ingress_create(&config, 2, INPUT_BASE + 1));
    CHECK(!fdm_kv_ingress_create(&config, 2, UINT64_MAX - 511));
    FDMKV_Ingress *ingress = fdm_kv_ingress_create(&config, 2, INPUT_BASE);
    CHECK(ingress);
    return ingress;
}

static void make_command(uint8_t *wire, uint64_t transfer, uint64_t offset, uint32_t bytes)
{
    memset(wire, 0, 64);
    wire[0] = 0x05;
    put_le(wire, 4, 2, 4);
    put_le(wire, 8, DESCRIPTOR_BASE + transfer * 128, 8);
    put_le(wire, 24, 0x100000, 8);
    put_le(wire, 40, INPUT_BASE + offset, 8);
    put_le(wire, 48, bytes, 4);
    put_le(wire, 52, transfer, 8);
    put_le(wire, 60, 1024, 4);
}

static void make_descriptor(TestDma *dma, uint32_t transfer, uint64_t token)
{
    uint8_t *wire = dma->descriptors[transfer];
    memset(wire, 0, 96);
    put_le(wire, 0, CEMU_FDM_KV_ADMISSION_MAGIC, 4);
    put_le(wire, 4, 1, 4);
    put_le(wire, 8, 96, 4);
    put_le(wire, 12, FDM_KV_OP_APPEND, 4);
    put_le(wire, 16, 1, 8);
    put_le(wire, 24, 2, 8);
    put_le(wire, 32, transfer, 8);
    put_le(wire, 40, transfer, 8);
    put_le(wire, 48, 1024, 8);
    put_le(wire, 56, token, 8);
    put_le(wire, 76, 1, 4);
    put_le(wire, 80, 1, 4);
    put_le(wire, 84, 1, 4);
}

static bool read_descriptor(void *opaque, uint64_t address, void *destination, size_t bytes)
{
    TestDma *dma = opaque;
    CHECK(bytes == 96);
    CHECK(address >= DESCRIPTOR_BASE && address < DESCRIPTOR_BASE + 4 * 128);
    CHECK((address - DESCRIPTOR_BASE) % 128 == 0);
    dma->reads++;
    if (dma->fail) {
        memset(destination, 0xff, 4);
        return false;
    }
    memcpy(destination, dma->descriptors[(address - DESCRIPTOR_BASE) / 128], bytes);
    return true;
}

static bool eligible(void *opaque, const FDMKV_AdmissionDescriptor_t *descriptor)
{
    uint64_t *accepted = opaque;
    /* 这里只是单流调度桩，不替代生产路径对所有流及预留页的资格检查。 */
    return descriptor->token_first == *accepted;
}

static void finish(FDMKV_Ingress *ingress, uint64_t transfer, bool cancelled)
{
    FDMKV_Admission *admission = fdm_kv_ingress_admission(ingress);
    FDMKV_AdmissionCommand command;
    uint32_t count = 0;
    while (fdm_kv_admission_pop(admission, transfer, &command)) {
        CHECK(command.cancelled == cancelled);
        CHECK(command.request == &requests[transfer]);
        CHECK(fdm_kv_admission_complete(admission, command.handle));
        count++;
    }
    CHECK(count);
    if (!cancelled) {
        /* 合成测试只结束请求引用，不声称已经执行过真正的 payload DMA。 */
        CHECK(fdm_kv_admission_close(admission, transfer));
    }
    CHECK(fdm_kv_admission_retire(admission, transfer));
}

static void test_command_descriptor_pipeline(void)
{
    FDMKV_Ingress *ingress = create();
    FDMKV_Admission *admission = fdm_kv_ingress_admission(ingress);
    FDMKV_AdmissionInfo granted;
    TestDma dma = {0};
    uint8_t wire[64];
    uint64_t accepted = 0;
    make_command(wire, 1, 0, 1024);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_SLOT);
    CHECK(granted.transfer_id == 1 && granted.slot == 0 && dma.reads == 0);
    make_command(wire, 2, 512, 512);
    make_descriptor(&dma, 2, 10);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[2]) == FDM_KV_ADMIT_WAIT);
    memset(&granted, 0xa5, sizeof(granted));
    FDMKV_AdmissionInfo unchanged = granted;
    CHECK(fdm_kv_ingress_step(ingress, NULL, NULL, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_IDLE);
    CHECK(!memcmp(&granted, &unchanged, sizeof(granted)));
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_DESCRIPTOR);
    CHECK(!memcmp(&granted, &unchanged, sizeof(granted)));
    CHECK(dma.reads == 1);
    make_command(wire, 2, 0, 512);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[2]) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_IDLE);
    CHECK(dma.reads == 1);
    make_command(wire, 3, 0, 1024);
    make_descriptor(&dma, 3, 0);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[3]) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_SLOT);
    CHECK(granted.transfer_id == 3 && granted.slot == 1 && dma.reads == 2);
    CHECK(!fdm_kv_ingress_destroy(ingress));
    finish(ingress, 3, false);
    accepted = 10;
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, eligible, &accepted,
                              &granted) == FDM_KV_INGRESS_SLOT);
    CHECK(granted.transfer_id == 2 && granted.slot == 1 && dma.reads == 2);
    finish(ingress, 2, false);
    finish(ingress, 1, false);
    CHECK(fdm_kv_admission_stats(admission).retired_prefix == 3);
    CHECK(fdm_kv_ingress_destroy(ingress));
}

static void test_dma_error(bool malformed)
{
    FDMKV_Ingress *ingress = create();
    TestDma dma = {0};
    FDMKV_AdmissionInfo granted;
    uint8_t wire[64];
    make_command(wire, 1, 0, 1024);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_ingress_step(ingress, NULL, NULL, NULL, NULL,
                              &granted) == FDM_KV_INGRESS_SLOT);
    make_command(wire, 2, 0, 1024);
    make_descriptor(&dma, 2, 0);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[2]) == FDM_KV_ADMIT_WAIT);
    if (malformed) {
        dma.descriptors[2][24]++;
    } else {
        dma.fail = true;
    }
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, NULL, NULL,
                              &granted) == FDM_KV_INGRESS_FAILED);
    CHECK(fdm_kv_admission_info(fdm_kv_ingress_admission(ingress), 2, &granted));
    CHECK(!granted.descriptor_reading && !granted.descriptor_valid);
    CHECK(fdm_kv_ingress_step(ingress, read_descriptor, &dma, NULL, NULL,
                              &granted) == FDM_KV_INGRESS_FAILED);
    CHECK(dma.reads == 1);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[2]) == FDM_KV_ADMIT_FAILED);
    finish(ingress, 1, true);
    finish(ingress, 2, true);
    CHECK(fdm_kv_ingress_destroy(ingress));
}

static void test_command_validation(void)
{
    FDMKV_Ingress *ingress = create();
    uint8_t wire[64];
    const size_t bad_offsets[] = {0, 1, 4, 16, 24, 40, 48, 52, 60};
    for (size_t index = 0; index < sizeof(bad_offsets) / sizeof(bad_offsets[0]); index++) {
        make_command(wire, 1, 0, 1024);
        if (bad_offsets[index] == 24) {
            put_le(wire, 24, 0, 8);
        } else {
            wire[bad_offsets[index]] ^= 1;
        }
        CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_INVALID);
    }
    make_command(wire, 1, 0, 1024);
    put_le(wire, 8, 0, 8);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_INVALID);
    make_command(wire, 1, 0, 1024);
    put_le(wire, 56, 1, 4);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_ID_WINDOW);
    make_command(wire, 1, 0, 1024);
    put_le(wire, 40, INPUT_BASE - 512, 8);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 64, &requests[1]) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 63, &requests[1]) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_ingress_submit(ingress, wire, 65, &requests[1]) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_ingress_submit(ingress, NULL, 64, &requests[1]) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_admission_stats(fdm_kv_ingress_admission(ingress)).packets == 0);
    CHECK(fdm_kv_ingress_destroy(ingress));
}

int main(void)
{
    test_command_descriptor_pipeline();
    test_dma_error(false);
    test_dma_error(true);
    test_command_validation();
    CHECK(fdm_kv_ingress_destroy(NULL));
    puts("PASS: KV ingress command decoding, descriptor reads, cache and failure cleanup");
    return 0;
}

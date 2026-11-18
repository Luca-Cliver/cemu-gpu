#include "fdm_kv_admission.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static int requests[64];

static FDMKV_AdmissionConfig configuration(void)
{
    return (FDMKV_AdmissionConfig){
        .identity = {.session_id = 41, .generation = 7},
        .geometry = {.batches = 2, .layers = 3, .heads = 2, .head_dim = 128,
                     .element_bytes = 2, .max_tokens = 4096},
        .packets = 4, .commands = 8, .normal_slots = 1,
        .identity_window = 16, .max_packet_bytes = 4096,
        .memory_budget = 1024 * 1024,
    };
}

static FDMKV_Admission *create(void)
{
    FDMKV_AdmissionConfig config = configuration();
    FDMKV_Admission *admission = fdm_kv_admission_create(&config);
    CHECK(admission);
    return admission;
}

static FDMKV_AdmissionResult push(FDMKV_Admission *admission, uint64_t transfer,
                                 uint64_t offset, uint32_t bytes)
{
    FDMKV_AdmissionConfig config = configuration();
    return fdm_kv_admission_push(admission, &config.identity, transfer,
        0x1000 + transfer * 128, 1024, offset, bytes, &requests[transfer % 64]);
}

static FDMKV_AdmissionInfo schedule(FDMKV_Admission *admission, uint64_t transfer)
{
    FDMKV_AdmissionInfo info;
    CHECK(fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    CHECK(info.transfer_id == transfer && info.slot == 0);
    return info;
}

static FDMKV_AdmissionCommand pop(FDMKV_Admission *admission, uint64_t transfer)
{
    FDMKV_AdmissionCommand command;
    CHECK(fdm_kv_admission_pop(admission, transfer, &command));
    CHECK(command.transfer_id == transfer);
    CHECK(command.request == &requests[transfer % 64]);
    return command;
}

static void finish(FDMKV_Admission *admission, uint64_t transfer)
{
    FDMKV_AdmissionCommand command = pop(admission, transfer);
    CHECK(!command.cancelled);
    CHECK(fdm_kv_admission_close(admission, transfer));
    CHECK(!fdm_kv_admission_retire(admission, transfer));
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(!fdm_kv_admission_complete(admission, command.handle));
    CHECK(fdm_kv_admission_retire(admission, transfer));
}

static void put_le(uint8_t *wire, size_t offset, uint64_t value, size_t bytes)
{
    for (size_t index = 0; index < bytes; index++) {
        wire[offset + index] = value >> (index * 8);
    }
}

static void descriptor(uint8_t *wire, uint64_t transfer, uint64_t token)
{
    memset(wire, 0, 96);
    put_le(wire, 0, CEMU_FDM_KV_ADMISSION_MAGIC, 4);
    put_le(wire, 4, 1, 4);
    put_le(wire, 8, 96, 4);
    put_le(wire, 12, FDM_KV_OP_APPEND, 4);
    put_le(wire, 16, 41, 8);
    put_le(wire, 24, 7, 8);
    put_le(wire, 32, transfer, 8);
    put_le(wire, 40, transfer + 100, 8);
    put_le(wire, 48, 1024, 8);
    put_le(wire, 56, token, 8);
    put_le(wire, 76, 1, 4);
    put_le(wire, 80, 1, 4);
    put_le(wire, 84, 1, 4);
}

static bool eligible(void *opaque, const FDMKV_AdmissionDescriptor_t *parsed)
{
    uint64_t *accepted = opaque;
    return parsed->token_first == *accepted;
}

static void test_interleaved_and_lifetimes(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionInfo info;
    CHECK(push(admission, 2, 512, 512) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 2);
    CHECK(push(admission, 1, 512, 512) == FDM_KV_ADMIT_WAIT);
    CHECK(push(admission, 2, 0, 512) == FDM_KV_ADMIT_OK);
    CHECK(push(admission, 1, 0, 512) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_info(admission, 2, &info));
    CHECK(info.commands == 2 && info.slot == 0);
    CHECK(!fdm_kv_admission_destroy(admission));
    CHECK(!fdm_kv_admission_close(admission, 2));
    FDMKV_AdmissionCommand command = pop(admission, 2);
    CHECK(command.offset == 512 && !command.cancelled);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(fdm_kv_admission_pin(admission, 2));
    command = pop(admission, 2);
    CHECK(command.offset == 0);
    CHECK(fdm_kv_admission_close(admission, 2));
    CHECK(push(admission, 2, 0, 512) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(!fdm_kv_admission_retire(admission, 2));
    CHECK(fdm_kv_admission_unpin(admission, 2));
    CHECK(!fdm_kv_admission_unpin(admission, 2));
    CHECK(fdm_kv_admission_retire(admission, 2));
    CHECK(push(admission, 2, 0, 512) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_admission_stats(admission).retired_prefix == 0);
    schedule(admission, 1);
    command = pop(admission, 1);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    finish(admission, 1);
    CHECK(fdm_kv_admission_stats(admission).retired_prefix == 2);
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_rescue_descriptor_and_fairness(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionInfo info;
    FDMKV_AdmissionCommand command;
    uint8_t wire[96];
    uint64_t accepted = 3;
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    CHECK(!fdm_kv_admission_descriptor_begin(admission, &info));
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    CHECK(info.transfer_id == 2);
    CHECK(!fdm_kv_admission_descriptor_begin(admission, &info));
    descriptor(wire, 2, 6);
    CHECK(fdm_kv_admission_descriptor_end(admission, 2, wire, 96));
    CHECK(!fdm_kv_admission_descriptor_end(admission, 2, wire, 96));
    CHECK(!fdm_kv_admission_schedule(admission, eligible, &accepted, &info));
    CHECK(!fdm_kv_admission_pop(admission, 2, &command));
    CHECK(push(admission, 3, 512, 512) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    CHECK(info.transfer_id == 3);
    CHECK(push(admission, 3, 0, 512) == FDM_KV_ADMIT_WAIT);
    CHECK(!fdm_kv_admission_descriptor_begin(admission, &info));
    descriptor(wire, 3, 3);
    CHECK(fdm_kv_admission_descriptor_end(admission, 3, wire, 96));
    CHECK(fdm_kv_admission_schedule(admission, eligible, &accepted, &info));
    CHECK(info.transfer_id == 3 && info.slot == 1);
    CHECK(fdm_kv_admission_stats(admission).descriptor_reads == 2);
    command = pop(admission, 3);
    CHECK(command.slot == 1 && command.offset == 512);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    finish(admission, 3);
    accepted = 6;
    CHECK(fdm_kv_admission_schedule(admission, eligible, &accepted, &info));
    CHECK(info.transfer_id == 2 && info.slot == 1);
    CHECK(fdm_kv_admission_stats(admission).descriptor_reads == 2);
    finish(admission, 2);
    finish(admission, 1);
    CHECK(fdm_kv_admission_stats(admission).retired_prefix == 3);
    CHECK(fdm_kv_admission_destroy(admission));

    admission = create();
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    CHECK(push(admission, 3, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    finish(admission, 1);
    CHECK(push(admission, 4, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 3);
    finish(admission, 3);
    schedule(admission, 2);
    finish(admission, 2);
    schedule(admission, 4);
    finish(admission, 4);
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_descriptor_race_and_failure(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionInfo info;
    uint8_t wire[96];
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    finish(admission, 1);
    schedule(admission, 2);
    FDMKV_AdmissionCommand command = pop(admission, 2);
    CHECK(fdm_kv_admission_close(admission, 2));
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(!fdm_kv_admission_retire(admission, 2));
    descriptor(wire, 2, 0);
    CHECK(fdm_kv_admission_descriptor_end(admission, 2, wire, 96));
    CHECK(fdm_kv_admission_retire(admission, 2));
    CHECK(fdm_kv_admission_destroy(admission));

    admission = create();
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    descriptor(wire, 1, 0);
    wire[16]++;
    CHECK(!fdm_kv_admission_descriptor_end(admission, 1, wire, 96));
    CHECK(fdm_kv_admission_stats(admission).failed);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_FAILED);
    CHECK(!fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    command = pop(admission, 1);
    CHECK(command.cancelled && command.slot == UINT32_MAX);
    CHECK(!fdm_kv_admission_retire(admission, 1));
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(fdm_kv_admission_retire(admission, 1));
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_capacity_and_stale_handles(void)
{
    FDMKV_AdmissionConfig config = configuration();
    config.commands = 4;
    FDMKV_Admission *admission = fdm_kv_admission_create(&config);
    CHECK(admission);
    CHECK(push(admission, 1, 0, 512) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    CHECK(push(admission, 1, 512, 512) == FDM_KV_ADMIT_OK);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(push(admission, 3, 0, 1024) == FDM_KV_ADMIT_WAIT);
    FDMKV_AdmissionCommand command = pop(admission, 1);
    CHECK(push(admission, 4, 0, 1024) == FDM_KV_ADMIT_CAPACITY);
    CHECK(fdm_kv_admission_stats(admission).commands == 4);
    CHECK(fdm_kv_admission_stats(admission).packets == 3);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(push(admission, 4, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(!fdm_kv_admission_complete(admission, command.handle));
    CHECK(!fdm_kv_admission_complete(admission, UINT64_MAX));
    CHECK(fdm_kv_admission_pin(admission, 1));
    fdm_kv_admission_fail(admission);
    CHECK(!fdm_kv_admission_pin(admission, 1));
    for (uint64_t transfer = 1; transfer <= 4; transfer++) {
        command = pop(admission, transfer);
        CHECK(command.cancelled);
        CHECK(fdm_kv_admission_complete(admission, command.handle));
        if (transfer == 1) {
            CHECK(!fdm_kv_admission_retire(admission, transfer));
            CHECK(fdm_kv_admission_unpin(admission, transfer));
        }
        CHECK(fdm_kv_admission_retire(admission, transfer));
    }
    CHECK(fdm_kv_admission_destroy(admission));

    admission = create();
    for (uint64_t transfer = 1; transfer <= 4; transfer++) {
        CHECK(push(admission, transfer, 0, 1024) == FDM_KV_ADMIT_WAIT);
    }
    CHECK(push(admission, 5, 0, 1024) == FDM_KV_ADMIT_CAPACITY);
    CHECK(fdm_kv_admission_stats(admission).commands == 4);
    for (uint64_t transfer = 1; transfer <= 4; transfer++) {
        schedule(admission, transfer);
        finish(admission, transfer);
    }
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_invalid_and_budget(void)
{
    FDMKV_AdmissionConfig config = configuration();
    CHECK(!fdm_kv_admission_create(NULL));
    CHECK(fdm_kv_admission_destroy(NULL));
    config.memory_budget = 1;
    CHECK(!fdm_kv_admission_create(&config));
    config = configuration();
    config.normal_slots = config.packets;
    CHECK(!fdm_kv_admission_create(&config));
    config = configuration();
    config.identity_window = 1;
    CHECK(!fdm_kv_admission_create(&config));
    config = configuration();
    config.commands = 1;
    CHECK(!fdm_kv_admission_create(&config));
    config = configuration();
    FDMKV_Admission *admission = create();
    size_t memory = fdm_kv_admission_stats(admission).memory_bytes;
    CHECK(memory > 0 && memory < config.memory_budget);
    CHECK(fdm_kv_admission_destroy(admission));
    config.memory_budget = memory - 1;
    CHECK(!fdm_kv_admission_create(&config));
    config.memory_budget++;
    admission = fdm_kv_admission_create(&config);
    CHECK(admission);
    CHECK(push(admission, 0, 0, 1024) == FDM_KV_ADMIT_INVALID);
    CHECK(push(admission, 17, 0, 1024) == FDM_KV_ADMIT_ID_WINDOW);
    CHECK(push(admission, 1, UINT64_MAX - 511, 512) == FDM_KV_ADMIT_INVALID);
    CHECK(push(admission, 1, 512, 1024) == FDM_KV_ADMIT_INVALID);
    CHECK(push(admission, 1, 0, 0) == FDM_KV_ADMIT_INVALID);
    CHECK(push(admission, 1, 1, 512) == FDM_KV_ADMIT_INVALID);
    config.identity.generation++;
    CHECK(fdm_kv_admission_push(admission, &config.identity, 1, 4096,
          1024, 0, 1024, requests) == FDM_KV_ADMIT_INVALID);
    config.identity.generation--;
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_push(admission, &config.identity, 1, 8192,
          1024, 0, 1024, requests) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_admission_push(admission, &config.identity, 1, 4224,
          1536, 0, 1024, requests) == FDM_KV_ADMIT_INVALID);
    CHECK(fdm_kv_admission_stats(admission).commands == 1);
    schedule(admission, 1);
    finish(admission, 1);
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_abort_during_descriptor(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionInfo info;
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    fdm_kv_admission_fail(admission);
    FDMKV_AdmissionCommand command = pop(admission, 1);
    CHECK(command.cancelled);
    CHECK(fdm_kv_admission_complete(admission, command.handle));
    CHECK(!fdm_kv_admission_retire(admission, 1));
    CHECK(!fdm_kv_admission_descriptor_end(admission, 1, NULL, 0));
    CHECK(fdm_kv_admission_retire(admission, 1));
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_retirement_wraparound(void)
{
    FDMKV_Admission *admission = create();
    for (uint64_t base = 1; base < 12001; base += 3) {
        CHECK(push(admission, base + 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
        CHECK(push(admission, base, 0, 1024) == FDM_KV_ADMIT_WAIT);
        CHECK(push(admission, base + 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
        schedule(admission, base + 2);
        finish(admission, base + 2);
        CHECK(push(admission, base + 2, 0, 1024) == FDM_KV_ADMIT_INVALID);
        schedule(admission, base);
        finish(admission, base);
        CHECK(fdm_kv_admission_stats(admission).retired_prefix == base);
        schedule(admission, base + 1);
        finish(admission, base + 1);
        CHECK(fdm_kv_admission_stats(admission).retired_prefix == base + 2);
        CHECK(push(admission, base, 0, 1024) == FDM_KV_ADMIT_INVALID);
    }
    CHECK(fdm_kv_admission_stats(admission).commands == 0);
    CHECK(fdm_kv_admission_stats(admission).packets == 0);
    CHECK(fdm_kv_admission_stats(admission).waiting_packets == 0);
    CHECK(fdm_kv_admission_stats(admission).peak_packets == 3);
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_abort_active_and_enumeration(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionInfo info;
    uint32_t cursor = 0;
    CHECK(!fdm_kv_admission_next(admission, &cursor, &info));
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    FDMKV_AdmissionCommand active = pop(admission, 1);
    CHECK(!active.cancelled);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    CHECK(fdm_kv_admission_pin(admission, 1));
    fdm_kv_admission_fail(admission);
    CHECK(!fdm_kv_admission_retire(admission, 1));
    CHECK(!fdm_kv_admission_destroy(admission));
    CHECK(fdm_kv_admission_complete(admission, active.handle));
    CHECK(!fdm_kv_admission_retire(admission, 1));
    CHECK(fdm_kv_admission_unpin(admission, 1));
    CHECK(!fdm_kv_admission_descriptor_end(admission, 2, NULL, 0));
    cursor = 0;
    uint32_t packets = 0;
    while (fdm_kv_admission_next(admission, &cursor, &info)) {
        FDMKV_AdmissionCommand command;
        while (fdm_kv_admission_pop(admission, info.transfer_id, &command)) {
            CHECK(command.cancelled);
            CHECK(fdm_kv_admission_complete(admission, command.handle));
        }
        CHECK(fdm_kv_admission_retire(admission, info.transfer_id));
        packets++;
    }
    CHECK(packets == 2);
    cursor = 0;
    CHECK(!fdm_kv_admission_next(admission, &cursor, &info));
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_multiple_normal_slots(void)
{
    FDMKV_AdmissionConfig config = configuration();
    config.normal_slots = 2;
    FDMKV_Admission *admission = fdm_kv_admission_create(&config);
    CHECK(admission);
    FDMKV_AdmissionInfo info;
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(push(admission, 2, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(push(admission, 3, 0, 1024) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    CHECK(info.transfer_id == 1 && info.slot == 0);
    CHECK(fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    CHECK(info.transfer_id == 2 && info.slot == 1);
    CHECK(!fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    finish(admission, 2);
    CHECK(fdm_kv_admission_schedule(admission, NULL, NULL, &info));
    CHECK(info.transfer_id == 3 && info.slot == 1);
    finish(admission, 1);
    finish(admission, 3);
    CHECK(fdm_kv_admission_destroy(admission));
}

static void test_drain_cannot_use_rescue(void)
{
    FDMKV_Admission *admission = create();
    FDMKV_AdmissionConfig config = configuration();
    FDMKV_AdmissionInfo info;
    uint8_t wire[96];
    uint64_t accepted = 0;
    CHECK(push(admission, 1, 0, 1024) == FDM_KV_ADMIT_WAIT);
    schedule(admission, 1);
    CHECK(fdm_kv_admission_push(admission, &config.identity, 2, 8192,
          512, 0, 512, &requests[2]) == FDM_KV_ADMIT_WAIT);
    CHECK(fdm_kv_admission_descriptor_begin(admission, &info));
    descriptor(wire, 2, 0);
    put_le(wire, 12, FDM_KV_OP_DRAIN, 4);
    put_le(wire, 48, 512, 8);
    put_le(wire, 76, 0, 4);
    put_le(wire, 80, 0, 4);
    put_le(wire, 84, 0, 4);
    CHECK(fdm_kv_admission_descriptor_end(admission, 2, wire, 96));
    CHECK(!fdm_kv_admission_schedule(admission, eligible, &accepted, &info));
    finish(admission, 1);
    schedule(admission, 2);
    finish(admission, 2);
    CHECK(fdm_kv_admission_destroy(admission));
}

int main(void)
{
    test_interleaved_and_lifetimes();
    test_rescue_descriptor_and_fairness();
    test_descriptor_race_and_failure();
    test_capacity_and_stale_handles();
    test_invalid_and_budget();
    test_abort_during_descriptor();
    test_retirement_wraparound();
    test_abort_active_and_enumeration();
    test_multiple_normal_slots();
    test_drain_cannot_use_rescue();
    puts("PASS: FDM admission identity, command ownership, scheduling and retirement");
    return 0;
}

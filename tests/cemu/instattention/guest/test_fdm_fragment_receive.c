#include "../../../../hw/femu/fdm_kv_receive.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

typedef struct Fixture {
    FDMKV_Buffer_t buffer;
    FDMKV_InputSlot_t slots[2];
    FDMKV_ReceiveState_t receive[2];
    uint64_t received_head;
    uint8_t input[2][4096];
    uint8_t bitmap[2][128];
} Fixture;

static void initialize(Fixture *fixture)
{
    memset(fixture, 0, sizeof(*fixture));
    fixture->buffer = (FDMKV_Buffer_t) {
        .version = CEMU_FDM_KV_BUFFER_VERSION,
        .initialized = 1,
        .identity = {.session_id = 17, .generation = 29},
        .layout.geometry = {.batches = 1, .layers = 1, .heads = 1,
            .head_dim = 128, .max_tokens = 64, .element_bytes = 2},
        .append_max_tokens = 64, .row_bytes = 256,
        .input_bytes = sizeof(fixture->input[0]), .input_slots = 2,
        .slots = fixture->slots, .received_heads = &fixture->received_head,
        .next_receive_id = 1, .next_aggregate_id = 1,
        .input = fixture->input[0], .receive = &fixture->receive[0],
    };
    for (uint32_t index = 0; index < 2; index++) {
        fixture->slots[index].input = fixture->input[index];
        fixture->slots[index].receive = &fixture->receive[index];
        fixture->receive[index].received_bitmap = fixture->bitmap[index];
        fixture->receive[index].bitmap_bytes = sizeof(fixture->bitmap[index]);
        fixture->receive[index].next_request_id = 1;
    }
}

static FDMKV_Fragment metadata(uint64_t offset, uint64_t length)
{
    return (FDMKV_Fragment) {
        .session_id = 17, .generation = 29,
        .payload_bytes = 2048, .payload_offset = offset, .payload_length = length,
        .head_count = 1, .token_count = 4, .batch_count = 1,
        .head_dim = 128, .element_bytes = 2,
    };
}

static uint32_t acquire(Fixture *fixture, FDMKV_Fragment fragment, uint32_t *wire_bytes)
{
    uint8_t header[512];
    CHECK(fdm_kv_fragment_encode(&fragment, header, sizeof(header), wire_bytes));
    uint32_t slot;
    uint8_t *destination;
    CHECK(fdm_kv_fragment_acquire(&fixture->buffer, *wire_bytes, &slot, &destination) ==
          FDM_KV_RECEIVE_ACCEPTED);
    CHECK(destination == fixture->input[slot]);
    CHECK(!fixture->slots[slot].transfer_id);
    CHECK(fixture->slots[slot].dma_active);
    memcpy(destination, header, sizeof(header));
    memset(destination + 512, 0x6b, fragment.payload_length);
    memset(destination + 512 + fragment.payload_length, 0,
           *wire_bytes - 512 - fragment.payload_length);
    return slot;
}

static void consume(Fixture *fixture, uint32_t slot)
{
    CHECK(fdm_kv_slot_begin_unordered(&fixture->buffer, slot));
    CHECK(!fdm_kv_fragment_release(&fixture->buffer, slot));
    /* 此测试只模拟算子的消费结束，不宣称已验证 KV 聚合或 NAND 写回。 */
    fixture->receive[slot].state = FDM_KV_RX_AGGREGATED;
    CHECK(fdm_kv_fragment_release(&fixture->buffer, slot));
    CHECK(!fdm_kv_fragment_release(&fixture->buffer, slot));
    CHECK(fixture->buffer.input == fixture->input[0]);
    CHECK(fixture->receive[slot].received_bitmap == fixture->bitmap[slot]);
}

static void test_concurrent_slots(void)
{
    Fixture fixture;
    initialize(&fixture);
    memset(fixture.bitmap, 0xa5, sizeof(fixture.bitmap));
    uint32_t key_bytes, value_bytes;
    uint32_t key_slot = acquire(&fixture, metadata(0, 1024), &key_bytes);
    uint32_t value_slot = acquire(&fixture, metadata(1024, 1024), &value_bytes);
    CHECK(key_slot != value_slot);
    CHECK(fixture.slots[key_slot].dma_active && fixture.slots[value_slot].dma_active);
    uint32_t no_slot = 7;
    uint8_t *no_destination = fixture.input[0];
    CHECK(fdm_kv_fragment_acquire(&fixture.buffer, key_bytes, &no_slot, &no_destination) ==
          FDM_KV_RECEIVE_BUSY);
    CHECK(no_slot == UINT32_MAX && !no_destination);

    FDMKV_Fragment decoded;
    CHECK(!fdm_kv_slot_publish(&fixture.buffer, key_slot, UINT64_MAX));
    CHECK(fdm_kv_fragment_record(&fixture.buffer, value_slot, value_bytes, 100, &decoded) ==
          FDM_KV_RECEIVE_READY);
    CHECK(decoded.payload_offset == 1024);
    CHECK(!fdm_kv_slot_publish(&fixture.buffer, value_slot, 99));
    CHECK(!fdm_kv_slot_begin_unordered(&fixture.buffer, value_slot));
    CHECK(fdm_kv_slot_publish(&fixture.buffer, value_slot, 100));
    CHECK(fdm_kv_slot_begin_unordered(&fixture.buffer, value_slot));
    CHECK(fdm_kv_slot_pause_unordered(&fixture.buffer, value_slot));
    consume(&fixture, value_slot);
    CHECK(fixture.slots[key_slot].state == FDM_KV_SLOT_RECEIVING);

    uint32_t next_bytes;
    uint32_t next_slot = acquire(&fixture, metadata(768, 512), &next_bytes);
    CHECK(next_slot == value_slot);
    CHECK(fdm_kv_fragment_record(&fixture.buffer, next_slot, next_bytes, 101, &decoded) ==
          FDM_KV_RECEIVE_READY);
    FDMKV_FragmentCursor cursor;
    FDMKV_FragmentRun run;
    CHECK(fdm_kv_fragment_cursor_init(&cursor, &decoded));
    CHECK(fdm_kv_fragment_next(&cursor, &run));
    CHECK(run.kind == FDM_KV_TOKEN_K && run.token_first == 3 && run.token_count == 1);
    CHECK(fdm_kv_fragment_next(&cursor, &run));
    CHECK(run.kind == FDM_KV_TOKEN_V && run.token_first == 0 && run.token_count == 1);
    CHECK(!fdm_kv_fragment_next(&cursor, &run));
    CHECK(fdm_kv_fragment_record(&fixture.buffer, key_slot, key_bytes, 102, &decoded) ==
          FDM_KV_RECEIVE_READY);
    CHECK(fdm_kv_slot_publish(&fixture.buffer, key_slot, 102));
    CHECK(fdm_kv_slot_publish(&fixture.buffer, next_slot, 102));
    CHECK(fdm_kv_slot_begin_unordered(&fixture.buffer, key_slot));
    CHECK(!fdm_kv_slot_begin_unordered(&fixture.buffer, next_slot));
    CHECK(!fdm_kv_fragment_release(&fixture.buffer, next_slot));
    CHECK(fdm_kv_slot_pause_unordered(&fixture.buffer, key_slot));
    consume(&fixture, next_slot);
    consume(&fixture, key_slot);
    CHECK(fixture.received_head == 0 && fixture.buffer.next_receive_id == 1 &&
          fixture.buffer.next_aggregate_id == 1 && fixture.buffer.last_transfer_id == 0);
    for (size_t index = 0; index < sizeof(fixture.bitmap); index++) {
        CHECK(((uint8_t *)fixture.bitmap)[index] == 0xa5);
    }
    CHECK(fixture.input[key_slot][512] == 0x6b);
}

static void test_reuse(void)
{
    Fixture fixture;
    initialize(&fixture);
    for (uint32_t iteration = 0; iteration < 1000; iteration++) {
        uint32_t bytes;
        uint32_t slot = acquire(&fixture, metadata(0, 256), &bytes);
        FDMKV_Fragment decoded;
        CHECK(fdm_kv_fragment_record(&fixture.buffer, slot, bytes, iteration, &decoded) ==
              FDM_KV_RECEIVE_READY);
        CHECK(fdm_kv_slot_publish(&fixture.buffer, slot, iteration));
        consume(&fixture, slot);
    }
}

static void test_invalid(void)
{
    Fixture fixture;
    uint32_t slot;
    uint8_t *destination;
    const uint32_t invalid[] = {0, 511, 1023, 4608, UINT32_MAX};
    initialize(&fixture);
    for (size_t index = 0; index < sizeof(invalid) / sizeof(invalid[0]); index++) {
        CHECK(fdm_kv_fragment_acquire(&fixture.buffer, invalid[index], &slot, &destination) ==
              FDM_KV_RECEIVE_INVALID);
        CHECK(slot == UINT32_MAX && !destination);
    }
    fixture.buffer.draining = 1;
    CHECK(fdm_kv_fragment_acquire(&fixture.buffer, 1024, &slot, &destination) ==
          FDM_KV_RECEIVE_INVALID);
    fixture.buffer.draining = 0;
    fixture.buffer.sealed = 1;
    CHECK(fdm_kv_fragment_acquire(&fixture.buffer, 1024, &slot, &destination) ==
          FDM_KV_RECEIVE_INVALID);

    for (uint32_t error = 0; error < 7; error++) {
        initialize(&fixture);
        uint32_t bytes;
        slot = acquire(&fixture, metadata(0, 256), &bytes);
        switch (error) {
        case 0: fixture.input[slot][16]++; break;
        case 1: fixture.input[slot][24]++; break;
        case 2: fixture.input[slot][40] = 1; break;
        case 3: fixture.input[slot][96] = 1; break;
        case 4: fixture.input[slot][768] = 1; break;
        case 5: bytes += 512; break;
        case 6: fdm_kv_slot_fail(&fixture.buffer, slot); break;
        }
        FDMKV_Fragment decoded = {.session_id = 0};
        CHECK(fdm_kv_fragment_record(&fixture.buffer, slot, bytes, 0, &decoded) ==
              FDM_KV_RECEIVE_INVALID);
        CHECK(!decoded.session_id && fixture.buffer.failed);
        CHECK(fixture.slots[slot].state == FDM_KV_SLOT_FAILED);
        CHECK(!fixture.slots[slot].dma_active);
        CHECK(!fdm_kv_slot_publish(&fixture.buffer, slot, UINT64_MAX));
        CHECK(fdm_kv_fragment_acquire(&fixture.buffer, 1024, &slot, &destination) ==
              FDM_KV_RECEIVE_INVALID);
    }
}

static void test_legacy(void)
{
    Fixture fixture;
    initialize(&fixture);
    uint32_t slot;
    uint8_t *destination;
    CHECK(fdm_kv_slot_acquire(&fixture.buffer, 1, 1024, 0, 1024, &slot, &destination) ==
          FDM_KV_RECEIVE_ACCEPTED);
    FDMKV_AppendHeader_t header = {
        .magic = CEMU_FDM_KV_PACKET_MAGIC, .version = CEMU_FDM_KV_PACKET_VERSION,
        .header_bytes = 512, .operation = FDM_KV_OP_APPEND,
        .session_id = 17, .generation = 29, .request_id = 1,
        .wire_bytes = 1024, .payload_bytes = 512, .head_count = 1, .token_count = 1,
    };
    /* 当前测试环境为小端；旧头仍走原解析和整包位图，不能被片段接口改变。 */
    memcpy(destination, &header, sizeof(header));
    CHECK(fdm_kv_slot_record(&fixture.buffer, slot, 0, 1024, 100) == FDM_KV_RECEIVE_READY);
    CHECK(fixture.received_head == 1 && fixture.buffer.next_receive_id == 2);
    CHECK(fdm_kv_slot_publish(&fixture.buffer, slot, 100));
    CHECK(fdm_kv_slot_begin(&fixture.buffer, slot));
    fixture.receive[slot].state = FDM_KV_RX_AGGREGATED;
    CHECK(fdm_kv_slot_release(&fixture.buffer, slot));
    CHECK(fixture.buffer.next_aggregate_id == 2);
}

int main(void)
{
    test_concurrent_slots();
    test_reuse();
    test_invalid();
    test_legacy();
    puts("fragment receive: PASS (control lifecycle; DMA/aggregation simulated)");
    return 0;
}

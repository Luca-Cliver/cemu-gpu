#include "qemu/osdep.h"
#include "hw/femu/fdm_kv_buffer.h"
#include "hw/femu/fdm_kv_layout.h"
#include "hw/femu/fdm_kv_receive.h"
#include "hw/femu/fdm_kv_aggregate.h"
#include "tests/cemu/kernel/cemu_def.h"
#include <dlfcn.h>
#undef assert
#include <assert.h>

typedef long long (*ReorderFunction)(struct cemu_args *, FDMKV_Reorder *);

typedef struct ReorderFixture {
    FDMKV_InitParams_t params;
    FDMKV_Buffer_t *buffer;
    FDMKV_Reorder *reorder;
    void *addresses[2];
    long long lengths[2];
    struct cemu_args args;
    uint8_t *nand;
    uint8_t *written;
    uint64_t transfer;
} ReorderFixture;

static ReorderFunction aggregate;

static ReorderFixture *setup(void)
{
    ReorderFixture *fixture = g_new0(ReorderFixture, 1);
    fixture->params = (FDMKV_InitParams_t){
        .identity = { .namespace_id = 1, .session_id = 1, .generation = 1 },
        .geometry = { .batches = 2, .layers = 2, .heads = 2, .head_dim = 128,
            .max_tokens = 531, .channels_per_page = 8, .element_bytes = 2, .page_bytes = 4096 },
        .meta_addr = g_malloc0(256 * 1024), .meta_bytes = 256 * 1024,
        .data_addr = g_malloc0(8 * 1024 * 1024), .data_bytes = 8 * 1024 * 1024,
        .input_bytes = 1024 * 1024, .input_slots = 2,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
        .reorder_window_tokens = 512, .reorder = &fixture->reorder,
    };
    assert(fdm_kv_buffer_init(&fixture->params, &fixture->buffer));
    fixture->addresses[0] = fixture->params.meta_addr;
    fixture->addresses[1] = fixture->params.data_addr;
    fixture->lengths[0] = fixture->params.meta_bytes;
    fixture->lengths[1] = fixture->params.data_bytes;
    fixture->args = (struct cemu_args){ .numr = 2, .mr_addr = fixture->addresses,
        .mr_len = fixture->lengths, .cparam1 = CEMU_FDM_KV_AGGREGATE_COMMAND, .cparam2 = 10 };
    fixture->nand = g_malloc0(fixture->buffer->layout.total_pages * 4096);
    fixture->written = g_malloc0(fixture->buffer->layout.total_pages);
    return fixture;
}

static void teardown(ReorderFixture *fixture)
{
    g_free(fixture->nand);
    g_free(fixture->written);
    g_free(fixture->params.meta_addr);
    g_free(fixture->params.data_addr);
    g_free(fixture);
}

static uint16_t value(uint32_t batch, uint32_t head, uint32_t token,
                       uint32_t channel, bool values)
{
    return 1 + batch * 10000 + head * 2000 + token * 7 + channel + values * 30000;
}

static void packet(ReorderFixture *fixture, uint32_t slot_index, uint32_t first,
                     uint32_t tokens, uint32_t batches, uint32_t heads)
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    assert(slot->state == FDM_KV_SLOT_EMPTY);
    uint64_t payload = 2ULL * batches * heads * tokens * buffer->row_bytes;
    FDMKV_AppendHeader_t header = {
        .magic = CEMU_FDM_KV_PACKET_MAGIC, .version = CEMU_FDM_KV_LAYER_PACKET_VERSION,
        .header_bytes = 512, .operation = FDM_KV_OP_APPEND,
        .session_id = 1, .generation = 1, .request_id = 100 + ++fixture->transfer,
        .payload_bytes = payload, .wire_bytes = (512 + payload + 511) / 512 * 512,
        .batch_count = batches, .head_count = heads, .token_first = first, .token_count = tokens,
    };
    assert(header.wire_bytes <= buffer->input_bytes);
    memset(slot->input, 0, header.wire_bytes);
    memcpy(slot->input, &header, sizeof(header));
    uint16_t *keys = (void *)(slot->input + 512);
    uint16_t *values = (void *)(slot->input + 512 + payload / 2);
    for (uint32_t batch = 0; batch < batches; batch++) {
        for (uint32_t head = 0; head < heads; head++) {
            for (uint32_t token = 0; token < tokens; token++) {
                for (uint32_t channel = 0; channel < 128; channel++) {
                    uint64_t index = (((uint64_t)batch * heads + head) * tokens + token) * 128 + channel;
                    keys[index] = value(batch, head, first + token, channel, false);
                    values[index] = value(batch, head, first + token, channel, true);
                }
            }
        }
    }
    /* 接收器另有组合测试；这里直接构造已经完整校验、尚待模型时间的 input。 */
    slot->transfer_id = fixture->transfer;
    slot->wire_bytes = header.wire_bytes;
    slot->state = FDM_KV_SLOT_RECEIVED;
    slot->receive->header = header;
    slot->receive->header_valid = 1;
    slot->receive->state = FDM_KV_RX_READY;
    slot->receive->max_write_ready_ns = 10;
    assert(!fdm_kv_slot_publish(buffer, slot_index, 9));
    assert(fdm_kv_slot_publish(buffer, slot_index, 10));
    assert(fdm_kv_slot_begin_unordered(buffer, slot_index));
}

static void finish(ReorderFixture *fixture, uint32_t slot)
{
    long long result;
    do {
        result = aggregate(&fixture->args, fixture->reorder);
        if (result == FDM_KV_AGGREGATE_PROGRESS) {
            assert(fdm_kv_slot_pause_unordered(fixture->buffer, slot));
            assert(fdm_kv_slot_begin_unordered(fixture->buffer, slot));
        }
    } while (result == FDM_KV_AGGREGATE_PROGRESS);
    if (result != FDM_KV_AGGREGATE_OK) {
        fprintf(stderr, "aggregate result=%lld token=%" PRIu64 " batch=%u progress=%u free=%u\n",
                result, fixture->buffer->receive->header.token_first,
                fixture->buffer->receive->aggregate_batch,
                fixture->buffer->receive->aggregate_tokens, fixture->buffer->free_pages);
    }
    assert(result == FDM_KV_AGGREGATE_OK);
    assert(fdm_kv_slot_release_unordered(fixture->buffer, slot));
    assert(fixture->buffer->next_aggregate_id == 1);
    assert(!fixture->reorder->reserved_transfer[slot]);
}

static uint32_t hash_slot(FDMKV_Buffer_t *buffer, uint64_t key)
{
    uint64_t hash = key * UINT64_C(0x9e3779b97f4a7c15);
    return (hash ^ (hash >> 32)) & (buffer->hash_size - 1);
}

static void writeback_ready(ReorderFixture *fixture)
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    for (uint32_t domain = 0; domain < buffer->domains; domain++) {
        FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
        while (block->first) {
            uint32_t index = block->first;
            FDMKV_StagedPage_t *page = &buffer->staged[index];
            assert(page->ready && !fixture->written[page->key]);
            memcpy(fixture->nand + page->key * 4096, fdm_kv_page_data(buffer, index), 4096);
            fixture->written[page->key] = 1;
            uint32_t *link = &buffer->page_hash[hash_slot(buffer, page->key)];
            while (*link != index) {
                assert(*link);
                link = &buffer->staged[*link].hash_next;
            }
            *link = page->hash_next;
            block->first = page->next;
            if (!--block->count) {
                block->last = 0;
            }
            page->next = buffer->free_page;
            buffer->free_page = index;
            buffer->free_pages++;
            buffer->stats.staged_pages--;
        }
    }
}

static void check_data(ReorderFixture *fixture, uint32_t first, uint32_t count)
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    for (uint32_t batch = 0; batch < 2; batch++) {
        for (uint32_t head = 0; head < 2; head++) {
            for (uint32_t kind = 0; kind < 3; kind++) {
                for (uint32_t token = first; token < first + count; token++) {
                    for (uint32_t channel = 0; channel < 128; channel++) {
                        const FDMKV_Layout_t *layout = &buffer->layout;
                        uint32_t capacity = kind == FDM_KV_CHANNEL_K ? layout->channel_group_tokens :
                                                                                     layout->token_group_tokens;
                        uint64_t token_pages = (layout->geometry.max_tokens + layout->token_group_tokens - 1) /
                                               layout->token_group_tokens;
                        uint64_t key = (batch * layout->geometry.layers * layout->geometry.heads + head) *
                                       layout->pages_per_head;
                        key += kind == FDM_KV_CHANNEL_K ? token_pages +
                            (token / capacity) * layout->channel_group_pages + channel / 8 :
                            (kind == FDM_KV_TOKEN_V ? layout->pages_per_head - token_pages : 0) + token / capacity;
                        uint64_t offset = kind == FDM_KV_CHANNEL_K ?
                            ((channel % 8) * capacity + token % capacity) * 2 :
                            (token % capacity) * buffer->row_bytes + channel * 2;
                        uint32_t index = buffer->page_hash[hash_slot(buffer, key)];
                        while (index && buffer->staged[index].key != key) {
                            index = buffer->staged[index].hash_next;
                        }
                        const uint8_t *data = index ? fdm_kv_page_data(buffer, index) :
                                                      fixture->nand + key * 4096;
                        assert(index || fixture->written[key]);
                        uint16_t actual;
                        memcpy(&actual, data + offset, 2);
                        assert(actual == value(batch, head, token, channel, kind == FDM_KV_TOKEN_V));
                    }
                }
            }
        }
    }
}

static void test_holes_and_writeback(void)
{
    ReorderFixture *fixture = setup();
    packet(fixture, 0, 32, 32, 2, 2);
    finish(fixture, 0);
    assert(!fixture->buffer->head_states[0].accepted);
    assert(fdm_kv_token_done(fixture->reorder, 0, 32));
    assert(!fdm_kv_token_done(fixture->reorder, 0, 0));
    check_data(fixture, 32, 32);
    writeback_ready(fixture);
    check_data(fixture, 32, 32);
    packet(fixture, 0, 0, 32, 2, 2);
    finish(fixture, 0);
    assert(fixture->buffer->head_states[0].accepted == 64);
    assert(fixture->buffer->head_states[4].accepted == 64);
    assert(!fixture->buffer->head_states[2].accepted);
    check_data(fixture, 0, 64);
    packet(fixture, 0, 256, 32, 2, 2);
    finish(fixture, 0);
    packet(fixture, 0, 64, 192, 2, 2);
    finish(fixture, 0);
    assert(fixture->buffer->head_states[0].accepted == 288);
    check_data(fixture, 0, 288);
    writeback_ready(fixture);
    check_data(fixture, 0, 288);
    teardown(fixture);
}

static void unchanged_call(ReorderFixture *fixture, long long expected)
{
    void *meta = g_memdup2(fixture->params.meta_addr, fixture->params.meta_bytes);
    void *data = g_memdup2(fixture->params.data_addr, fixture->params.data_bytes);
    assert(aggregate(&fixture->args, fixture->reorder) == expected);
    assert(!memcmp(meta, fixture->params.meta_addr, fixture->params.meta_bytes));
    assert(!memcmp(data, fixture->params.data_addr, fixture->params.data_bytes));
    g_free(meta);
    g_free(data);
}

static void test_preflight(void)
{
    ReorderFixture *fixture = setup();
    packet(fixture, 0, 32, 32, 2, 2);
    fixture->buffer->head_states[5].readers = 1;
    unchanged_call(fixture, FDM_KV_AGGREGATE_BUSY);
    fixture->buffer->head_states[5].readers = 0;
    fixture->reorder->window_tokens = 63;
    unchanged_call(fixture, FDM_KV_AGGREGATE_BUSY);
    fixture->reorder->window_tokens = 512;
    uint32_t free_pages = fixture->buffer->free_pages;
    fixture->buffer->free_pages = 25;
    unchanged_call(fixture, FDM_KV_AGGREGATE_NO_SPACE);
    fixture->buffer->free_pages = free_pages;
    fixture->args.cparam2 = 9;
    unchanged_call(fixture, FDM_KV_AGGREGATE_WAIT_TIME);
    fixture->args.cparam2 = 10;
    finish(fixture, 0);
    packet(fixture, 0, 32, 1, 2, 2);
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    teardown(fixture);
}

static void test_yield_and_overlap(void)
{
    ReorderFixture *fixture = setup();
    packet(fixture, 0, 0, 64, 2, 2);
    assert(aggregate(&fixture->args, fixture->reorder) == FDM_KV_AGGREGATE_PROGRESS);
    fixture->buffer->head_states[0].readers = 1;
    unchanged_call(fixture, FDM_KV_AGGREGATE_BUSY);
    fixture->buffer->head_states[0].readers = 0;
    assert(fdm_kv_slot_pause_unordered(fixture->buffer, 0));
    packet(fixture, 1, 40, 8, 1, 1);
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    assert(fdm_kv_slot_pause_unordered(fixture->buffer, 1));
    /* 被拒绝的包未触碰任何暂存页；只在测试中丢弃其 input。 */
    fixture->buffer->slots[1].state = FDM_KV_SLOT_EMPTY;
    packet(fixture, 1, 96, 16, 2, 2);
    finish(fixture, 1);
    assert(fdm_kv_slot_begin_unordered(fixture->buffer, 0));
    finish(fixture, 0);
    assert(fixture->buffer->head_states[0].accepted == 64);
    check_data(fixture, 0, 64);
    check_data(fixture, 96, 16);
    teardown(fixture);
}

static void test_reverse_pages(void)
{
    ReorderFixture *fixture = setup();
    for (uint32_t group = 32; group > 0; group--) {
        packet(fixture, 0, (group - 1) * 16, 16, 2, 2);
        finish(fixture, 0);
        writeback_ready(fixture);
        assert(fixture->buffer->head_states[0].accepted == (group == 1 ? 512 : 0));
    }
    check_data(fixture, 0, 512);
    assert(!fixture->buffer->stats.staged_pages);
    assert(fixture->buffer->stats.append_commands == 32);
    assert(fixture->buffer->stats.appended_head_tokens == 2048);
    teardown(fixture);
}

static void test_control_validation(void)
{
    ReorderFixture *fixture = setup();
    packet(fixture, 0, 0, 1, 2, 2);
    fixture->reorder->token_bitmap++;
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    fixture->reorder->token_bitmap--;
    fixture->reorder->version++;
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    fixture->reorder->version--;
    FDMKV_InitParams_t params = fixture->params;
    params.meta_bytes = (uintptr_t)fixture->reorder - (uintptr_t)params.meta_addr;
    FDMKV_Buffer_t *result = (void *)1;
    FDMKV_Reorder *control = (void *)1;
    params.reorder = &control;
    assert(!fdm_kv_buffer_init(&params, &result));
    assert(result == (void *)1 && control == (void *)1);
    finish(fixture, 0);
    teardown(fixture);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    aggregate = (ReorderFunction)dlsym(library, "fdm_kv_aggregate_reorder_v1");
    assert(aggregate);
    test_holes_and_writeback();
    test_preflight();
    test_yield_and_overlap();
    test_reverse_pages();
    test_control_validation();
    dlclose(library);
    puts("PASS: reorder aggregation, whole-packet hole reservation, token bitmap and simulated writeback");
    return 0;
}

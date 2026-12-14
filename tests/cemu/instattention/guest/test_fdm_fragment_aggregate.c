#include "qemu/osdep.h"
#include "hw/femu/fdm_kv_buffer.h"
#include "hw/femu/fdm_kv_receive.h"
#include "tests/cemu/kernel/cemu_def.h"
#include "tests/cemu/kernel/fdm_kv_channel.h"
#include <dlfcn.h>
#undef assert
#include <assert.h>

typedef long long (*FragmentAggregate)(struct cemu_args *, FDMKV_FragmentProgress *);
static FragmentAggregate aggregate;

typedef struct Fixture {
    FDMKV_InitParams_t params;
    FDMKV_Buffer_t *buffer;
    FDMKV_FragmentProgress *progress;
    void *addresses[2];
    long long lengths[2];
    struct cemu_args args;
    uint8_t *nand, *written;
} Fixture;

static Fixture *setup_batches(uint32_t element_bytes, uint32_t max_tokens, uint32_t window, uint32_t batches)
{
    Fixture *fixture = g_new0(Fixture, 1);
    fixture->params = (FDMKV_InitParams_t) {
        .identity = {.namespace_id = 1, .session_id = 17, .generation = 29},
        .geometry = {.batches = batches, .layers = 2, .heads = 2, .head_dim = 128,
            .max_tokens = max_tokens, .channels_per_page = 8, .element_bytes = element_bytes, .page_bytes = 4096},
        .meta_addr = g_malloc0(512 * 1024), .meta_bytes = 512 * 1024,
        .data_addr = g_malloc0(16 * 1024 * 1024), .data_bytes = 16 * 1024 * 1024,
        .input_bytes = 1024 * 1024, .input_slots = 2,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
        .fragment_window_tokens = window, .fragment_progress = &fixture->progress,
    };
    assert(fdm_kv_buffer_init(&fixture->params, &fixture->buffer));
    fixture->addresses[0] = fixture->params.meta_addr;
    fixture->addresses[1] = fixture->params.data_addr;
    fixture->lengths[0] = fixture->params.meta_bytes;
    fixture->lengths[1] = fixture->params.data_bytes;
    fixture->args = (struct cemu_args) {.numr = 2, .mr_addr = fixture->addresses,
        .mr_len = fixture->lengths, .cparam1 = CEMU_FDM_KV_AGGREGATE_COMMAND, .cparam2 = 10};
    fixture->nand = g_malloc0(fixture->buffer->layout.total_pages * 4096);
    fixture->written = g_malloc0(fixture->buffer->layout.total_pages);
    return fixture;
}

static Fixture *setup_window(uint32_t element_bytes, uint32_t max_tokens, uint32_t window)
{
    return setup_batches(element_bytes, max_tokens, window, 2);
}

static Fixture *setup(uint32_t element_bytes)
{
    return setup_window(element_bytes, 531, 512);
}

static void teardown(Fixture *fixture)
{
    g_free(fixture->nand);
    g_free(fixture->written);
    g_free(fixture->params.meta_addr);
    g_free(fixture->params.data_addr);
    g_free(fixture);
}

static uint32_t value(uint32_t batch, uint32_t head, uint32_t token, uint32_t channel, bool values)
{
    return 1 + batch * 10000 + head * 2000 + token * 7 + channel + values * 30000;
}

static uint32_t packet_rows(Fixture *fixture, uint32_t first, uint32_t tokens,
                            uint64_t offset, uint64_t length, const uint32_t (*rows)[2])
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    uint32_t batches = buffer->layout.geometry.batches;
    FDMKV_Fragment fragment = {
        .session_id = 17, .generation = 29,
        .payload_bytes = 2ULL * batches * 2 * tokens * buffer->row_bytes,
        .payload_offset = offset, .payload_length = length,
        .token_first = rows ? rows[0][1] : first, .batch = rows ? rows[0][0] : 0,
        .head_count = 2, .token_count = tokens, .batch_count = batches, .decode_rows = (const uint8_t *)rows,
        .head_dim = 128, .element_bytes = buffer->layout.geometry.element_bytes,
    };
    uint8_t header[512];
    uint32_t bytes, slot;
    uint8_t *destination;
    assert(fdm_kv_fragment_encode(&fragment, header, sizeof(header), &bytes));
    assert(fdm_kv_fragment_acquire(buffer, bytes, &slot, &destination) == FDM_KV_RECEIVE_ACCEPTED);
    memcpy(destination, header, sizeof(header));
    memset(destination + 512, 0, bytes - 512);
    uint32_t element_bytes = fragment.element_bytes;
    for (uint64_t position = 0; position < length; position += element_bytes) {
        uint64_t logical = offset + position;
        bool values = logical >= fragment.payload_bytes / 2;
        logical %= fragment.payload_bytes / 2;
        uint32_t channel = logical / element_bytes % 128;
        uint64_t vector = logical / buffer->row_bytes;
        uint32_t token = first + vector % tokens;
        uint32_t head = vector / tokens % 2;
        uint32_t batch = vector / tokens / 2;
        if (rows) {
            token = rows[batch][1];
            batch = rows[batch][0];
        }
        uint32_t expected = value(batch, head, token, channel, values);
        memcpy(destination + 512 + position, &expected, element_bytes);
    }
    FDMKV_Fragment decoded;
    assert(fdm_kv_fragment_record(buffer, slot, bytes, 10, &decoded) == FDM_KV_RECEIVE_READY);
    assert(fdm_kv_slot_publish(buffer, slot, 10));
    assert(fdm_kv_slot_begin_unordered(buffer, slot));
    return slot;
}

static uint32_t packet(Fixture *fixture, uint32_t first, uint32_t tokens,
                       uint64_t offset, uint64_t length)
{
    return packet_rows(fixture, first, tokens, offset, length, NULL);
}

static void finish(Fixture *fixture, uint32_t slot)
{
    long long status = aggregate(&fixture->args, fixture->progress);
    if (status != FDM_KV_AGGREGATE_OK) {
        fprintf(stderr, "fragment aggregate status=%lld consumed=%" PRIu64 " free=%u\n",
                status, fixture->progress->consumed_bytes[slot], fixture->buffer->free_pages);
    }
    assert(status == FDM_KV_AGGREGATE_OK);
    assert(!fixture->progress->consumed_bytes[slot]);
    assert(fdm_kv_fragment_release(fixture->buffer, slot));
}

static void send_kind(Fixture *fixture, uint32_t first, uint32_t count, bool values)
{
    uint64_t length = 4ULL * count * fixture->buffer->row_bytes;
    finish(fixture, packet(fixture, first, count, values ? length : 0, length));
}

static uint32_t hash_slot(FDMKV_Buffer_t *buffer, uint64_t key)
{
    uint64_t hash = key * UINT64_C(0x9e3779b97f4a7c15);
    return (hash ^ (hash >> 32)) & (buffer->hash_size - 1);
}

static void writeback_until(Fixture *fixture, uint64_t stop_key)
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    for (uint32_t domain = 0; domain < buffer->domains; domain++) {
        FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
        while (block->first) {
            uint32_t index = block->first;
            FDMKV_StagedPage_t *page = &buffer->staged[index];
            if (page->key == stop_key) {
                break;
            }
            assert(page->ready && !fixture->written[page->key]);
            memcpy(fixture->nand + page->key * 4096, fdm_kv_page_data(buffer, index), 4096);
            fixture->written[page->key] = 1;
            block->first = page->next;
            if (!--block->count) {
                block->last = 0;
            }
            fdm_kv_cache_written_page(buffer, fixture->progress, index);
        }
    }
}

static void writeback_ready(Fixture *fixture)
{
    writeback_until(fixture, UINT64_MAX);
}

static void check_data(Fixture *fixture, uint32_t first, uint32_t count)
{
    FDMKV_Buffer_t *buffer = fixture->buffer;
    const FDMKV_Layout_t *layout = &buffer->layout;
    uint32_t element_bytes = layout->geometry.element_bytes;
    for (uint32_t batch = 0; batch < layout->geometry.batches; batch++) {
        for (uint32_t head = 0; head < 2; head++) {
            for (uint32_t kind = 0; kind < 3; kind++) {
                for (uint32_t token = first; token < first + count; token++) {
                    for (uint32_t channel = 0; channel < 128; channel++) {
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
                            ((channel % 8) * capacity + token % capacity) * element_bytes :
                            (token % capacity) * buffer->row_bytes + channel * element_bytes;
                        uint32_t index = buffer->page_hash[hash_slot(buffer, key)];
                        while (index && buffer->staged[index].key != key) {
                            index = buffer->staged[index].hash_next;
                        }
                        const uint8_t *data = index ? fdm_kv_page_data(buffer, index) :
                                                      fixture->nand + key * 4096;
                        assert(index || fixture->written[key]);
                        uint32_t actual = 0;
                        memcpy(&actual, data + offset, element_bytes);
                        assert(actual == value(batch, head, token, channel, kind == FDM_KV_TOKEN_V));
                    }
                }
            }
        }
    }
}

static void unchanged_call(Fixture *fixture, long long expected)
{
    void *meta = g_memdup2(fixture->params.meta_addr, fixture->params.meta_bytes);
    void *data = g_memdup2(fixture->params.data_addr, fixture->params.data_bytes);
    assert(aggregate(&fixture->args, fixture->progress) == expected);
    assert(!memcmp(meta, fixture->params.meta_addr, fixture->params.meta_bytes));
    assert(!memcmp(data, fixture->params.data_addr, fixture->params.data_bytes));
    g_free(meta);
    g_free(data);
}

static void test_separate_and_holes(uint32_t element_bytes)
{
    Fixture *fixture = setup(element_bytes);
    assert(fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    send_kind(fixture, 32, 32, true);
    assert(!fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    assert(!fixture->buffer->head_states[0].accepted);
    assert(fdm_kv_fragment_done(fixture->progress->value_bitmap, fixture->progress->bitmap_stride, 0, 32));
    assert(!fdm_kv_fragment_done(fixture->progress->key_bitmap, fixture->progress->bitmap_stride, 0, 32));
    assert(!fixture->buffer->stats.appended_head_tokens);
    send_kind(fixture, 32, 32, false);
    assert(!fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    assert(!fixture->buffer->head_states[0].accepted);
    check_data(fixture, 32, 32);
    writeback_ready(fixture);
    send_kind(fixture, 0, 32, true);
    writeback_ready(fixture);
    send_kind(fixture, 0, 32, false);
    for (uint32_t stream = 0; stream < fixture->buffer->layout.head_count; stream++) {
        bool active = stream % 4 < 2;
        assert(fixture->buffer->head_states[stream].accepted == (active ? 64 : 0));
        assert(fixture->buffer->head_states[stream].committed[FDM_KV_TOKEN_V] == (active ? 64 : 0));
        assert(!fixture->buffer->head_states[stream].committed[FDM_KV_CHANNEL_K]);
    }
    assert(fixture->buffer->stats.appended_head_tokens == 256);
    assert(fixture->buffer->stats.append_commands == 4);
    check_data(fixture, 0, 64);
    assert(fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    uint32_t slot = packet(fixture, 32, 32, 0, 4ULL * 32 * fixture->buffer->row_bytes);
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    assert(!fixture->progress->consumed_bytes[slot]);
    assert(!fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    teardown(fixture);
}

static void test_partial_channel_writeback(void)
{
    Fixture *fixture = setup(2);
    const FDMKV_Layout_t *layout = &fixture->buffer->layout;
    uint32_t capacity = layout->channel_group_tokens;
    uint32_t token_pages = (layout->geometry.max_tokens + layout->token_group_tokens - 1) /
                           layout->token_group_tokens;
    uint64_t last_stripe = token_pages + layout->channel_group_pages - 1;
    FDMKV_HeadState_t *state = &fixture->buffer->head_states[0];
    send_kind(fixture, 0, capacity, false);
    send_kind(fixture, 0, capacity - 1, true);
    writeback_until(fixture, last_stripe);
    for (uint64_t key = token_pages; key < last_stripe; key++) {
        assert(fixture->written[key]);
    }
    assert(!fixture->written[last_stripe]);
    send_kind(fixture, capacity - 1, 1, true);
    assert(state->accepted == capacity);
    assert(state->committed[FDM_KV_CHANNEL_K] == 0);
    assert(state->committed[FDM_KV_TOKEN_K] == capacity);
    assert(state->committed[FDM_KV_TOKEN_V] == capacity - layout->token_group_tokens);
    writeback_ready(fixture);
    send_kind(fixture, capacity, 1, false);
    send_kind(fixture, capacity, 1, true);
    assert(state->accepted == capacity + 1);
    assert(state->committed[FDM_KV_CHANNEL_K] == capacity);
    assert(state->committed[FDM_KV_TOKEN_V] == capacity);
    check_data(fixture, 0, capacity + 1);
    assert(fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    teardown(fixture);
}

static void test_fragment_boundaries(uint32_t element_bytes)
{
    Fixture *fixture = setup(element_bytes);
    uint64_t row = fixture->buffer->row_bytes;
    uint64_t half = 4ULL * 65 * row;
    /* 跨 K/V、batch/head 和 token 段，未遇背压时每条命令一次消费。 */
    finish(fixture, packet(fixture, 0, 65, half - row, 2 * row));
    finish(fixture, packet(fixture, 0, 65, 0, half - row));
    finish(fixture, packet(fixture, 0, 65, half + row, half - row));
    assert(fixture->buffer->head_states[0].accepted == 65);
    assert(fixture->buffer->head_states[5].accepted == 65);
    assert(fixture->buffer->stats.appended_head_tokens == 260);
    check_data(fixture, 0, 65);
    assert(fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    writeback_ready(fixture);
    check_data(fixture, 0, 65);
    teardown(fixture);
}

static void test_backpressure(void)
{
    Fixture *fixture = setup(2);
    uint32_t slot = packet(fixture, 0, 16, 0, 4ULL * 16 * fixture->buffer->row_bytes);
    fixture->args.cparam2 = 9;
    unchanged_call(fixture, FDM_KV_AGGREGATE_WAIT_TIME);
    fixture->args.cparam2 = 10;
    fixture->progress->window_tokens = 8;
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    fixture->progress->window_tokens = 512;
    fixture->buffer->head_states[0].readers = 1;
    unchanged_call(fixture, FDM_KV_AGGREGATE_BUSY);
    fixture->buffer->head_states[0].readers = 0;
    uint32_t free_pages = fixture->buffer->free_pages;
    fixture->buffer->free_pages = 0;
    unchanged_call(fixture, FDM_KV_AGGREGATE_NO_SPACE);
    fixture->buffer->free_pages = free_pages;
    fixture->buffer->head_states[1].readers = 1;
    assert(aggregate(&fixture->args, fixture->progress) == FDM_KV_AGGREGATE_PROGRESS);
    uint64_t consumed = fixture->progress->consumed_bytes[slot];
    assert(consumed == 16ULL * fixture->buffer->row_bytes);
    assert(fdm_kv_slot_pause_unordered(fixture->buffer, slot));
    assert(fdm_kv_slot_begin_unordered(fixture->buffer, slot));
    unchanged_call(fixture, FDM_KV_AGGREGATE_BUSY);
    assert(fixture->progress->consumed_bytes[slot] == consumed);
    fixture->buffer->head_states[1].readers = 0;
    finish(fixture, slot);
    assert(!fixture->buffer->head_states[0].accepted);
    slot = packet(fixture, 0, 16, 0, 4ULL * 16 * fixture->buffer->row_bytes);
    unchanged_call(fixture, FDM_KV_AGGREGATE_INVALID);
    assert(fixture->progress->consumed_bytes[slot] == 0);
    teardown(fixture);
}

static void test_clean_reuse(void)
{
    Fixture *fixture = setup_window(2, 2048, 64);
    FDMKV_Buffer_t *buffer = fixture->buffer;
    assert(buffer->pool_pages < buffer->layout.total_pages);
    uint32_t first_index = 0;
    uint64_t first_key = 0;
    for (uint32_t first = 0; first < 1024; first += 32) {
        send_kind(fixture, first, 32, false);
        send_kind(fixture, first, 32, true);
        writeback_ready(fixture);
        if (!first) {
            first_index = fixture->progress->clean_first;
            assert(first_index && buffer->free_pages);
            first_key = buffer->staged[first_index].key;
        }
        if (buffer->free_pages) {
            assert(buffer->staged[first_index].key == first_key);
            assert(buffer->staged[first_index].ready == FDM_KV_PAGE_CLEAN);
        }
    }
    assert(!buffer->free_pages && buffer->staged[first_index].key != first_key);
    for (uint32_t index = buffer->page_hash[hash_slot(buffer, first_key)]; index;
         index = buffer->staged[index].hash_next) {
        assert(buffer->staged[index].key != first_key);
    }
    assert(fixture->written[first_key]);
    assert(fdm_kv_fragment_drain_valid(buffer, fixture->progress));
    check_data(fixture, 0, 1024);
    teardown(fixture);
}

static void test_progress_initialization(void)
{
    Fixture *fixture = setup(2);
    void *snapshot = g_memdup2(fixture->params.meta_addr, fixture->params.meta_bytes);
    for (uint32_t invalid = 0; invalid < 4; invalid++) {
        FDMKV_InitParams_t params = fixture->params;
        switch (invalid) {
        case 0: params.input_slots = 0; break;
        case 1: params.fragment_window_tokens = params.geometry.max_tokens + 1; break;
        case 2: params.fragment_progress = NULL; break;
        case 3: params.meta_bytes = 512; break;
        }
        FDMKV_Buffer_t *result = NULL;
        assert(!fdm_kv_buffer_init(&params, &result));
        assert(!result);
        assert(!memcmp(snapshot, fixture->params.meta_addr, fixture->params.meta_bytes));
    }
    assert(fixture->progress->bitmap_stride == 67);
    assert(fixture->progress->key_bitmap != fixture->progress->value_bitmap);
    assert(fdm_kv_fragment_drain_valid(fixture->buffer, fixture->progress));
    g_free(snapshot);
    teardown(fixture);
}

static void check_lock_transition(void *opaque, bool acquire)
{
    bool *held = opaque;
    assert(*held != acquire);
    *held = acquire;
}

static void test_deferred_reuse(void *library, uint32_t element_bytes)
{
    FDMKV_DeferredFragment submit = dlsym(library, "fdm_kv_aggregate_deferred_v1");
    FDMKV_TransposePage transpose = dlsym(library, "fdm_kv_transpose_page_v1");
    Fixture *fixture = setup_window(element_bytes, 2048, 64);
    FDMKV_Buffer_t *buffer = fixture->buffer;
    FDMKV_FragmentProgress *progress = fixture->progress;
    FDMKV_ChannelQueue queue = {0};
    uint32_t *indices = g_new(uint32_t, buffer->layout.channel_group_pages);
    bool held = true;
    assert(submit && transpose);
    for (uint32_t first = 0; first < 1024; first += 32) {
        uint64_t length = 4ULL * 32 * buffer->row_bytes;
        /* 先 V 后 K；模拟 writer 在转置之前就把所有满 token 页写回。 */
        for (uint32_t half = 0; half < 2; half++) {
            uint32_t slot = packet(fixture, first, 32, half ? 0 : length, length);
            assert(submit(&fixture->args, progress, &queue) == FDM_KV_AGGREGATE_OK);
            assert(fdm_kv_fragment_release(buffer, slot));
        }
        writeback_ready(fixture);
        assert(buffer->head_states[0].accepted == first + 32 && queue.first);
        uint32_t clean_before = progress->clean_count, processed = 0;
        for (uint32_t clean = progress->clean_first; clean; clean = buffer->staged[clean].next) {
            assert(!buffer->staged[clean].coordinate.transpose_link);
        }
        while (queue.first) {
            assert(buffer->staged[queue.first].ready == FDM_KV_PAGE_CLEAN);
            assert(transpose(buffer, progress, &queue, indices, check_lock_transition, &held));
            assert(held);
            processed++;
        }
        assert(processed == 4 * 32 / buffer->layout.token_group_tokens);
        assert(!queue.last && progress->clean_count == clean_before + processed);
        writeback_ready(fixture);
    }
    assert(!buffer->free_pages && fdm_kv_fragment_drain_valid(buffer, progress));
    check_data(fixture, 0, 1024);
    g_free(indices);
    teardown(fixture);
}

static void test_decode_midrow_retry(void *library)
{
    Fixture *fixture = setup(2);
    FDMKV_Buffer_t *buffer = fixture->buffer;
    FDMKV_DeferredFragment submit = dlsym(library, "fdm_kv_aggregate_deferred_v1");
    FDMKV_ChannelQueue queue = {0};
    const uint32_t rows[][2] = {{1, 0}, {0, 0}};
    uint64_t plane_bytes = 4 * buffer->row_bytes;
    uint32_t slot = packet_rows(fixture, 0, 1, 0, plane_bytes, rows);
    assert(submit && submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_OK);
    assert(fdm_kv_fragment_release(buffer, slot));
    slot = packet_rows(fixture, 0, 1, plane_bytes, plane_bytes, rows);
    buffer->head_states[5].readers = 1;
    assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_PROGRESS);
    assert(buffer->head_states[4].accepted == 1 && buffer->stats.appended_head_tokens == 1);
    assert(fixture->progress->consumed_bytes[slot] == buffer->row_bytes);
    assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_BUSY);
    assert(fixture->progress->consumed_bytes[slot] == buffer->row_bytes);
    buffer->head_states[5].readers = 0;
    assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_OK);
    assert(buffer->stats.appended_head_tokens == 4 && buffer->stats.append_commands == 2);
    assert(fdm_kv_fragment_release(buffer, slot));
    uint32_t rest = buffer->layout.token_group_tokens - 1;
    slot = packet(fixture, 1, rest, 0, 8ULL * rest * buffer->row_bytes);
    assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_OK);
    assert(fdm_kv_fragment_release(buffer, slot));
    FDMKV_TransposePage transpose = dlsym(library, "fdm_kv_transpose_page_v1");
    uint32_t indices[16];
    bool held = true;
    assert(transpose && queue.first);
    while (queue.first) {
        assert(transpose(buffer, fixture->progress, &queue, indices, check_lock_transition, &held));
    }
    check_data(fixture, 0, rest + 1);
    assert(fdm_kv_fragment_drain_valid(buffer, fixture->progress));
    teardown(fixture);
}

static FDMKV_ServiceResult check_copy_round(void *library)
{
    Fixture *fixture = setup_batches(4, 64, 64, 5);
    FDMKV_Buffer_t *buffer = fixture->buffer;
    FDMKV_DeferredFragment submit = dlsym(library, "fdm_kv_aggregate_deferred_v1");
    FDMKV_TransposePage transpose = dlsym(library, "fdm_kv_transpose_page_v1");
    FDMKV_ChannelQueue queue = {0};
    assert(submit && transpose);
    for (uint32_t token = 0; token < 32; token++) {
        uint32_t rows[][2] = {{1, token ^ 1}, {3, token}, {4, token}, {2, token}, {0, token}};
        /* 奇数步跨 K/V 边界切片，后半片先到；行顺序和 token 坐标也不相同。 */
        for (unsigned part = 0; part < 1 + (token % 2); part++) {
            uint32_t start = token % 2 && !part ? 3 : 0;
            uint32_t count = token % 2 ? (part ? 3 : 17) : 20;
            uint32_t slot = packet_rows(fixture, 0, 1, start * buffer->row_bytes,
                                        count * buffer->row_bytes, rows);
            if (!part && token == 0) {
                uint32_t first_stream = rows[0][0] * buffer->layout.geometry.layers * buffer->layout.geometry.heads;
                buffer->head_states[first_stream].readers++;
                assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_BUSY);
                assert(!buffer->stats.appended_head_tokens && !queue.first);
                buffer->head_states[first_stream].readers--;
            }
            assert(submit(&fixture->args, fixture->progress, &queue) == FDM_KV_AGGREGATE_OK);
            assert(fdm_kv_fragment_release(buffer, slot));
        }
        for (unsigned row = 0; row < G_N_ELEMENTS(rows); row++) {
            uint64_t expected = rows[row][0] == 1 && !(token % 2) ? token : token + 1;
            uint32_t stream = rows[row][0] * buffer->layout.geometry.layers * buffer->layout.geometry.heads;
            for (unsigned head = 0; head < buffer->layout.geometry.heads; head++) {
                assert(buffer->head_states[stream + head].accepted == expected);
            }
        }
    }
    uint32_t indices[16];
    bool held = true;
    while (queue.first) {
        assert(transpose(buffer, fixture->progress, &queue, indices, check_lock_transition, &held));
    }
    assert(buffer->stats.appended_head_tokens == 320);
    assert(fdm_kv_fragment_drain_valid(buffer, fixture->progress));
    check_data(fixture, 0, 32);
    teardown(fixture);
    return FDM_KV_SERVICE_STOP;
}

static void unexpected_relax(void *opaque, FDMKV_ServiceResult result)
{
    (void)opaque;
    (void)result;
    abort();
}

int main(int argc, char **argv)
{
    assert(argc == 2 || argc == 3);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
    }
    assert(library);
    if (argc == 3) {
        FDMKV_ServiceFunction service = dlsym(library, "fdm_kv_aggregate_service_v3");
        FDMKV_ServiceRuntime runtime = {.version = CEMU_FDM_KV_SERVICE_VERSION, .bytes = sizeof(runtime),
            .opaque = library, .poll = check_copy_round, .relax = unexpected_relax};
        assert(service && service(&runtime) == 0);
        dlclose(library);
        return 0;
    }
    aggregate = (FragmentAggregate)dlsym(library, "fdm_kv_aggregate_fragment_v1");
    assert(aggregate);
    test_separate_and_holes(2);
    test_partial_channel_writeback();
    test_decode_midrow_retry(library);
    Fixture *mapped = setup(2);
    for (uint32_t step = 0; step < 2; step++) {
        uint32_t rows[][2] = {{1, step}, {0, 1 - step}};
        uint32_t half = 4 * mapped->buffer->row_bytes;
        finish(mapped, packet_rows(mapped, 0, 1, half, half, rows));
        finish(mapped, packet_rows(mapped, 0, 1, 0, half, rows));
    }
    check_data(mapped, 0, 2);
    assert(mapped->buffer->stats.appended_head_tokens == 8);
    teardown(mapped);
    test_separate_and_holes(4);
    test_fragment_boundaries(2);
    test_fragment_boundaries(4);
    test_backpressure();
    test_clean_reuse();
    test_progress_initialization();
    test_deferred_reuse(library, 2);
    test_deferred_reuse(library, 4);
    dlclose(library);
    puts("PASS: fragment receive -> incremental aggregate -> K/V readiness, holes, simulated writeback and reuse");
    return 0;
}

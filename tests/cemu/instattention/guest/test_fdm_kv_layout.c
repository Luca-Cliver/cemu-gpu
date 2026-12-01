#include "qemu/osdep.h"
#include "qemu/bswap.h"
#include "hw/femu/fdm_kv_layout.h"
#include "hw/femu/fdm_kv_buffer.h"
#include "hw/femu/fdm_kv_receive.h"
#include "hw/femu/fdm_kv_aggregate.h"
#include "tests/cemu/kernel/cemu_def.h"
#undef assert
#include <assert.h>
#include <dlfcn.h>
#include <sys/mman.h>

static void check_async_opt_capacity(uint64_t max_tokens, uint64_t input_bytes,
                                     uint64_t expected_pages)
{
    uint64_t extra_input = (input_bytes + 4095) / 4096 * 4096;
    uint64_t data_bytes = 12ULL * 1024 * 1024 * 1024 + extra_input;
    uint64_t meta_bytes = 256ULL * 1024 * 1024;
    uint8_t *data = mmap(NULL, data_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *meta = mmap(NULL, meta_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(data != MAP_FAILED && meta != MAP_FAILED);
    FDMKV_DataSegment_t segments[4] = {0};
    FDMKV_FragmentProgress *progress = NULL;
    FDMKV_Buffer_t *buffer = NULL;
    FDMKV_InitParams_t params = {
        .identity = { .namespace_id = 1, .session_id = 1, .generation = 1 },
        .geometry = { .batches = 8, .layers = 40, .heads = 40, .head_dim = 128,
            .max_tokens = max_tokens, .channels_per_page = 8, .element_bytes = 2, .page_bytes = 4096 },
        .meta_addr = meta, .meta_bytes = meta_bytes,
        .data_addr = data, .data_bytes = UINT64_C(4294901760),
        .data_segments = segments, .input_bytes = input_bytes, .input_slots = 2,
        .nand_channels = 8, .block_pages = 256, .batch_pages = 256,
        .fragment_window_tokens = max_tokens, .fragment_progress = &progress,
    };
    for (unsigned scenario = 0; scenario < 3; scenario++) {
        uint64_t capacity = scenario ? data_bytes : 8ULL * 1024 * 1024 * 1024 + extra_input;
        uint64_t offset = 0;
        params.segment_count = 0;
        while (offset < capacity) {
            uint64_t bytes = MIN(capacity - offset, UINT64_C(4294901760));
            segments[params.segment_count++] = (FDMKV_DataSegment_t){
                .address = data + offset, .bytes = bytes,
            };
            offset += bytes;
        }
        params.meta_bytes = scenario == 1 ? 128ULL * 1024 * 1024 : meta_bytes;
        assert(fdm_kv_buffer_init(&params, &buffer) == (scenario == 2));
    }
    assert(buffer->pool_pages == expected_pages);
    assert(progress && progress->window_tokens == max_tokens);
    assert(munmap(data, data_bytes) == 0);
    assert(munmap(meta, meta_bytes) == 0);
}

static void test_async_opt_capacity(void)
{
    check_async_opt_capacity(1040, 1310720, 2688000);
    check_async_opt_capacity(1041, 1310720, 2713600);
    puts("PASS: async OPT B8 FlexGen and vLLM require enlarged staging and metadata budgets");
}

static FDMKV_Geometry_t opt_geometry(void)
{
    return (FDMKV_Geometry_t) {
        .batches = 4, .layers = 40, .heads = 40, .head_dim = 128,
        .max_tokens = 1024, .channels_per_page = 8,
        .element_bytes = 2, .page_bytes = 4096,
    };
}

static void test_layout(void)
{
    FDMKV_Geometry_t geometry = opt_geometry();
    FDMKV_Layout_t layout;

    for (uint32_t channels = 2; channels <= 8; channels *= 2) {
        geometry.channels_per_page = channels;
        assert(fdm_kv_layout_init(&layout, &geometry));
        assert(layout.geometry.channels_per_page == channels);
        assert(layout.token_group_tokens == 16);
        assert(layout.channel_group_tokens == 2048 / channels);
        assert(layout.channel_group_pages == 128 / channels);
        assert(layout.head_count == 6400);
        assert(layout.pages_per_head == 192);
        assert(layout.total_pages == UINT64_C(1228800));
        assert(layout.reserved == 0);
    }

    geometry.channels_per_page = 8;
    geometry.element_bytes = 4;
    assert(fdm_kv_layout_init(&layout, &geometry));
    assert(layout.token_group_tokens == 8);
    assert(layout.channel_group_tokens == 128);
    assert(layout.channel_group_pages == 16);
    assert(layout.pages_per_head == 384);
    assert(layout.total_pages == UINT64_C(2457600));

    geometry.element_bytes = 2;
    geometry.page_bytes = 8192;
    assert(fdm_kv_layout_init(&layout, &geometry));
    assert(layout.token_group_tokens == 32);
    assert(layout.channel_group_tokens == 512);
    assert(layout.pages_per_head == 96);
}

static void test_partial_groups(void)
{
    const struct {
        uint64_t tokens;
        uint64_t pages;
    } cases[] = {
        {1, 18}, {15, 18}, {16, 18}, {17, 20},
        {255, 48}, {256, 48}, {257, 66}, {1040, 210},
    };
    FDMKV_Geometry_t geometry = opt_geometry();
    FDMKV_Layout_t layout;

    geometry.batches = geometry.layers = geometry.heads = 1;
    for (size_t index = 0; index < G_N_ELEMENTS(cases); ++index) {
        geometry.max_tokens = cases[index].tokens;
        assert(fdm_kv_layout_init(&layout, &geometry));
        assert(layout.head_count == 1);
        assert(layout.pages_per_head == cases[index].pages);
        assert(layout.total_pages == cases[index].pages);
    }
}

static void test_invalid_layout(void)
{
    FDMKV_Geometry_t geometry = opt_geometry();
    FDMKV_Layout_t layout, saved;

    assert(fdm_kv_layout_init(&layout, &geometry));
    saved = layout;
    assert(!fdm_kv_layout_init(NULL, &geometry));
    assert(!fdm_kv_layout_init(&layout, NULL));
    assert(memcmp(&layout, &saved, sizeof(layout)) == 0);

    for (unsigned int choice = 0; choice < 17; ++choice) {
        geometry = opt_geometry();
        switch (choice) {
        case 0: geometry.batches = 0; break;
        case 1: geometry.layers = 0; break;
        case 2: geometry.heads = 0; break;
        case 3: geometry.head_dim = 0; break;
        case 4: geometry.max_tokens = 0; break;
        case 5: geometry.channels_per_page = 0; break;
        case 6: geometry.head_dim = 127; break;
        case 7: geometry.element_bytes = 8; break;
        case 8: geometry.page_bytes = 256; break;
        case 9: geometry.page_bytes = 4095; break;
        case 10: geometry.head_dim = 4096; break;
        case 11: geometry.reserved = 1; break;
        case 12: geometry.reserved = UINT32_MAX; break;
        case 13:
            geometry.batches = geometry.layers = geometry.heads = UINT32_MAX;
            break;
        case 14: geometry.max_tokens = UINT64_MAX; break;
        case 15: geometry.page_bytes = 131072; break;
        case 16:
            geometry.batches = geometry.layers = geometry.heads = 1;
            geometry.max_tokens = UINT64_C(1) << 55;
            break;
        }
        assert(!fdm_kv_layout_init(&layout, &geometry));
        assert(memcmp(&layout, &saved, sizeof(layout)) == 0);
    }
}

static void assert_bytes(const void *address, size_t bytes, uint8_t expected)
{
    const uint8_t *data = address;

    for (size_t index = 0; index < bytes; index++) {
        assert(data[index] == expected);
    }
}

static FDMKV_InitParams_t buffer_params(void *meta, void *data)
{
    return (FDMKV_InitParams_t) {
        .identity = { .namespace_id = 1, .session_id = 1, .generation = 1 },
        .geometry = {
            .batches = 2, .layers = 2, .heads = 2, .head_dim = 128,
            .max_tokens = 531, .channels_per_page = 8,
            .element_bytes = 2, .page_bytes = 4096,
        },
        .meta_addr = meta, .meta_bytes = 128 * 1024,
        .data_addr = data, .data_bytes = 4 * 1024 * 1024,
        .input_bytes = 64 * 1024 + 512,
        .nand_channels = 2, .block_pages = 4, .batch_pages = 4,
    };
}

static size_t check_buffer(const FDMKV_InitParams_t *params,
                          const FDMKV_Buffer_t *buffer)
{
    const FDMKV_ReceiveState_t *receive = buffer->receive;
    const struct {
        const void *address;
        uint64_t bytes;
    } regions[] = {
        { buffer, sizeof(*buffer) },
        { receive, sizeof(*receive) },
        { buffer->head_states, buffer->layout.head_count * sizeof(*buffer->head_states) },
        { buffer->staged, (buffer->pool_pages + 1ULL) * sizeof(*buffer->staged) },
        { buffer->blocks, buffer->domains * sizeof(*buffer->blocks) },
        { buffer->page_hash, buffer->hash_size * sizeof(*buffer->page_hash) },
        { buffer->writebacks, (buffer->writeback_capacity + 1ULL) * sizeof(*buffer->writebacks) },
        { buffer->segments, buffer->segment_count * sizeof(*buffer->segments) },
    };
    uintptr_t meta_start = (uintptr_t)params->meta_addr;
    uint64_t used = 0;

    for (size_t index = 0; index < G_N_ELEMENTS(regions); index++) {
        uintptr_t address = (uintptr_t)regions[index].address;
        assert(address % 8 == 0 && address >= meta_start);
        uint64_t offset = address - meta_start;
        assert(offset >= used && offset <= params->meta_bytes);
        assert(regions[index].bytes <= params->meta_bytes - offset);
        used = offset + regions[index].bytes;
    }

    assert(buffer == params->meta_addr);
    assert(buffer->version == CEMU_FDM_KV_BUFFER_VERSION);
    assert(buffer->header_bytes == sizeof(*buffer));
    assert(memcmp(&buffer->identity, &params->identity, sizeof(buffer->identity)) == 0);
    assert(buffer->meta_bytes == params->meta_bytes && buffer->data_bytes == params->data_bytes);
    assert(buffer->row_bytes == params->geometry.head_dim * params->geometry.element_bytes);
    assert(buffer->append_max_tokens == 2 * buffer->layout.token_group_tokens);
    assert(buffer->batch_pages == params->batch_pages);
    assert(buffer->nand_channels == params->nand_channels);
    assert(buffer->block_pages == params->block_pages);
    assert(buffer->domains == params->geometry.batches * params->geometry.layers *
                              CEMU_FDM_KV_KIND_COUNT * params->nand_channels);
    assert(buffer->initialized == 1);
    assert(!buffer->draining && !buffer->sealed && !buffer->failed && !buffer->leases);
    assert(buffer->pool_pages && buffer->pool_pages <= buffer->layout.total_pages);
    assert(buffer->free_pages == buffer->pool_pages && buffer->free_page == 1);
    assert(buffer->hash_size >= 2 * buffer->pool_pages);
    assert((buffer->hash_size & (buffer->hash_size - 1)) == 0);
    assert(buffer->writeback_capacity && buffer->free_writeback == 1);
    assert_bytes(receive, sizeof(*receive), 0);
    assert_bytes(buffer->head_states,
                 buffer->layout.head_count * sizeof(*buffer->head_states), 0);
    assert_bytes(buffer->blocks, buffer->domains * sizeof(*buffer->blocks), 0);
    assert_bytes(buffer->page_hash, buffer->hash_size * sizeof(*buffer->page_hash), 0);
    assert_bytes(&buffer->stats, sizeof(buffer->stats), 0);
    assert_bytes(&buffer->staged[0], sizeof(buffer->staged[0]), 0);
    assert_bytes(&buffer->writebacks[0], sizeof(buffer->writebacks[0]), 0);

    for (uint32_t index = 1; index <= buffer->pool_pages; index++) {
        const FDMKV_StagedPage_t *page = &buffer->staged[index];
        assert(page->next == (index < buffer->pool_pages ? index + 1 : 0));
        assert(!page->key && !page->valid_tokens && !page->hash_next && !page->ready);
        assert_bytes(&page->coordinate, sizeof(page->coordinate), 0);
    }
    for (uint32_t index = 1; index <= buffer->writeback_capacity; index++) {
        const FDMKV_Writeback_t *writeback = &buffer->writebacks[index];
        assert(writeback->next == (index < buffer->writeback_capacity ? index + 1 : 0));
        assert(!writeback->deadline_ns && !writeback->first && !writeback->count && !writeback->active);
    }

    uint64_t data_offset = buffer->staged_data - (uint8_t *)params->data_addr;
    assert(buffer->input == params->data_addr && buffer->input_bytes == params->input_bytes);
    assert(data_offset >= params->input_bytes && data_offset <= params->data_bytes);
    assert(data_offset % params->geometry.page_bytes == 0);
    assert(data_offset - params->input_bytes < params->geometry.page_bytes);
    assert((uint64_t)buffer->pool_pages * params->geometry.page_bytes <= params->data_bytes - data_offset);
    assert_bytes((uint8_t *)params->meta_addr + used, params->meta_bytes - used, 0xa5);
    uint64_t pool_bytes = (uint64_t)buffer->pool_pages * params->geometry.page_bytes;
    assert_bytes(params->data_addr, data_offset, 0x5a);
    assert_bytes(buffer->staged_data, pool_bytes, 0);
    assert_bytes(buffer->staged_data + pool_bytes, params->data_bytes - data_offset - pool_bytes, 0x5a);
    return used;
}

static void test_buffer_init(void)
{
    uint8_t *meta = g_malloc(128 * 1024);
    uint8_t *data = g_malloc(4 * 1024 * 1024);
    FDMKV_InitParams_t params = buffer_params(meta, data);
    FDMKV_Buffer_t *buffer = NULL;
    const uint64_t tokens[] = { 1, 15, 16, 17, 255, 256, 257, 531, 1040 };

    memset(data, 0x5a, params.data_bytes);
    for (uint32_t element_bytes = 2; element_bytes <= 4; element_bytes *= 2) {
        for (size_t index = 0; index < G_N_ELEMENTS(tokens); index++) {
            params.geometry.element_bytes = element_bytes;
            params.geometry.max_tokens = tokens[index];
            memset(data, 0x5a, params.data_bytes);
            memset(meta, 0xa5, params.meta_bytes);
            assert(fdm_kv_buffer_init(&params, &buffer));
            check_buffer(&params, buffer);
        }
    }

    params = buffer_params(meta, data);
    memset(meta, 0xa5, params.meta_bytes);
    memset(data, 0x5a, params.data_bytes);
    assert(fdm_kv_buffer_init(&params, &buffer));
    size_t meta_used = check_buffer(&params, buffer);
    assert(buffer->pool_pages == 256);
    assert(buffer->domains == 24 && buffer->hash_size == 512);
    assert(buffer->writeback_capacity == 89);
    params.meta_bytes = meta_used;
    params.data_bytes = (buffer->staged_data - data) +
                        (uint64_t)buffer->pool_pages * params.geometry.page_bytes;
    memset(meta, 0xa5, params.meta_bytes);
    assert(fdm_kv_buffer_init(&params, &buffer));
    check_buffer(&params, buffer);

    for (unsigned int choice = 0; choice < 31; choice++) {
        params = buffer_params(meta, data);
        memset(data, 0x5a, params.data_bytes);
        memset(meta, 0xa5, params.meta_bytes);
        switch (choice) {
        case 0: params.meta_addr = NULL; break;
        case 1: params.data_addr = NULL; break;
        case 2: params.meta_bytes = 0; break;
        case 3: params.data_bytes = 0; break;
        case 4: params.meta_bytes = meta_used - 1; break;
        case 5: params.data_bytes = 17 * 4096 + 256 * 4096 - 1; break;
        case 6: params.input_bytes = 512; break;
        case 7: params.input_bytes++; break;
        case 8: params.input_bytes = params.data_bytes + 512; break;
        case 9: params.meta_addr = meta + 1; break;
        case 10: params.data_addr = data + 1; break;
        case 11: params.data_addr = meta; break;
        case 12: params.meta_addr = data + 8; break;
        case 13: params.meta_bytes = UINT64_MAX; break;
        case 14: params.data_bytes = UINT64_MAX; break;
        case 15: params.identity.namespace_id = 0; break;
        case 16: params.identity.session_id = 0; break;
        case 17: params.identity.generation = 0; break;
        case 18: params.nand_channels = 0; break;
        case 19: params.nand_channels = 129; break;
        case 20: params.block_pages = 0; break;
        case 21: params.block_pages = 65537; break;
        case 22: params.batch_pages = 0; break;
        case 23: params.geometry.heads = 65537; break;
        case 24: params.geometry.reserved = 1; break;
        case 25: params.geometry.max_tokens = UINT64_MAX; break;
        case 26: params.data_bytes = params.input_bytes; break;
        case 27: params.meta_bytes = sizeof(*buffer); break;
        case 28: params.input_slots = CEMU_FDM_KV_MAX_INPUT_SLOTS + 1; break;
        case 29:
            params.input_slots = 2;
            params.input_bytes = UINT64_MAX - 511;
            break;
        case 30:
            params.input_slots = 2;
            params.data_bytes = 2 * params.input_bytes - 1;
            break;
        }
        buffer = (FDMKV_Buffer_t *)meta;
        assert(!fdm_kv_buffer_init(&params, &buffer));
        assert(buffer == (FDMKV_Buffer_t *)meta);
        assert_bytes(meta, 128 * 1024, 0xa5);
        assert_bytes(data, 4 * 1024 * 1024, 0x5a);
    }

    params = buffer_params(meta, data);
    assert(!fdm_kv_buffer_init(NULL, &buffer));
    assert(!fdm_kv_buffer_init(&params, NULL));
    assert_bytes(meta, params.meta_bytes, 0xa5);
    assert_bytes(data, params.data_bytes, 0x5a);
    memcpy(meta, &params, sizeof(params));
    assert(fdm_kv_buffer_init((FDMKV_InitParams_t *)meta, &buffer));
    check_buffer(&params, buffer);
    g_free(data);
    g_free(meta);
}

int main(void)
{
    test_layout();
    test_partial_groups();
    test_invalid_layout();
    test_buffer_init();
    test_async_opt_capacity();
    return 0;
}

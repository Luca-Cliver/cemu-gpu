#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cemu_def.h"
#include "../../../hw/femu/fdm_kv_aggregate.h"
#include "../../../hw/femu/fdm_kv_layout.h"
#include "fdm_kv_channel.h"

static bool arena_region(uintptr_t base, uint64_t capacity, uint64_t *used,
                         const void *address, uint64_t count, uint64_t width)
{
    uint64_t padding = (8 - *used % 8) % 8;
    if (!count || count > UINT64_MAX / width || *used > capacity ||
        padding > capacity - *used || count * width > capacity - *used - padding ||
        (uintptr_t)address != base + *used + padding) {
        return false;
    }
    *used += padding + count * width;
    return true;
}

static bool valid_buffer(const struct cemu_args *args, const FDMKV_Buffer_t *buffer,
                         const FDMKV_FragmentProgress *progress)
{
    FDMKV_Layout_t layout;
    uint64_t used = sizeof(*buffer);
    uintptr_t meta = (uintptr_t)args->mr_addr[0];
    uintptr_t data = (uintptr_t)args->mr_addr[1];
    if (buffer->version != CEMU_FDM_KV_BUFFER_VERSION ||
        buffer->header_bytes != sizeof(*buffer) || !buffer->initialized ||
        buffer->meta_bytes != (uint64_t)args->mr_len[0] ||
        meta % 8 || data % 8 || buffer->meta_bytes > UINTPTR_MAX - meta ||
        buffer->segment_count != (uint32_t)args->numr - 1 || buffer->segment_reserved ||
        !fdm_kv_layout_init(&layout, &buffer->layout.geometry) ||
        memcmp(&layout, &buffer->layout, sizeof(layout)) ||
        buffer->row_bytes != (uint64_t)layout.geometry.head_dim * layout.geometry.element_bytes ||
        buffer->append_max_tokens != 2 * layout.token_group_tokens ||
        !buffer->nand_channels || !buffer->block_pages || !buffer->pool_pages ||
        buffer->pool_pages > layout.total_pages ||
        buffer->free_pages > buffer->pool_pages || buffer->free_page > buffer->pool_pages ||
        buffer->domains != (uint64_t)layout.geometry.batches * layout.geometry.layers *
                           CEMU_FDM_KV_KIND_COUNT * buffer->nand_channels ||
        !buffer->hash_size || (buffer->hash_size & (buffer->hash_size - 1)) ||
        !buffer->writeback_capacity || buffer->writeback_capacity > buffer->pool_pages ||
        !buffer->input_slots || buffer->input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS ||
        buffer->active_slot >= (buffer->input_slots ? buffer->input_slots : 1) ||
        buffer->input_bytes % 512 ||
        buffer->input_bytes < 512 + 2ULL * buffer->row_bytes ||
        buffer->input_bytes > (uint64_t)args->mr_len[1] /
                              (buffer->input_slots ? buffer->input_slots : 1)) {
        return false;
    }
    const FDMKV_ReceiveState_t *receive = (const void *)(meta + sizeof(*buffer));
    if (!arena_region(meta, buffer->meta_bytes, &used, receive, 1, sizeof(*receive))) {
        return false;
    }
    if (!arena_region(meta, buffer->meta_bytes, &used, buffer->head_states, layout.head_count, sizeof(*buffer->head_states)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->staged, buffer->pool_pages + 1ULL, sizeof(*buffer->staged)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->blocks, buffer->domains, sizeof(*buffer->blocks)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->page_hash, buffer->hash_size, sizeof(*buffer->page_hash)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->writebacks, buffer->writeback_capacity + 1ULL, sizeof(*buffer->writebacks)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->segments, buffer->segment_count, sizeof(*buffer->segments))) {
        return false;
    }
    if (buffer->input_slots) {
        if (!arena_region(meta, buffer->meta_bytes, &used, buffer->slots,
                          buffer->input_slots, sizeof(*buffer->slots))) {
            return false;
        }
        for (uint32_t index = 0; index < buffer->input_slots; index++) {
            const FDMKV_InputSlot_t *slot = &buffer->slots[index];
            if ((uintptr_t)slot->input != data + index * buffer->input_bytes) {
                return false;
            }
            if (!index) {
                if (slot->receive != receive) {
                    return false;
                }
            } else if (!arena_region(meta, buffer->meta_bytes, &used, slot->receive,
                                     1, sizeof(*slot->receive))) {
                return false;
            }
        }
        const FDMKV_InputSlot_t *active = &buffer->slots[buffer->active_slot];
        /* active->input 始终是槽基址；仅用当前片段的独立片头和 KV 坐标。 */
        if (active->state != FDM_KV_SLOT_CONSUMING || active->dma_active ||
            active->dma_offset > buffer->input_bytes || active->dma_offset % 512 ||
            active->wire_bytes > buffer->input_bytes - active->dma_offset ||
            buffer->receive != active->receive || buffer->input != active->input + active->dma_offset) {
            return false;
        }
    }
    if (!progress ||
        !arena_region(meta, buffer->meta_bytes, &used, progress, 1, sizeof(*progress)) ||
        progress->version != CEMU_FDM_KV_FRAGMENT_PROGRESS_VERSION ||
        progress->bytes != sizeof(*progress) || !progress->window_tokens ||
        progress->window_tokens > layout.geometry.max_tokens ||
        progress->bitmap_stride != layout.geometry.max_tokens / 8 +
                                    (layout.geometry.max_tokens % 8 != 0) ||
        !arena_region(meta, buffer->meta_bytes, &used, progress->key_bitmap,
                      layout.head_count, progress->bitmap_stride) ||
        !arena_region(meta, buffer->meta_bytes, &used, progress->value_bitmap,
                      layout.head_count, progress->bitmap_stride) ||
        !arena_region(meta, buffer->meta_bytes, &used, progress->reserved_end,
                      layout.head_count, sizeof(*progress->reserved_end)) ||
        progress->clean_count > buffer->pool_pages - buffer->free_pages) {
        return false;
    }
    uint64_t input_pool_bytes = buffer->input_bytes * (buffer->input_slots ? buffer->input_slots : 1);
    uint64_t padding = (layout.geometry.page_bytes - input_pool_bytes % layout.geometry.page_bytes) %
                       layout.geometry.page_bytes;
    if (padding > (uint64_t)args->mr_len[1] - input_pool_bytes) {
        return false;
    }
    uint64_t offset = input_pool_bytes + padding;
    uint64_t pages = 0, total_bytes = 0;
    for (uint32_t index = 0; index < buffer->segment_count; index++) {
        const FDMKV_DataSegment_t *segment = &buffer->segments[index];
        uintptr_t address = (uintptr_t)args->mr_addr[index + 1];
        uint64_t bytes = args->mr_len[index + 1];
        if (!address || address % 8 || !bytes || bytes > UINT32_MAX ||
            bytes > UINTPTR_MAX - address ||
            (meta < address + bytes && address < meta + buffer->meta_bytes) ||
            segment->address != args->mr_addr[index + 1] || segment->bytes != bytes) {
            return false;
        }
        for (uint32_t previous = 0; previous < index; previous++) {
            uintptr_t other = (uintptr_t)buffer->segments[previous].address;
            if (address < other + buffer->segments[previous].bytes && other < address + bytes) {
                return false;
            }
        }
        uint64_t capacity = (bytes - (index ? 0 : offset)) / layout.geometry.page_bytes;
        uint64_t count = capacity < buffer->pool_pages - pages ? capacity : buffer->pool_pages - pages;
        if (segment->first_page != pages + 1 || segment->page_count != count) {
            return false;
        }
        pages += count;
        total_bytes += bytes;
    }
    return (uintptr_t)buffer->staged_data == data + offset &&
           pages == buffer->pool_pages && total_bytes == buffer->data_bytes;
}

static uint32_t hash_slot(const FDMKV_Buffer_t *buffer, uint64_t key)
{
    uint64_t hash = key * UINT64_C(0x9e3779b97f4a7c15);
    return (hash ^ (hash >> 32)) & (buffer->hash_size - 1);
}

static bool find_page(const FDMKV_Buffer_t *buffer, uint64_t key, uint32_t *result)
{
    uint32_t index = buffer->page_hash[hash_slot(buffer, key)];
    uint32_t visited = 0;
    while (index) {
        if (index > buffer->pool_pages || visited++ >= buffer->pool_pages) {
            return false;
        }
        if (buffer->staged[index].key == key) {
            *result = index;
            return true;
        }
        index = buffer->staged[index].hash_next;
    }
    *result = 0;
    return true;
}

static uint64_t page_key(const FDMKV_Buffer_t *buffer, uint64_t head,
                         uint32_t kind, uint64_t group, uint32_t stripe)
{
    uint64_t token_pages = buffer->layout.geometry.max_tokens / buffer->layout.token_group_tokens +
                          (buffer->layout.geometry.max_tokens % buffer->layout.token_group_tokens != 0);
    uint64_t base = head * buffer->layout.pages_per_head;
    if (kind == FDM_KV_CHANNEL_K) {
        return base + token_pages + group * buffer->layout.channel_group_pages + stripe;
    }
    return base + (kind == FDM_KV_TOKEN_V ? buffer->layout.pages_per_head - token_pages : 0) + group;
}

static uint32_t take_pool_page(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress)
{
    if (buffer->free_pages) {
        uint32_t index = buffer->free_page;
        if (!index || index > buffer->pool_pages) {
            return 0;
        }
        buffer->free_page = buffer->staged[index].next;
        buffer->free_pages--;
        return index;
    }
    /* 只在无空闲页时摘掉最老的干净映射；读方在同一元数据锁下完成复制。 */
    uint32_t index = progress->clean_first;
    if (!progress->clean_count || !index || index > buffer->pool_pages ||
        buffer->staged[index].ready != FDM_KV_PAGE_CLEAN ||
        buffer->staged[index].coordinate.transpose_link) {
        return 0;
    }
    FDMKV_StagedPage_t *page = &buffer->staged[index];
    uint32_t *link = &buffer->page_hash[hash_slot(buffer, page->key)];
    uint32_t visited = 0;
    while (*link != index) {
        if (!*link || *link > buffer->pool_pages || ++visited > buffer->pool_pages) {
            return 0;
        }
        link = &buffer->staged[*link].hash_next;
    }
    *link = page->hash_next;
    progress->clean_first = page->next;
    if (!--progress->clean_count) {
        progress->clean_last = 0;
    }
    memset(fdm_kv_page_data(buffer, index), 0, buffer->layout.geometry.page_bytes);
    return index;
}

static void enqueue_page(FDMKV_Buffer_t *buffer, uint32_t index, uint32_t domain)
{
    FDMKV_StagedPage_t *page = &buffer->staged[index];
    FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
    page->ready = 1;
    page->next = 0;
    if (block->last) {
        buffer->staged[block->last].next = index;
    } else {
        block->first = index;
    }
    block->last = index;
    block->count++;
}

static uint64_t group_count(uint64_t end, uint32_t capacity)
{
    return end / capacity + (end % capacity != 0);
}

static long long reserve_prefix(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                uint64_t stream, const FDMKV_FragmentRun *run)
{
    const FDMKV_Layout_t *layout = &buffer->layout;
    uint64_t end = run->token_first + run->token_count;
    uint64_t previous = progress->reserved_end[stream];
    if (end <= previous) {
        return FDM_KV_AGGREGATE_OK;
    }
    /* channel 组由整数个 token 页组成；仍在同一 token 页内就不会新跨过任何布局的组。 */
    if (previous && (end - 1) / layout->token_group_tokens == (previous - 1) / layout->token_group_tokens) {
        progress->reserved_end[stream] = end;
        return FDM_KV_AGGREGATE_OK;
    }
    uint64_t needed = 0;
    uint64_t first[CEMU_FDM_KV_KIND_COUNT], limit[CEMU_FDM_KV_KIND_COUNT];
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        bool channel = kind == FDM_KV_CHANNEL_K;
        uint32_t capacity = channel ? layout->channel_group_tokens : layout->token_group_tokens;
        first[kind] = group_count(previous, capacity);
        limit[kind] = group_count(end, capacity);
        needed += (limit[kind] - first[kind]) * (channel ? layout->channel_group_pages : 1);
    }
    if (needed > (uint64_t)buffer->free_pages + progress->clean_count) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    /* 水位只表示已经预留过，不代表已到齐或仍驻留。只绑定新跨过的组。 */
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        bool channel = kind == FDM_KV_CHANNEL_K;
        uint32_t capacity = channel ? layout->channel_group_tokens : layout->token_group_tokens;
        uint32_t stripes = channel ? layout->channel_group_pages : 1;
        for (uint64_t group = first[kind]; group < limit[kind]; group++) {
            for (uint32_t stripe = 0; stripe < stripes; stripe++) {
                uint32_t index = take_pool_page(buffer, progress);
                if (!index) {
                    return FDM_KV_AGGREGATE_INVALID;
                }
                uint64_t key = page_key(buffer, stream, kind, group, stripe);
                uint32_t bucket = hash_slot(buffer, key);
                buffer->staged[index] = (FDMKV_StagedPage_t){
                    .key = key, .hash_next = buffer->page_hash[bucket],
                    .coordinate = { .batch = run->batch, .layer = run->layer, .head = run->head,
                        .kind = kind, .token = group * capacity,
                        .channel = channel ? stripe * layout->geometry.channels_per_page : 0 },
                };
                buffer->page_hash[bucket] = index;
                buffer->stats.staged_pages++;
            }
        }
    }
    progress->reserved_end[stream] = end;
    return FDM_KV_AGGREGATE_OK;
}

/* Keep memcpy's size constant so the compiler emits unaligned-safe scalar
 * loads/stores, rather than calling the generic copy routine per element.
 * Source advances one token row; destination advances within one channel. */
#define DEFINE_CHANNEL_COPY(name, width) \
static inline void name(uint8_t *destination, const uint8_t *input, \
                        uint32_t channels, uint32_t tokens, uint32_t capacity, \
                        uint32_t offset, uint64_t row_bytes) \
{ \
    uint8_t *column = destination + (uint64_t)offset * (width); \
    for (uint32_t channel = 0; channel < channels; channel++) { \
        uint8_t *out = column; \
        const uint8_t *in = input + (uint64_t)channel * (width); \
        for (uint32_t token = 0; token < tokens; token++) { \
            memcpy(out, in, (width)); \
            out += (width); \
            in += row_bytes; \
        } \
        column += (uint64_t)capacity * (width); \
    } \
}

DEFINE_CHANNEL_COPY(copy_channel_k_fp16, 2)
DEFINE_CHANNEL_COPY(copy_channel_k_fp32, 4)
#undef DEFINE_CHANNEL_COPY

static void publish_page(FDMKV_Buffer_t *buffer, FDMKV_ChannelQueue *queue, uint32_t kind,
                         uint32_t index, uint32_t domain, uint32_t take, uint32_t capacity)
{
    FDMKV_StagedPage_t *page = &buffer->staged[index];
    page->valid_tokens += take;
    if (queue && kind == FDM_KV_TOKEN_K) {
        page->coordinate.transpose_link = UINT32_MAX;
        if (page->valid_tokens == capacity) {
            fdm_kv_queue_transpose(buffer, queue, index);
        }
    }
    if (page->valid_tokens == capacity) {
        enqueue_page(buffer, index, domain);
    }
}

static bool visit_layout_source(FDMKV_Buffer_t *buffer, const FDMKV_AppendHeader_t *header,
    uint32_t head, uint32_t kind, const uint8_t *input, FDMKV_ChannelQueue *queue)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t head_index = ((uint64_t)header->batch * geometry->layers + header->layer) * geometry->heads + head;
    uint32_t capacity = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_tokens : buffer->layout.token_group_tokens;
    uint32_t stripes = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_pages : 1;
    uint32_t remaining = header->token_count;
    uint64_t token = header->token_first;
    while (remaining) {
        uint32_t offset = token % capacity;
        uint32_t take = remaining < capacity - offset ? remaining : capacity - offset;
        uint64_t group = token / capacity;
        uint32_t domain = (((uint64_t)header->batch * geometry->layers + header->layer) *
                           CEMU_FDM_KV_KIND_COUNT + kind) * buffer->nand_channels + group % buffer->nand_channels;
        FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
        if (block->count > buffer->pool_pages || block->first > buffer->pool_pages ||
            block->last > buffer->pool_pages || (!block->count != !block->first) ||
            (!block->count != !block->last)) {
            return false;
        }
        for (uint32_t stripe = 0; stripe < stripes; stripe++) {
            uint64_t key = page_key(buffer, head_index, kind, group, stripe);
            uint32_t index;
            if (!find_page(buffer, key, &index) || !index || buffer->staged[index].ready ||
                buffer->staged[index].valid_tokens > capacity - take) {
                return false;
            }
            uint8_t *destination = fdm_kv_page_data(buffer, index);
            if (kind != FDM_KV_CHANNEL_K) {
                memcpy(destination + (uint64_t)offset * buffer->row_bytes, input,
                       (uint64_t)take * buffer->row_bytes);
            } else {
                const uint8_t *stripe_input = input + (uint64_t)stripe *
                    geometry->channels_per_page * geometry->element_bytes;
                if (geometry->element_bytes == 2) {
                    copy_channel_k_fp16(destination, stripe_input, geometry->channels_per_page,
                                        take, capacity, offset, buffer->row_bytes);
                } else {
                    copy_channel_k_fp32(destination, stripe_input, geometry->channels_per_page,
                                        take, capacity, offset, buffer->row_bytes);
                }
            }
            publish_page(buffer, queue, kind, index, domain, take, capacity);
        }
        token += take;
        remaining -= take;
        input += (uint64_t)take * buffer->row_bytes;
    }
    return true;
}

/* 入／出函数都持元数据锁；锁外只读受保护的源页，写未发布的 channel 区间。
 * 一个 token 页对齐于一个 channel 组内，不会跨组。目标页在发布前不可能入写回队列。 */
bool fdm_kv_transpose_page_v1(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
    FDMKV_ChannelQueue *queue, uint32_t *indices, void (*set_lock)(void *, bool), void *opaque)
{
    uint32_t index = queue->first;
    if (!index || index > buffer->pool_pages) {
        return false;
    }
    FDMKV_StagedPage_t *source = &buffer->staged[index];
    const FDMKV_Coordinate_t *coord = &source->coordinate;
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t layer = (uint64_t)coord->batch * geometry->layers + coord->layer;
    uint64_t stream = layer * geometry->heads + coord->head;
    uint32_t capacity = buffer->layout.channel_group_tokens;
    uint32_t stripes = buffer->layout.channel_group_pages;
    uint64_t group = coord->token / capacity;
    uint32_t offset = coord->token % capacity, count = source->valid_tokens;
    if (coord->kind != FDM_KV_TOKEN_K || !coord->transpose_link ||
        !count || count > buffer->layout.token_group_tokens || count > capacity - offset) {
        return false;
    }
    for (uint32_t stripe = 0; stripe < stripes; stripe++) {
        uint64_t key = page_key(buffer, stream, FDM_KV_CHANNEL_K, group, stripe);
        if (!find_page(buffer, key, &indices[stripe]) || !indices[stripe] ||
            buffer->staged[indices[stripe]].ready ||
            buffer->staged[indices[stripe]].valid_tokens > capacity - count) {
            return false;
        }
    }
    const uint8_t *input = fdm_kv_page_data(buffer, index);
    set_lock(opaque, false);
    for (uint32_t stripe = 0; stripe < stripes; stripe++) {
        uint8_t *dest = fdm_kv_page_data(buffer, indices[stripe]);
        const uint8_t *in = input + (uint64_t)stripe * geometry->channels_per_page * geometry->element_bytes;
        if (geometry->element_bytes == 2) {
            copy_channel_k_fp16(dest, in, geometry->channels_per_page, count, capacity, offset, buffer->row_bytes);
        } else {
            copy_channel_k_fp32(dest, in, geometry->channels_per_page, count, capacity, offset, buffer->row_bytes);
        }
    }
    set_lock(opaque, true);
    uint32_t domain = (layer * CEMU_FDM_KV_KIND_COUNT + FDM_KV_CHANNEL_K) * buffer->nand_channels +
                      group % buffer->nand_channels;
    for (uint32_t stripe = 0; stripe < stripes; stripe++) {
        FDMKV_StagedPage_t *page = &buffer->staged[indices[stripe]];
        page->valid_tokens += count;
        if (page->valid_tokens == capacity) {
            enqueue_page(buffer, indices[stripe], domain);
        }
    }
    if (queue->last == index) {
        queue->first = queue->last = 0;
    } else {
        queue->first = coord->transpose_link;
    }
    source->coordinate.transpose_link = 0;
    if (source->ready == FDM_KV_PAGE_CLEAN) {
        fdm_kv_link_recyclable(buffer, progress, index);
    }
    return true;
}

#ifdef KV_REFRESH_PROBE
typedef struct {
    uint64_t lookups, trailing, advanced, tokens;
} RefreshKind;
typedef struct {
    uint64_t calls, unchanged;
    RefreshKind kinds[CEMU_FDM_KV_KIND_COUNT];
} RefreshProbe;
static _Thread_local RefreshProbe *refresh_probe;
#endif

static bool fragment_refresh_committed(FDMKV_Buffer_t *buffer, uint64_t stream)
{
    FDMKV_HeadState_t *state = &buffer->head_states[stream];
#ifdef KV_REFRESH_PROBE
    bool advanced = false;
#endif
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
#ifdef KV_REFRESH_PROBE
        uint64_t previous = state->committed[kind];
#endif
        uint32_t capacity = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_tokens :
                                                     buffer->layout.token_group_tokens;
        uint32_t stripes = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_pages : 1;
        if (state->committed[kind] > state->accepted) {
            return false;
        }
        if (state->blocked_layouts & (1U << kind)) {
            continue;
        }
        while (state->committed[kind] < state->accepted) {
            uint64_t group = state->committed[kind] / capacity;
            bool staged = false;
            for (uint32_t stripe = 0; stripe < stripes; stripe++) {
                uint32_t index;
                if (!find_page(buffer, page_key(buffer, stream, kind, group, stripe), &index)) {
                    return false;
                }
#ifdef KV_REFRESH_PROBE
                if (refresh_probe) {
                    refresh_probe->kinds[kind].lookups++;
                    refresh_probe->kinds[kind].trailing += staged;
                }
#endif
                if (index && buffer->staged[index].ready != FDM_KV_PAGE_CLEAN) {
                    /* 一页未下放就足以挡住本组；其他布局仍须独立推进。 */
                    staged = true;
                    break;
                }
            }
            if (staged) {
                state->blocked_layouts |= 1U << kind;
                break;
            }
            /* accepted 以下的缺页只能是已下放页；补洞时也重检，不能只等 writer 回调。 */
            uint64_t take = capacity - state->committed[kind] % capacity;
            uint64_t remaining = state->accepted - state->committed[kind];
            state->committed[kind] += take < remaining ? take : remaining;
        }
#ifdef KV_REFRESH_PROBE
        if (refresh_probe && state->committed[kind] != previous) {
            advanced = true;
            refresh_probe->kinds[kind].advanced++;
            refresh_probe->kinds[kind].tokens += state->committed[kind] - previous;
        }
#endif
    }
#ifdef KV_REFRESH_PROBE
    if (refresh_probe) {
        refresh_probe->calls++;
        refresh_probe->unchanged += !advanced;
    }
#endif
    return true;
}

static long long prepare_run(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                             FDMKV_FragmentRun run, uint64_t stream)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    FDMKV_HeadState_t *state = &buffer->head_states[stream];
    if (state->accepted > geometry->max_tokens || run.token_first < state->accepted) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (run.token_count > progress->window_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (state->readers || run.token_first + run.token_count - state->accepted > progress->window_tokens) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    uint8_t *bitmap = run.kind == FDM_KV_TOKEN_K ? progress->key_bitmap : progress->value_bitmap;
    for (uint64_t token = run.token_first; token < run.token_first + run.token_count; token++) {
        if (fdm_kv_fragment_done(bitmap, progress->bitmap_stride, stream, token)) {
            return FDM_KV_AGGREGATE_INVALID;
        }
    }
    return reserve_prefix(buffer, progress, stream, &run);
}

static bool publish_tokens(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress, uint64_t stream,
                           uint32_t kind, uint64_t first, uint32_t count, uint64_t *paired_total)
{
    FDMKV_HeadState_t *state = &buffer->head_states[stream];
    uint8_t *bitmap = kind == FDM_KV_TOKEN_K ? progress->key_bitmap : progress->value_bitmap;
    const uint8_t *other = kind == FDM_KV_TOKEN_K ? progress->value_bitmap : progress->key_bitmap;
    uint64_t previous = state->accepted;
    /* K/V 各自发布；后台模式下 token 布局足以服务 Attention。 */
    if (count == 1) {
        bool paired = fdm_kv_fragment_done(other, progress->bitmap_stride, stream, first);
        bitmap[stream * progress->bitmap_stride + first / 8] |= 1U << (first % 8);
        *paired_total += paired;
        /* 只改了 first 的一位；未凑齐或不是前缀缺口，就不必再读两张位图。 */
        if (!paired || first != state->accepted) {
            return true;
        }
        state->accepted++;
        if (state->accepted == progress->reserved_end[stream]) {
            return fragment_refresh_committed(buffer, stream);
        }
    } else {
        for (uint64_t token = first; token < first + count; token++) {
            bitmap[stream * progress->bitmap_stride + token / 8] |= 1U << (token % 8);
            *paired_total +=
                fdm_kv_fragment_done(other, progress->bitmap_stride, stream, token);
        }
    }
    while (state->accepted < buffer->layout.geometry.max_tokens &&
           fdm_kv_fragment_done(progress->key_bitmap, progress->bitmap_stride, stream, state->accepted) &&
           fdm_kv_fragment_done(progress->value_bitmap, progress->bitmap_stride, stream, state->accepted)) {
        state->accepted++;
    }
    return state->accepted == previous || fragment_refresh_committed(buffer, stream);
}

static long long aggregate_fragment_run(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                       FDMKV_FragmentRun run, uint64_t consumed, FDMKV_ChannelQueue *queue)
{
    if (run.token_count > UINT64_MAX - buffer->stats.appended_head_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t stream = ((uint64_t)run.batch * geometry->layers + run.layer) * geometry->heads + run.head;
    long long reservation = prepare_run(buffer, progress, run, stream);
    if (reservation != FDM_KV_AGGREGATE_OK) {
        return reservation;
    }
    FDMKV_AppendHeader_t range = {.batch = run.batch, .layer = run.layer,
        .head_first = run.head, .head_count = 1,
        .token_first = run.token_first, .token_count = run.token_count};
    buffer->receive->state = FDM_KV_RX_AGGREGATING;
    const uint8_t *source = buffer->input + CEMU_FDM_KV_FRAGMENT_HEADER_BYTES + consumed;
    uint32_t last_kind = !queue && run.kind == FDM_KV_TOKEN_K ? FDM_KV_CHANNEL_K : run.kind;
    for (uint32_t kind = run.kind; kind <= last_kind; kind++) {
        if (!visit_layout_source(buffer, &range, run.head, kind, source, queue)) {
            goto corrupt;
        }
    }
    if (!publish_tokens(buffer, progress, stream, run.kind, run.token_first, run.token_count,
                        &buffer->stats.appended_head_tokens)) {
        goto corrupt;
    }
    return FDM_KV_AGGREGATE_OK;
corrupt:
    /* 由调用端在汇合并行接收路径后统一终止整个 binding。 */
    buffer->receive->state = FDM_KV_RX_FAILED;
    return FDM_KV_AGGREGATE_INVALID;
}

typedef struct {
    FDMKV_FragmentRun run;
    uint64_t stream, first_key, offset;
    uint32_t heads, domain;
} DecodeRow;

typedef struct {
    uint8_t *destination;
    uint64_t stream, token;
    uint32_t page, domain, kind;
} DecodeVector;

/* 每个 K/V 平面的行只解码一次。首末行可从任意 head 起止，cursor 始终停在下一行。 */
static bool next_decode_row(FDMKV_Buffer_t *buffer, FDMKV_FragmentCursor *cursor, DecodeRow *row)
{
    if (!fdm_kv_fragment_next(cursor, &row->run) || row->run.token_count != 1) {
        return false;
    }
    const FDMKV_FragmentRun *run = &row->run;
    uint32_t remaining_heads = cursor->fragment.head_count - (run->head - cursor->fragment.head_first);
    uint64_t available = 1 + (cursor->end - cursor->next) / cursor->vector_bytes;
    row->heads = available < remaining_heads ? available : remaining_heads;
    cursor->next += (row->heads - 1ULL) * cursor->vector_bytes;
    uint64_t batch_layer = (uint64_t)run->batch * buffer->layout.geometry.layers + run->layer;
    row->stream = batch_layer * buffer->layout.geometry.heads + run->head;
    uint32_t capacity = buffer->layout.token_group_tokens;
    uint64_t group = run->token_first / capacity;
    row->first_key = page_key(buffer, row->stream, run->kind, group, 0);
    row->offset = run->token_first % capacity * cursor->vector_bytes;
    row->domain = (batch_layer * CEMU_FDM_KV_KIND_COUNT + run->kind) * buffer->nand_channels +
                  group % buffer->nand_channels;
    const FDMKV_BlockQueue_t *block = &buffer->blocks[row->domain];
    return block->count <= buffer->pool_pages && block->first <= buffer->pool_pages &&
           block->last <= buffer->pool_pages && (!block->count == !block->first) && (!block->count == !block->last);
}

static long long prepare_decode_vector(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                       const DecodeRow *row, uint32_t head_offset, DecodeVector *vector)
{
    FDMKV_FragmentRun run = row->run;
    run.head += head_offset;
    uint64_t stream = row->stream + head_offset;
    long long status = prepare_run(buffer, progress, run, stream);
    if (status != FDM_KV_AGGREGATE_OK) {
        return status;
    }
    uint64_t key = row->first_key + head_offset * buffer->layout.pages_per_head;
    uint32_t page;
    if (!find_page(buffer, key, &page) || !page || buffer->staged[page].ready ||
        buffer->staged[page].valid_tokens >= buffer->layout.token_group_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    *vector = (DecodeVector){ .destination = fdm_kv_page_data(buffer, page) + row->offset,
        .stream = stream, .token = run.token_first, .page = page, .domain = row->domain, .kind = run.kind };
    return FDM_KV_AGGREGATE_OK;
}

static bool publish_decode_vector(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                  FDMKV_ChannelQueue *queue, const DecodeVector *vector, uint64_t *paired)
{
    publish_page(buffer, queue, vector->kind, vector->page, vector->domain, 1, buffer->layout.token_group_tokens);
    return publish_tokens(buffer, progress, vector->stream, vector->kind, vector->token, 1, paired);
}

static long long aggregate_decode_row(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                      FDMKV_ChannelQueue *queue, FDMKV_FragmentCursor *cursor, uint64_t *consumed)
{
    DecodeRow row;
    if (!next_decode_row(buffer, cursor, &row) || row.heads > UINT64_MAX - buffer->stats.appended_head_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    uint64_t paired = 0;
    long long status = FDM_KV_AGGREGATE_OK;
    for (uint32_t offset = 0; offset < row.heads; offset++) {
        DecodeVector vector;
        status = prepare_decode_vector(buffer, progress, &row, offset, &vector);
        if (status != FDM_KV_AGGREGATE_OK) {
            break;
        }
        buffer->receive->state = FDM_KV_RX_AGGREGATING;
        memcpy(vector.destination, buffer->input + CEMU_FDM_KV_FRAGMENT_HEADER_BYTES + *consumed, cursor->vector_bytes);
        if (!publish_decode_vector(buffer, progress, queue, &vector, &paired)) {
            buffer->receive->state = FDM_KV_RX_FAILED;
            status = FDM_KV_AGGREGATE_INVALID;
            break;
        }
        *consumed += cursor->vector_bytes;
    }
    /* 行中途遇到 reader 或页池背压也只记已发布的部分，下次从 consumed 恢复。 */
    buffer->stats.appended_head_tokens += paired;
    return status;
}

#ifdef KV_BENCH_THREADS
#include "fdm_kv_copy_bench.h"
#endif

long long fdm_kv_aggregate_deferred_v1(void *opaque,
    FDMKV_FragmentProgress *progress, FDMKV_ChannelQueue *queue)
{
    struct cemu_args *args = opaque;
    if (!args || !progress || args->numr < 2 ||
        (uint32_t)args->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 ||
        !args->mr_addr || !args->mr_len || !args->mr_addr[0] || !args->mr_addr[1] ||
        (uintptr_t)args->mr_addr[0] % 8 || args->mr_len[0] < (long long)sizeof(FDMKV_Buffer_t) ||
        args->mr_len[1] <= 0 || (uint64_t)args->cparam1 != CEMU_FDM_KV_AGGREGATE_COMMAND ||
        args->cparam2 < 0 || args->buffer_len || args->data_buffer) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_Buffer_t *buffer = args->mr_addr[0];
    if (!valid_buffer(args, buffer, progress)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_ReceiveState_t *receive = buffer->receive;
    FDMKV_InputSlot_t *slot = &buffer->slots[buffer->active_slot];
    if (__atomic_load_n(&buffer->failed, __ATOMIC_RELAXED) || buffer->draining ||
        buffer->sealed || receive->state != FDM_KV_RX_READY) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    FDMKV_Fragment fragment;
    if (slot->wire_bytes > buffer->input_bytes ||
        slot->wire_bytes > UINT32_MAX || receive->received_end != slot->wire_bytes ||
        !fdm_kv_fragment_decode(buffer->input, slot->wire_bytes, slot->wire_bytes,
                               &buffer->identity, &buffer->layout.geometry, &fragment)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    /* 第一版沿用有界窗口：原写单流跨度不能超过它，避免长 K 段等同命令后面的 V。 */
    if (fragment.token_count > progress->window_tokens || buffer->stats.append_commands == UINT64_MAX) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if ((uint64_t)args->cparam2 < receive->max_write_ready_ns) {
        return FDM_KV_AGGREGATE_WAIT_TIME;
    }
    uint64_t consumed = progress->consumed_bytes[buffer->active_slot];
    if (consumed >= fragment.payload_length || consumed % buffer->row_bytes) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_FragmentCursor cursor;
    FDMKV_FragmentRun run;
    if (!fdm_kv_fragment_cursor_init(&cursor, &fragment)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    const uint64_t initial = consumed;
#ifdef KV_BENCH_THREADS
    if (fragment.decode_rows && !consumed) {
        if (!queue || !bench_context || fragment.token_count != 1) {
            return FDM_KV_AGGREGATE_INVALID;
        }
        long long status = bench_decode(buffer, progress, queue, &cursor);
        if (status != FDM_KV_AGGREGATE_OK) {
            return status;
        }
        consumed = fragment.payload_length;
    }
#endif
    while (consumed < fragment.payload_length) {
        cursor.next = fragment.payload_offset + consumed;
        long long result;
        if (fragment.decode_rows && queue) {
            result = aggregate_decode_row(buffer, progress, queue, &cursor, &consumed);
        } else {
            if (!fdm_kv_fragment_next(&cursor, &run)) {
                return FDM_KV_AGGREGATE_INVALID;
            }
            if (run.token_count > buffer->append_max_tokens) {
                run.token_count = buffer->append_max_tokens;
            }
            run.payload_length = (uint64_t)run.token_count * buffer->row_bytes;
            result = aggregate_fragment_run(buffer, progress, run, consumed, queue);
            if (result == FDM_KV_AGGREGATE_OK) {
                consumed += run.payload_length;
            }
        }
        if (result != FDM_KV_AGGREGATE_OK) {
            if (result == FDM_KV_AGGREGATE_BUSY || result == FDM_KV_AGGREGATE_NO_SPACE) {
                /* 已完成部分必须发布；下一轮从阻塞段继续，不重写之前的 KV。 */
                progress->consumed_bytes[buffer->active_slot] = consumed;
                receive->state = FDM_KV_RX_READY;
                if (consumed != initial) {
                    return FDM_KV_AGGREGATE_PROGRESS;
                }
            }
            return result;
        }
    }
    progress->consumed_bytes[buffer->active_slot] = 0;
    buffer->stats.append_commands++;
    receive->state = FDM_KV_RX_AGGREGATED;
    return FDM_KV_AGGREGATE_OK;
}

long long fdm_kv_aggregate_fragment_v1(struct cemu_args *args, FDMKV_FragmentProgress *progress)
{
    return fdm_kv_aggregate_deferred_v1(args, progress, NULL);
}

long long fdm_kv_aggregate_bank_fragment_v1(struct cemu_args *args,
                                            FDMKV_FragmentProgress *progress)
{
    return fdm_kv_aggregate_fragment_v1(args, progress);
}

long long fdm_kv_aggregate(struct cemu_args *args)
{
    (void)args;
    /* 普通 EXEC 没有已占用的片段槽，只有 binding 的常驻服务可以执行聚合。 */
    return FDM_KV_AGGREGATE_INVALID;
}

static int aggregate_service_loop(const FDMKV_ServiceRuntime *runtime)
{
    if (!runtime || runtime->version != CEMU_FDM_KV_SERVICE_VERSION ||
        runtime->bytes != sizeof(*runtime) || !runtime->poll || !runtime->relax) {
        return -1;
    }
    for (;;) {
        FDMKV_ServiceResult result = runtime->poll(runtime->opaque);
        if (result == FDM_KV_SERVICE_STOP) {
            return 0;
        }
        if (result != FDM_KV_SERVICE_IDLE && result != FDM_KV_SERVICE_PROGRESS) {
            return -1;
        }
        runtime->relax(runtime->opaque, result);
    }
}

int fdm_kv_aggregate_service_v3(const FDMKV_ServiceRuntime *runtime)
{
#ifdef KV_BENCH_THREADS
    return bench_service(runtime, aggregate_service_loop);
#else
    return aggregate_service_loop(runtime);
#endif
}

typedef struct AggregateState {
    FDMKV_Buffer_t *buffer;
    FDMKV_FragmentProgress *progress;
    uint32_t cursor;
    FDMKV_ChannelQueue queue;
    uint32_t indices[];
} AggregateState;

static void dispatch_inputs(void *opaque, const FDMKV_InputWindow *inputs)
{
    AggregateState *state = opaque;
    for (uint32_t scanned = 0; scanned < inputs->count; scanned++) {
        uint32_t index = state->cursor;
        state->cursor = index + 1 == inputs->count ? 0 : index + 1;
        uint32_t status = inputs->slots[index].state;
        if (status != FDM_KV_SLOT_RECEIVED && status != FDM_KV_SLOT_READY) {
            continue;
        }
        FDMKV_ServiceResult result = inputs->try_consume(inputs->opaque, index);
        if (result == FDM_KV_SERVICE_MORE) {
            state->cursor = index;
        }
        if (result != FDM_KV_SERVICE_SKIP) {
            return;
        }
    }
}

static long long consume_inline(void *opaque, void *args)
{
    AggregateState *state = opaque;
    return fdm_kv_aggregate_fragment_v1(args, state->progress);
}

static long long consume_deferred(void *opaque, void *args)
{
    AggregateState *state = opaque;
    return fdm_kv_aggregate_deferred_v1(args, state->progress, &state->queue);
}

static bool channel_pending(const void *opaque)
{
    const AggregateState *state = opaque;
    return state->queue.first != 0;
}

static bool transpose_next(void *opaque, const FDMKV_BackgroundRuntime *runtime)
{
    AggregateState *state = opaque;
    FDMKV_Buffer_t *buffer = state->buffer;
    if (!fdm_kv_transpose_page_v1(buffer, state->progress, &state->queue,
            state->indices, runtime->set_lock, runtime->opaque)) {
        return false;
    }
    runtime->publish(runtime->opaque, state->indices, buffer->layout.channel_group_pages,
                     buffer->staged[state->indices[0]].ready == FDM_KV_PAGE_READY);
    return true;
}

static bool queue_channel_tails(void *opaque)
{
    AggregateState *state = opaque;
    FDMKV_Buffer_t *buffer = state->buffer;
    if (state->queue.first) {
        return false;
    }
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    for (uint32_t bucket = 0; bucket < buffer->hash_size; bucket++) {
        for (uint32_t index = buffer->page_hash[bucket]; index; index = buffer->staged[index].hash_next) {
            FDMKV_StagedPage_t *page = &buffer->staged[index];
            const FDMKV_Coordinate_t *coord = &page->coordinate;
            if (!coord->transpose_link) {
                continue;
            }
            uint64_t stream = ((uint64_t)coord->batch * geometry->layers + coord->layer) *
                              geometry->heads + coord->head;
            uint64_t accepted = buffer->head_states[stream].accepted;
            if (coord->kind != FDM_KV_TOKEN_K || coord->token >= accepted ||
                accepted - coord->token != page->valid_tokens) {
                return false;
            }
            fdm_kv_queue_transpose(buffer, &state->queue, index);
        }
    }
    return true;
}

bool fdm_kv_aggregate_init_v3(uint32_t version, uint32_t bytes, FDMKV_Operator *ops,
    FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress)
{
    if (version != CEMU_FDM_KV_SERVICE_VERSION || bytes != sizeof(*ops) || !ops ||
        !buffer || !progress || !buffer->input_slots ||
        buffer->input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS) {
        return false;
    }
    const char *setting = getenv("CEMU_FDM_DEFER_CHANNEL_K");
    bool deferred = setting && !strcmp(setting, "1");
    uint32_t stripes = deferred ? buffer->layout.channel_group_pages : 0;
    AggregateState *state = calloc(1, sizeof(*state) + stripes * sizeof(*state->indices));
    if (!state) {
        return false;
    }
    state->buffer = buffer;
    state->progress = progress;
    *ops = (FDMKV_Operator){
        .state = state,
        .run = fdm_kv_aggregate_service_v3,
        .dispatch = dispatch_inputs,
        .consume = deferred ? consume_deferred : consume_inline,
        .background_pending = deferred ? channel_pending : NULL,
        .background_step = deferred ? transpose_next : NULL,
        .flush = deferred ? queue_channel_tails : NULL,
        .destroy = free,
        .token_fallback = deferred,
    };
    return true;
}

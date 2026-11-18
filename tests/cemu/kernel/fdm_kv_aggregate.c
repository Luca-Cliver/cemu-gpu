#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "cemu_def.h"
#include "../../../hw/femu/fdm_kv_aggregate.h"
#include "../../../hw/femu/fdm_kv_layout.h"
#include "../../../hw/femu/fdm_kv_reorder.h"
#include "../../../hw/femu/fdm_kv_fragment_aggregate.h"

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
                         const FDMKV_Reorder *reorder, bool consuming,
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
        buffer->input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS ||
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
    uint64_t units = buffer->input_bytes / CEMU_FDM_KV_RECEIVE_UNIT_BYTES;
    if (receive->bitmap_bytes != units / 8 + (units % 8 != 0) ||
        !arena_region(meta, buffer->meta_bytes, &used, receive->received_bitmap, receive->bitmap_bytes, 1) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->head_states, layout.head_count, sizeof(*buffer->head_states)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->staged, buffer->pool_pages + 1ULL, sizeof(*buffer->staged)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->blocks, buffer->domains, sizeof(*buffer->blocks)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->page_hash, buffer->hash_size, sizeof(*buffer->page_hash)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->writebacks, buffer->writeback_capacity + 1ULL, sizeof(*buffer->writebacks)) ||
        !arena_region(meta, buffer->meta_bytes, &used, buffer->segments, buffer->segment_count, sizeof(*buffer->segments))) {
        return false;
    }
    if (buffer->input_slots) {
        if (!arena_region(meta, buffer->meta_bytes, &used, buffer->slots,
                          buffer->input_slots, sizeof(*buffer->slots)) ||
            !arena_region(meta, buffer->meta_bytes, &used, buffer->received_heads,
                          layout.head_count, sizeof(*buffer->received_heads))) {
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
                                     1, sizeof(*slot->receive)) ||
                       slot->receive->bitmap_bytes != receive->bitmap_bytes ||
                       !arena_region(meta, buffer->meta_bytes, &used,
                                     slot->receive->received_bitmap, receive->bitmap_bytes, 1)) {
                return false;
            }
        }
        const FDMKV_InputSlot_t *active = &buffer->slots[buffer->active_slot];
        if ((consuming && (active->state != FDM_KV_SLOT_CONSUMING || active->dma_active)) ||
            buffer->receive != active->receive || buffer->input != active->input ||
            (!reorder && !progress && active->receive->header.request_id != buffer->next_aggregate_id)) {
            return false;
        }
    } else if (buffer->slots || buffer->received_heads || buffer->next_receive_id ||
               buffer->next_aggregate_id || buffer->last_transfer_id ||
               buffer->receive != receive || buffer->input != args->mr_addr[1]) {
        return false;
    }
    if (reorder && (!buffer->input_slots ||
        !arena_region(meta, buffer->meta_bytes, &used, reorder, 1, sizeof(*reorder)) ||
        reorder->version != CEMU_FDM_KV_REORDER_VERSION || reorder->bytes != sizeof(*reorder) ||
        reorder->rescue_pages > buffer->free_pages || (!reorder->rescue_transfer && reorder->rescue_pages) ||
        !reorder->window_tokens || reorder->window_tokens > layout.geometry.max_tokens ||
        reorder->bitmap_stride != layout.geometry.max_tokens / 8 +
                                   (layout.geometry.max_tokens % 8 != 0) ||
        !arena_region(meta, buffer->meta_bytes, &used, reorder->token_bitmap,
                      layout.head_count, reorder->bitmap_stride))) {
        return false;
    }
    if (progress && (reorder || !buffer->input_slots ||
        !arena_region(meta, buffer->meta_bytes, &used, progress, 1, sizeof(*progress)) ||
        progress->version != CEMU_FDM_KV_FRAGMENT_PROGRESS_VERSION ||
        progress->bytes != sizeof(*progress) || !progress->window_tokens ||
        progress->window_tokens > layout.geometry.max_tokens ||
        progress->bitmap_stride != layout.geometry.max_tokens / 8 +
                                    (layout.geometry.max_tokens % 8 != 0) ||
        !arena_region(meta, buffer->meta_bytes, &used, progress->key_bitmap,
                      layout.head_count, progress->bitmap_stride) ||
        !arena_region(meta, buffer->meta_bytes, &used, progress->value_bitmap,
                      layout.head_count, progress->bitmap_stride))) {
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

static bool free_next(const FDMKV_Buffer_t *buffer, uint32_t *index)
{
    if (*index > buffer->pool_pages) {
        return false;
    }
    if (*index) {
        *index = buffer->staged[*index].next;
    }
    return *index <= buffer->pool_pages;
}

static bool free_pages_valid(const FDMKV_Buffer_t *buffer, uint64_t needed)
{
    uint32_t index = buffer->free_page, slow = index, fast = index;
    for (uint64_t page = 0; page < needed; page++) {
        uint32_t allocated;
        if (!index || index > buffer->pool_pages ||
            !find_page(buffer, buffer->staged[index].key, &allocated) || allocated == index ||
            !free_next(buffer, &index) || !free_next(buffer, &slow) ||
            !free_next(buffer, &fast) || !free_next(buffer, &fast) || (fast && slow == fast)) {
            return false;
        }
    }
    return true;
}

static uint32_t allocate_page(FDMKV_Buffer_t *buffer, uint64_t key,
                              const FDMKV_Coordinate_t *coordinate)
{
    uint32_t index = buffer->free_page;
    uint32_t slot = hash_slot(buffer, key);
    FDMKV_StagedPage_t *page = &buffer->staged[index];
    buffer->free_page = page->next;
    buffer->free_pages--;
    *page = (FDMKV_StagedPage_t) { .key = key, .coordinate = *coordinate,
                                 .hash_next = buffer->page_hash[slot] };
    buffer->page_hash[slot] = index;
    memset(fdm_kv_page_data(buffer, index),
           0, buffer->layout.geometry.page_bytes);
    buffer->stats.staged_pages++;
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

static uint32_t packet_batches(const FDMKV_AppendHeader_t *header)
{
    return header->version == CEMU_FDM_KV_LAYER_PACKET_VERSION ? header->batch_count : 1;
}

static bool packet_overlap(const FDMKV_AppendHeader_t *first,
                            const FDMKV_AppendHeader_t *second)
{
    return first->layer == second->layer &&
        first->batch < (uint64_t)second->batch + packet_batches(second) &&
        second->batch < (uint64_t)first->batch + packet_batches(first) &&
        first->head_first < (uint64_t)second->head_first + second->head_count &&
        second->head_first < (uint64_t)first->head_first + first->head_count &&
        first->token_first < second->token_first + second->token_count &&
        second->token_first < first->token_first + first->token_count;
}

static bool reserve_layout_bitmap(FDMKV_Buffer_t *buffer, const uint8_t *bitmap, uint64_t stride,
    const FDMKV_AppendHeader_t *header, uint32_t batch, uint32_t head,
    uint32_t kind, bool apply, uint64_t *needed)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t stream = ((uint64_t)batch * geometry->layers + header->layer) * geometry->heads + head;
    uint32_t capacity = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_tokens :
                                                 buffer->layout.token_group_tokens;
    uint32_t stripes = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_pages : 1;
    uint64_t end = header->token_first + header->token_count;
    uint64_t first = buffer->head_states[stream].accepted / capacity;
    for (uint64_t group = first; group <= (end - 1) / capacity; group++) {
        uint64_t domain = (((uint64_t)batch * geometry->layers + header->layer) *
                           CEMU_FDM_KV_KIND_COUNT + kind) * buffer->nand_channels + group % buffer->nand_channels;
        const FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
        if (block->count > buffer->pool_pages || block->first > buffer->pool_pages ||
            block->last > buffer->pool_pages || (!block->count != !block->first) ||
            (!block->count != !block->last)) {
            return false;
        }
        uint64_t token = group * capacity;
        uint32_t valid = 0;
        for (uint32_t offset = 0; offset < capacity && token + offset < geometry->max_tokens; offset++) {
            valid += fdm_kv_fragment_done(bitmap, stride, stream, token + offset);
        }
        for (uint32_t stripe = 0; stripe < stripes; stripe++) {
            uint64_t key = page_key(buffer, stream, kind, group, stripe);
            uint32_t index;
            if (!find_page(buffer, key, &index)) {
                return false;
            }
            if (index) {
                if (buffer->staged[index].valid_tokens != valid ||
                    !!buffer->staged[index].ready != (valid == capacity)) {
                    return false;
                }
            } else if (valid != capacity) {
                /* 缺口必须有物理暂存页；已有部分有效数据却找不到页属于状态损坏。 */
                if (valid) {
                    return false;
                }
                if (!apply) {
                    (*needed)++;
                } else {
                    FDMKV_Coordinate_t coordinate = { .batch = batch, .layer = header->layer,
                        .head = head, .kind = kind, .token = token,
                        .channel = kind == FDM_KV_CHANNEL_K ? stripe * geometry->channels_per_page : 0 };
                    allocate_page(buffer, key, &coordinate);
                }
            }
            /* 完整后序页可以已经下放；独立 token 位图保留它的完成事实，不重新分配。 */
        }
    }
    return true;
}

static bool reserve_layout(FDMKV_Buffer_t *buffer, const FDMKV_Reorder *reorder,
    const FDMKV_AppendHeader_t *header, uint32_t batch, uint32_t head,
    uint32_t kind, bool apply, uint64_t *needed)
{
    return reserve_layout_bitmap(buffer, reorder->token_bitmap, reorder->bitmap_stride,
                                  header, batch, head, kind, apply, needed);
}

static long long preflight_packet(FDMKV_Buffer_t *buffer, FDMKV_Reorder *reorder,
    const FDMKV_AppendHeader_t *header, uint32_t own_slot, bool frontier, uint64_t *needed)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    /* 包自身超出窗口时永远等不到可执行条件，应报错而不是永久 BUSY。 */
    if (header->token_count > reorder->window_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    for (uint32_t slot = 0; slot < buffer->input_slots; slot++) {
        if (slot != own_slot && reorder->reserved_transfer[slot] &&
            packet_overlap(header, &buffer->slots[slot].receive->header)) {
            return FDM_KV_AGGREGATE_INVALID;
        }
    }
    for (uint32_t batch = header->batch; batch < header->batch + packet_batches(header); batch++) {
        for (uint32_t head = header->head_first; head < header->head_first + header->head_count; head++) {
            uint64_t stream = ((uint64_t)batch * geometry->layers + header->layer) * geometry->heads + head;
            const FDMKV_HeadState_t *state = &buffer->head_states[stream];
            if (header->token_first < state->accepted) {
                return FDM_KV_AGGREGATE_INVALID;
            }
            if (frontier && header->token_first != state->accepted) {
                return FDM_KV_AGGREGATE_BUSY;
            }
            if (state->readers || header->token_first + header->token_count - state->accepted >
                                  reorder->window_tokens) {
                return FDM_KV_AGGREGATE_BUSY;
            }
            for (uint64_t token = header->token_first; token < header->token_first + header->token_count; token++) {
                if (fdm_kv_token_done(reorder, stream, token)) {
                    return FDM_KV_AGGREGATE_INVALID;
                }
            }
            for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
                if (!reserve_layout(buffer, reorder, header, batch, head, kind, false, needed)) {
                    return FDM_KV_AGGREGATE_INVALID;
                }
            }
        }
    }
    return FDM_KV_AGGREGATE_OK;
}

static long long reserve_packet(FDMKV_Buffer_t *buffer, FDMKV_Reorder *reorder,
                                 uint64_t *needed)
{
    FDMKV_ReceiveState_t *receive = buffer->receive;
    const FDMKV_AppendHeader_t *header = &receive->header;
    uint64_t transfer = buffer->slots[buffer->active_slot].transfer_id;
    if (!transfer) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (reorder->reserved_transfer[buffer->active_slot] == transfer) {
        return FDM_KV_AGGREGATE_OK;
    }
    if (reorder->reserved_transfer[buffer->active_slot] || receive->aggregate_batch ||
        receive->aggregate_tokens || reorder->rescue_pages > buffer->free_pages) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    bool rescue = reorder->rescue_transfer == transfer;
    if (reorder->rescue_transfer && !rescue && packet_overlap(header, &reorder->rescue_header)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    long long status = preflight_packet(buffer, reorder, header, buffer->active_slot, false, needed);
    if (status != FDM_KV_AGGREGATE_OK) {
        return status;
    }
    /* 普通包不能动用补洞额度；补洞包实际缺页数可能因其他包预留而减少。 */
    uint64_t available = rescue ? reorder->rescue_pages : buffer->free_pages - reorder->rescue_pages;
    if (*needed > available) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    if (*needed > buffer->free_pages) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    if (!free_pages_valid(buffer, *needed)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    /* 跨全部 batch/head/三种布局预检成功后才一起预留，失败不能留下半套缺口页。 */
    for (uint32_t batch = header->batch; batch < header->batch + packet_batches(header); batch++) {
        for (uint32_t head = header->head_first; head < header->head_first + header->head_count; head++) {
            for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
                reserve_layout(buffer, reorder, header, batch, head, kind, true, needed);
            }
        }
    }
    reorder->reserved_transfer[buffer->active_slot] = transfer;
    if (rescue) {
        reorder->rescue_transfer = 0;
        reorder->rescue_pages = 0;
        memset(&reorder->rescue_header, 0, sizeof(reorder->rescue_header));
    }
    return FDM_KV_AGGREGATE_OK;
}

long long fdm_kv_rescue_reserve_v1(void *opaque, FDMKV_Reorder *reorder,
    const FDMKV_AdmissionDescriptor_t *descriptor)
{
    struct cemu_args *args = opaque;
    if (!args || !reorder || !descriptor || args->numr < 2 ||
        (uint32_t)args->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 || !args->mr_addr || !args->mr_len ||
        !args->mr_addr[0] || !args->mr_addr[1] || (uintptr_t)args->mr_addr[0] % 8 ||
        args->mr_len[0] < (long long)sizeof(FDMKV_Buffer_t) || args->mr_len[1] <= 0) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_Buffer_t *buffer = args->mr_addr[0];
    if (!valid_buffer(args, buffer, reorder, false, NULL)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (buffer->failed || buffer->draining || buffer->sealed || reorder->rescue_transfer) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    /* 入参来自 admission 已解码的主机序描述，不再当作小端 wire 读取。 */
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    if (descriptor->operation != FDM_KV_OP_APPEND || !descriptor->transfer_id ||
        descriptor->session_id != buffer->identity.session_id ||
        descriptor->generation != buffer->identity.generation || !descriptor->request_id ||
        descriptor->request_id == UINT64_MAX || !descriptor->batch_count ||
        descriptor->batch >= geometry->batches || descriptor->batch_count > geometry->batches - descriptor->batch ||
        descriptor->layer >= geometry->layers || !descriptor->head_count ||
        descriptor->head_first >= geometry->heads || descriptor->head_count > geometry->heads - descriptor->head_first ||
        !descriptor->token_count || descriptor->token_first >= geometry->max_tokens ||
        descriptor->token_count > geometry->max_tokens - descriptor->token_first ||
        descriptor->wire_bytes > buffer->input_bytes) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_AppendHeader_t header = {
        .magic = CEMU_FDM_KV_PACKET_MAGIC, .version = CEMU_FDM_KV_LAYER_PACKET_VERSION,
        .header_bytes = CEMU_FDM_KV_PACKET_HEADER_BYTES, .operation = descriptor->operation,
        .session_id = descriptor->session_id, .generation = descriptor->generation,
        .request_id = descriptor->request_id, .wire_bytes = descriptor->wire_bytes,
        .batch = descriptor->batch, .batch_count = descriptor->batch_count,
        .layer = descriptor->layer, .head_first = descriptor->head_first, .head_count = descriptor->head_count,
        .token_first = descriptor->token_first, .token_count = descriptor->token_count,
    };
    uint64_t needed = 0;
    long long status = preflight_packet(buffer, reorder, &header, UINT32_MAX, true, &needed);
    if (status != FDM_KV_AGGREGATE_OK) {
        return status;
    }
    if (needed > buffer->free_pages) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    if (!free_pages_valid(buffer, needed)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    reorder->rescue_transfer = descriptor->transfer_id;
    reorder->rescue_pages = needed;
    reorder->rescue_header = header;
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

static const uint8_t *packet_key(const FDMKV_Buffer_t *buffer, uint32_t relative_head)
{
    const FDMKV_ReceiveState_t *receive = buffer->receive;
    const FDMKV_AppendHeader_t *packet = &receive->header;
    uint64_t vector = (uint64_t)receive->aggregate_batch * packet->head_count + relative_head;
    return buffer->input + CEMU_FDM_KV_PACKET_HEADER_BYTES +
        (vector * packet->token_count + receive->aggregate_tokens) * buffer->row_bytes;
}

static bool visit_layout_source(FDMKV_Buffer_t *buffer, const FDMKV_AppendHeader_t *header,
    uint32_t head, uint32_t kind, bool apply, uint64_t *needed, const uint8_t *input)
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
        if (!apply && (block->count > buffer->pool_pages ||
            block->first > buffer->pool_pages || block->last > buffer->pool_pages ||
            (!block->count != !block->first) || (!block->count != !block->last))) {
            return false;
        }
        for (uint32_t stripe = 0; stripe < stripes; stripe++) {
            uint64_t key = page_key(buffer, head_index, kind, group, stripe);
            uint32_t index;
            if (!find_page(buffer, key, &index)) {
                return false;
            }
            if (!apply) {
                if ((!index && offset) || (index && (buffer->staged[index].ready ||
                    buffer->staged[index].valid_tokens != offset))) {
                    return false;
                }
                *needed += !index;
                continue;
            }
            if (!index) {
                FDMKV_Coordinate_t coordinate = { .batch = header->batch, .layer = header->layer,
                    .head = head, .kind = kind, .token = token - offset,
                    .channel = kind == FDM_KV_CHANNEL_K ? stripe * geometry->channels_per_page : 0 };
                index = allocate_page(buffer, key, &coordinate);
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
            buffer->staged[index].valid_tokens += take;
            if (buffer->staged[index].valid_tokens == capacity) {
                enqueue_page(buffer, index, domain);
            }
        }
        token += take;
        remaining -= take;
        input += (uint64_t)take * buffer->row_bytes;
    }
    return true;
}

static bool visit_layout(FDMKV_Buffer_t *buffer, const FDMKV_AppendHeader_t *header,
                         uint32_t head, uint32_t kind, bool apply, uint64_t *needed)
{
    const uint8_t *input = packet_key(buffer, head - header->head_first) +
        (kind == FDM_KV_TOKEN_V ? header->payload_bytes / 2 : 0);
    return visit_layout_source(buffer, header, head, kind, apply, needed, input);
}

typedef struct AggregateTimer {
    FDMKV_AggregateProfile *profile;
    FDMKV_ProfileClock now_ns;
    uint64_t last;
    FDMKV_AggregateStage stage;
} AggregateTimer;

static void profile_stage(AggregateTimer *timer, FDMKV_AggregateStage next)
{
    if (timer) {
        uint64_t now = timer->now_ns();
        timer->profile->host_ns[timer->stage] += now - timer->last;
        timer->last = now;
        timer->stage = next;
    }
}

/* Only for one-token appends inside an existing token group. The caller keeps
 * the buffer lock across validation and apply. Save the looked-up page indices
 * on this call's stack; no persistent cache or invalidation protocol is needed.
 * The generic path handles group boundaries and packets exceeding this bound. */
#define DECODE_PLAN_PAGES 2048
static inline void prefetch_channel_write(const FDMKV_Buffer_t *buffer, uint32_t index,
                                         uint32_t offset)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint8_t *column = fdm_kv_page_data(buffer, index) + (uint64_t)offset * geometry->element_bytes;
    for (uint32_t channel = 0; channel < geometry->channels_per_page; channel++) {
        __builtin_prefetch(column, 1, 1);
        column += (uint64_t)buffer->layout.channel_group_tokens * geometry->element_bytes;
    }
}

static long long append_decode_existing(FDMKV_Buffer_t *buffer,
                                        const FDMKV_AppendHeader_t *header,
                                        uint64_t first_head, AggregateTimer *timer)
{
    uint32_t indices[DECODE_PLAN_PAGES], used = 0;
    const FDMKV_Layout_t *layout = &buffer->layout;
    const FDMKV_Geometry_t *geometry = &layout->geometry;
    uint64_t token_pages = geometry->max_tokens / layout->token_group_tokens +
                          (geometry->max_tokens % layout->token_group_tokens != 0);
    uint32_t capacities[3] = { layout->token_group_tokens, layout->channel_group_tokens,
                               layout->token_group_tokens };
    uint32_t stripes[3] = { 1, layout->channel_group_pages, 1 };
    /* Prefetching costs more than it saves for small/hot buffers. Use the
     * bounded lookahead only once staged page storage exceeds 64 MiB.
     * This is a Host implementation heuristic, not a device timing model. */
    bool prefetch = (uint64_t)buffer->stats.staged_pages * geometry->page_bytes >
                    UINT64_C(64) * 1024 * 1024;
    uint32_t offsets[3], domains[3];
    uint64_t key_offsets[3];
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        uint64_t group = header->token_first / capacities[kind];
        offsets[kind] = header->token_first % capacities[kind];
        key_offsets[kind] = group * stripes[kind] +
            (kind == FDM_KV_CHANNEL_K ? token_pages :
             kind == FDM_KV_TOKEN_V ? layout->pages_per_head - token_pages : 0);
        domains[kind] = (((uint64_t)header->batch * geometry->layers + header->layer) *
            CEMU_FDM_KV_KIND_COUNT + kind) * buffer->nand_channels + group % buffer->nand_channels;
    }
    profile_stage(timer, FDM_KV_AGG_STAGE_preflight);
    for (uint32_t relative = 0; relative < header->head_count; relative++) {
        const FDMKV_HeadState_t *head = &buffer->head_states[first_head + relative];
        if (head->accepted != header->token_first) {
            return FDM_KV_AGGREGATE_INVALID;
        }
        if (head->readers) {
            return FDM_KV_AGGREGATE_BUSY;
        }
        uint64_t base = (first_head + relative) * layout->pages_per_head;
        for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            const FDMKV_BlockQueue_t *block = &buffer->blocks[domains[kind]];
            if (block->count > buffer->pool_pages || block->first > buffer->pool_pages ||
                block->last > buffer->pool_pages || (!block->count != !block->first) ||
                (!block->count != !block->last)) {
                return FDM_KV_AGGREGATE_INVALID;
            }
            for (uint32_t stripe = 0; stripe < stripes[kind]; stripe++) {
                uint32_t index;
                if (!find_page(buffer, base + key_offsets[kind] + stripe, &index) || !index ||
                    buffer->staged[index].ready || buffer->staged[index].valid_tokens != offsets[kind]) {
                    return FDM_KV_AGGREGATE_INVALID;
                }
                indices[used++] = index;
            }
        }
    }
    profile_stage(timer, FDM_KV_AGG_STAGE_free_list); /* No new pages needed. */
    buffer->receive->state = FDM_KV_RX_AGGREGATING;
    used = 0;
    for (uint32_t relative = 0; relative < header->head_count; relative++) {
        const uint8_t *key = packet_key(buffer, relative);
        for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            profile_stage(timer, kind == FDM_KV_CHANNEL_K ? FDM_KV_AGG_STAGE_channel_k :
                                 kind == FDM_KV_TOKEN_V ? FDM_KV_AGG_STAGE_token_v : FDM_KV_AGG_STAGE_token_k);
            if (prefetch && kind == FDM_KV_CHANNEL_K) {
                for (uint32_t ahead = 0; ahead < 4 && ahead < stripes[kind]; ahead++) {
                    prefetch_channel_write(buffer, indices[used + ahead], offsets[kind]);
                }
            }
            for (uint32_t stripe = 0; stripe < stripes[kind]; stripe++) {
                if (prefetch && kind == FDM_KV_CHANNEL_K && stripe + 4 < stripes[kind]) {
                    prefetch_channel_write(buffer, indices[used + 4], offsets[kind]);
                }
                uint32_t index = indices[used++];
                uint8_t *destination = fdm_kv_page_data(buffer, index);
                if (kind == FDM_KV_CHANNEL_K) {
                    const uint8_t *input = key + (uint64_t)stripe * geometry->channels_per_page * geometry->element_bytes;
                    if (geometry->element_bytes == 2) {
                        copy_channel_k_fp16(destination, input, geometry->channels_per_page,
                                            1, capacities[kind], offsets[kind], buffer->row_bytes);
                    } else {
                        copy_channel_k_fp32(destination, input, geometry->channels_per_page,
                                            1, capacities[kind], offsets[kind], buffer->row_bytes);
                    }
                } else {
                    memcpy(destination + offsets[kind] * buffer->row_bytes,
                           key + (kind == FDM_KV_TOKEN_V ? header->payload_bytes / 2 : 0), buffer->row_bytes);
                }
                if (++buffer->staged[index].valid_tokens == capacities[kind]) {
                    enqueue_page(buffer, index, domains[kind]);
                }
            }
        }
    }
    return FDM_KV_AGGREGATE_OK;
}

static long long aggregate_impl(struct cemu_args *args, AggregateTimer *timer,
                                FDMKV_Reorder *reorder)
{
    if (!args || args->numr < 2 || (uint32_t)args->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 ||
        !args->mr_addr || !args->mr_len ||
        !args->mr_addr[0] || !args->mr_addr[1] || (uintptr_t)args->mr_addr[0] % 8 ||
        args->mr_len[0] < (long long)sizeof(FDMKV_Buffer_t) || args->mr_len[1] <= 0 ||
        (uint64_t)args->cparam1 != CEMU_FDM_KV_AGGREGATE_COMMAND || args->cparam2 < 0 ||
        args->buffer_len || args->data_buffer) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_Buffer_t *buffer = args->mr_addr[0];
    if (!valid_buffer(args, buffer, reorder, true, NULL)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_ReceiveState_t *receive = buffer->receive;
    const FDMKV_AppendHeader_t *header = &receive->header;
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    bool layer_packet = header->version == CEMU_FDM_KV_LAYER_PACKET_VERSION;
    uint32_t batches = layer_packet ? header->batch_count : 1;
    if (buffer->failed || buffer->draining || buffer->sealed || receive->state != FDM_KV_RX_READY) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    if (!receive->header_valid || header->magic != CEMU_FDM_KV_PACKET_MAGIC ||
        (!layer_packet && header->version != CEMU_FDM_KV_PACKET_VERSION) || header->operation != FDM_KV_OP_APPEND ||
        header->header_bytes != CEMU_FDM_KV_PACKET_HEADER_BYTES || (!layer_packet && header->reserved) ||
        header->session_id != buffer->identity.session_id || header->generation != buffer->identity.generation ||
        !header->request_id || header->request_id == UINT64_MAX ||
        (!reorder && (header->request_id != receive->next_request_id || receive->next_request_id == UINT64_MAX)) ||
        header->batch >= geometry->batches || !batches || batches > geometry->batches - header->batch ||
        header->layer >= geometry->layers ||
        header->head_first >= geometry->heads || !header->head_count ||
        header->head_count > geometry->heads - header->head_first || !header->token_count ||
        (!layer_packet && header->token_count > buffer->append_max_tokens) || header->token_first > geometry->max_tokens ||
        header->token_count > geometry->max_tokens - header->token_first ||
        header->wire_bytes > buffer->input_bytes || header->wire_bytes < CEMU_FDM_KV_PACKET_HEADER_BYTES ||
        header->payload_bytes > header->wire_bytes - CEMU_FDM_KV_PACKET_HEADER_BYTES) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    uint64_t rows = (uint64_t)header->head_count * header->token_count;
    if (rows > UINT64_MAX / batches || receive->aggregate_batch >= batches ||
        receive->aggregate_tokens >= header->token_count ||
        (!layer_packet && (receive->aggregate_batch || receive->aggregate_tokens))) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    rows *= batches;
    if (rows > UINT64_MAX / (2ULL * buffer->row_bytes) ||
        header->payload_bytes != rows * 2 * buffer->row_bytes ||
        buffer->stats.append_commands == UINT64_MAX ||
        rows > UINT64_MAX - buffer->stats.appended_head_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if ((uint64_t)args->cparam2 < receive->max_write_ready_ns) {
        return FDM_KV_AGGREGATE_WAIT_TIME;
    }
    uint64_t needed = 0;
    if (reorder) {
        profile_stage(timer, FDM_KV_AGG_STAGE_preflight);
        long long result = reserve_packet(buffer, reorder, &needed);
        if (result != FDM_KV_AGGREGATE_OK) {
            return result;
        }
    }
    FDMKV_AppendHeader_t chunk = *header;
    if (layer_packet) {
        chunk.batch += receive->aggregate_batch;
        chunk.token_first += receive->aggregate_tokens;
        chunk.token_count -= receive->aggregate_tokens;
        uint32_t limit = buffer->append_max_tokens - chunk.token_first % buffer->append_max_tokens;
        if (chunk.token_count > limit) {
            chunk.token_count = limit;
        }
        header = &chunk;
    }
    rows = (uint64_t)header->head_count * header->token_count;
    uint64_t first_head = ((uint64_t)header->batch * geometry->layers + header->layer) * geometry->heads + header->head_first;
    if (reorder) {
        for (uint32_t relative = 0; relative < header->head_count; relative++) {
            if (buffer->head_states[first_head + relative].readers) {
                return FDM_KV_AGGREGATE_BUSY;
            }
        }
        goto apply;
    }
    if (header->token_count == 1 && header->token_first % buffer->layout.token_group_tokens &&
        (uint64_t)header->head_count * (2ULL + buffer->layout.channel_group_pages) <= DECODE_PLAN_PAGES) {
        long long result = append_decode_existing(buffer, header, first_head, timer);
        if (result != FDM_KV_AGGREGATE_OK) {
            return result;
        }
        goto commit;
    }
    profile_stage(timer, FDM_KV_AGG_STAGE_preflight);
    for (uint32_t relative = 0; relative < header->head_count; relative++) {
        if (buffer->head_states[first_head + relative].accepted != header->token_first) {
            return FDM_KV_AGGREGATE_INVALID;
        }
        if (buffer->head_states[first_head + relative].readers) {
            return FDM_KV_AGGREGATE_BUSY;
        }
        for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            if (!visit_layout(buffer, header, header->head_first + relative, kind, false, &needed)) {
                return FDM_KV_AGGREGATE_INVALID;
            }
        }
    }
    if (needed > buffer->free_pages) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    profile_stage(timer, FDM_KV_AGG_STAGE_free_list);
    if (!free_pages_valid(buffer, needed)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
apply:
    receive->state = FDM_KV_RX_AGGREGATING;
    for (uint32_t relative = 0; relative < header->head_count; relative++) {
        for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            FDMKV_AggregateStage stage = kind == FDM_KV_CHANNEL_K ? FDM_KV_AGG_STAGE_channel_k :
                kind == FDM_KV_TOKEN_V ? FDM_KV_AGG_STAGE_token_v : FDM_KV_AGG_STAGE_token_k;
            profile_stage(timer, stage);
            visit_layout(buffer, header, header->head_first + relative, kind, true, &needed);
        }
    }
commit:
    profile_stage(timer, FDM_KV_AGG_STAGE_commit);
    for (uint32_t relative = 0; relative < header->head_count; relative++) {
        FDMKV_HeadState_t *state = &buffer->head_states[first_head + relative];
        if (reorder) {
            uint8_t *bitmap = reorder->token_bitmap + (first_head + relative) * reorder->bitmap_stride;
            /* 三种布局全部写完才置位；只推进连续前缀，不等待前序包才完成本包。 */
            for (uint64_t token = header->token_first; token < header->token_first + header->token_count; token++) {
                bitmap[token / 8] |= 1U << (token % 8);
            }
            while (state->accepted < geometry->max_tokens &&
                   fdm_kv_token_done(reorder, first_head + relative, state->accepted)) {
                state->accepted++;
            }
        } else {
            state->accepted += header->token_count;
        }
    }
    buffer->stats.appended_head_tokens += rows;
    if (timer) {
        timer->profile->successful_calls++;
        timer->profile->new_pages += needed;
        timer->profile->copied_bytes += 3 * rows * buffer->row_bytes;
        timer->profile->channel_elements += rows * geometry->head_dim;
    }
    if (layer_packet) {
        receive->aggregate_tokens += header->token_count;
        if (receive->aggregate_tokens == receive->header.token_count) {
            receive->aggregate_tokens = 0;
            receive->aggregate_batch++;
        }
        if (receive->aggregate_batch < batches) {
            receive->state = FDM_KV_RX_READY;
            return FDM_KV_AGGREGATE_PROGRESS;
        }
    }
    buffer->stats.append_commands++;
    if (reorder) {
        reorder->reserved_transfer[buffer->active_slot] = 0;
    }
    receive->state = FDM_KV_RX_AGGREGATED;
    return FDM_KV_AGGREGATE_OK;
}

static bool fragment_refresh_committed(FDMKV_Buffer_t *buffer, uint64_t stream)
{
    FDMKV_HeadState_t *state = &buffer->head_states[stream];
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        uint32_t capacity = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_tokens :
                                                     buffer->layout.token_group_tokens;
        uint32_t stripes = kind == FDM_KV_CHANNEL_K ? buffer->layout.channel_group_pages : 1;
        if (state->committed[kind] > state->accepted) {
            return false;
        }
        while (state->committed[kind] < state->accepted) {
            uint64_t group = state->committed[kind] / capacity;
            bool staged = false;
            for (uint32_t stripe = 0; stripe < stripes; stripe++) {
                uint32_t index;
                if (!find_page(buffer, page_key(buffer, stream, kind, group, stripe), &index)) {
                    return false;
                }
                staged |= index != 0;
            }
            if (staged) {
                break;
            }
            /* accepted 以下的缺页只能是已下放页；补洞时也重检，不能只等 writer 回调。 */
            uint64_t take = capacity - state->committed[kind] % capacity;
            uint64_t remaining = state->accepted - state->committed[kind];
            state->committed[kind] += take < remaining ? take : remaining;
        }
    }
    return true;
}

static long long aggregate_fragment_run(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                                       FDMKV_FragmentRun run, uint64_t consumed)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t stream = ((uint64_t)run.batch * geometry->layers + run.layer) * geometry->heads + run.head;
    FDMKV_HeadState_t *state = &buffer->head_states[stream];
    if (state->accepted > geometry->max_tokens || run.token_first < state->accepted ||
        buffer->stats.append_commands == UINT64_MAX ||
        run.token_count > UINT64_MAX - buffer->stats.appended_head_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (run.token_count > progress->window_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (state->readers || run.token_first + run.token_count - state->accepted > progress->window_tokens) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    uint8_t *bitmap = run.kind == FDM_KV_TOKEN_K ? progress->key_bitmap : progress->value_bitmap;
    const uint8_t *other = run.kind == FDM_KV_TOKEN_K ? progress->value_bitmap : progress->key_bitmap;
    for (uint64_t token = run.token_first; token < run.token_first + run.token_count; token++) {
        if (fdm_kv_fragment_done(bitmap, progress->bitmap_stride, stream, token)) {
            return FDM_KV_AGGREGATE_INVALID;
        }
    }
    FDMKV_AppendHeader_t range = {.batch = run.batch, .layer = run.layer,
        .head_first = run.head, .head_count = 1,
        .token_first = run.token_first, .token_count = run.token_count};
    uint64_t needed = 0;
    /* 即使当前只收到 K，也预留 V 和前方缺口，避免后序数据挤掉补齐所需页面。 */
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        const uint8_t *done = kind == FDM_KV_TOKEN_V ? progress->value_bitmap : progress->key_bitmap;
        if (!reserve_layout_bitmap(buffer, done, progress->bitmap_stride,
                                   &range, run.batch, run.head, kind, false, &needed)) {
            return FDM_KV_AGGREGATE_INVALID;
        }
    }
    if (needed > buffer->free_pages) {
        return FDM_KV_AGGREGATE_NO_SPACE;
    }
    if (!free_pages_valid(buffer, needed)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    for (uint32_t kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        const uint8_t *done = kind == FDM_KV_TOKEN_V ? progress->value_bitmap : progress->key_bitmap;
        if (!reserve_layout_bitmap(buffer, done, progress->bitmap_stride,
                                   &range, run.batch, run.head, kind, true, &needed)) {
            goto corrupt;
        }
    }
    buffer->receive->state = FDM_KV_RX_AGGREGATING;
    const uint8_t *source = buffer->input + CEMU_FDM_KV_FRAGMENT_HEADER_BYTES + consumed;
    uint32_t last_kind = run.kind == FDM_KV_TOKEN_K ? FDM_KV_CHANNEL_K : FDM_KV_TOKEN_V;
    for (uint32_t kind = run.kind; kind <= last_kind; kind++) {
        if (!visit_layout_source(buffer, &range, run.head, kind, true, &needed, source)) {
            goto corrupt;
        }
    }
    /* 数据先落三种目标布局，K/V 各自发布；已下放页的完成事实仍留在这些位图中。 */
    for (uint64_t token = run.token_first; token < run.token_first + run.token_count; token++) {
        bitmap[stream * progress->bitmap_stride + token / 8] |= 1U << (token % 8);
        buffer->stats.appended_head_tokens +=
            fdm_kv_fragment_done(other, progress->bitmap_stride, stream, token);
    }
    uint64_t previous = state->accepted;
    while (state->accepted < geometry->max_tokens &&
           fdm_kv_fragment_done(progress->key_bitmap, progress->bitmap_stride, stream, state->accepted) &&
           fdm_kv_fragment_done(progress->value_bitmap, progress->bitmap_stride, stream, state->accepted)) {
        state->accepted++;
    }
    if (state->accepted != previous && !fragment_refresh_committed(buffer, stream)) {
        goto corrupt;
    }
    return FDM_KV_AGGREGATE_OK;
corrupt:
    /* 由调用端在汇合并行接收路径后统一终止整个 binding。 */
    buffer->receive->state = FDM_KV_RX_FAILED;
    return FDM_KV_AGGREGATE_INVALID;
}

long long fdm_kv_aggregate_fragment_v1(struct cemu_args *args,
                                     FDMKV_FragmentProgress *progress)
{
    if (!args || !progress || args->numr < 2 ||
        (uint32_t)args->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 ||
        !args->mr_addr || !args->mr_len || !args->mr_addr[0] || !args->mr_addr[1] ||
        (uintptr_t)args->mr_addr[0] % 8 || args->mr_len[0] < (long long)sizeof(FDMKV_Buffer_t) ||
        args->mr_len[1] <= 0 || (uint64_t)args->cparam1 != CEMU_FDM_KV_AGGREGATE_COMMAND ||
        args->cparam2 < 0 || args->buffer_len || args->data_buffer) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_Buffer_t *buffer = args->mr_addr[0];
    if (!valid_buffer(args, buffer, NULL, true, progress)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    FDMKV_ReceiveState_t *receive = buffer->receive;
    FDMKV_InputSlot_t *slot = &buffer->slots[buffer->active_slot];
    if (__atomic_load_n(&buffer->failed, __ATOMIC_RELAXED) || buffer->draining ||
        buffer->sealed || receive->state != FDM_KV_RX_READY) {
        return FDM_KV_AGGREGATE_BUSY;
    }
    FDMKV_Fragment fragment;
    if (slot->transfer_id || slot->wire_bytes > buffer->input_bytes ||
        slot->wire_bytes > UINT32_MAX || receive->received_end != slot->wire_bytes ||
        !fdm_kv_fragment_decode(buffer->input, slot->wire_bytes, slot->wire_bytes,
                               &buffer->identity, &buffer->layout.geometry, &fragment)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    /* 第一版沿用有界窗口：原写单流跨度不能超过它，避免长 K 段等同命令后面的 V。 */
    if (fragment.token_count > progress->window_tokens) {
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
    while (consumed < fragment.payload_length) {
        cursor.next = fragment.payload_offset + consumed;
        if (!fdm_kv_fragment_next(&cursor, &run)) {
            return FDM_KV_AGGREGATE_INVALID;
        }
        if (run.token_count > buffer->append_max_tokens) {
            run.token_count = buffer->append_max_tokens;
        }
        run.payload_length = (uint64_t)run.token_count * buffer->row_bytes;
        long long result = aggregate_fragment_run(buffer, progress, run, consumed);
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
        consumed += run.payload_length;
    }
    progress->consumed_bytes[buffer->active_slot] = 0;
    buffer->stats.append_commands++;
    receive->state = FDM_KV_RX_AGGREGATED;
    return FDM_KV_AGGREGATE_OK;
}

long long fdm_kv_aggregate(struct cemu_args *args)
{
    return aggregate_impl(args, NULL, NULL);
}

long long fdm_kv_aggregate_reorder_v1(struct cemu_args *args, FDMKV_Reorder *reorder)
{
    return reorder ? aggregate_impl(args, NULL, reorder) : FDM_KV_AGGREGATE_INVALID;
}

long long fdm_kv_aggregate_profile_v1(void *args, FDMKV_AggregateProfile *profile,
                                    FDMKV_ProfileClock now_ns)
{
    if (!profile || !now_ns) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    AggregateTimer timer = { .profile = profile, .now_ns = now_ns,
                            .stage = FDM_KV_AGG_STAGE_validate, .last = now_ns() };
    profile->calls++;
    long long result = aggregate_impl(args, &timer, NULL);
    profile_stage(&timer, FDM_KV_AGG_STAGE_commit);
    return result;
}

long long fdm_kv_aggregate_reorder_profile_v1(void *args, FDMKV_Reorder *reorder,
    FDMKV_AggregateProfile *profile, FDMKV_ProfileClock now_ns)
{
    if (!reorder || (profile && !now_ns)) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    if (!profile) {
        return aggregate_impl(args, NULL, reorder);
    }
    /* 常驻服务复用同一乱序核心；关闭计时时不读取时钟。 */
    AggregateTimer timer = { .profile = profile, .now_ns = now_ns,
                            .stage = FDM_KV_AGG_STAGE_validate, .last = now_ns() };
    profile->calls++;
    long long result = aggregate_impl(args, &timer, reorder);
    profile_stage(&timer, FDM_KV_AGG_STAGE_commit);
    return result;
}

static long long service_aggregate(void *args, FDMKV_AggregateProfile *profile,
                                   FDMKV_ProfileClock now_ns)
{
    return profile ? fdm_kv_aggregate_profile_v1(args, profile, now_ns) :
                     aggregate_impl(args, NULL, NULL);
}

int fdm_kv_aggregate_service_v1(const FDMKV_ServiceRuntime *runtime)
{
    if (!runtime || runtime->version != CEMU_FDM_KV_SERVICE_VERSION ||
        runtime->bytes != sizeof(*runtime) || !runtime->step || !runtime->relax) {
        return -1;
    }
    for (;;) {
        FDMKV_ServiceResult result = runtime->step(runtime->opaque, service_aggregate);
        if (result == FDM_KV_SERVICE_STOP) {
            return 0;
        }
        if (result != FDM_KV_SERVICE_IDLE && result != FDM_KV_SERVICE_PROGRESS) {
            return -1;
        }
        runtime->relax(runtime->opaque, result);
    }
}

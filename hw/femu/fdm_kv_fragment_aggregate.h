#ifndef CEMU_FDM_KV_FRAGMENT_AGGREGATE_H
#define CEMU_FDM_KV_FRAGMENT_AGGREGATE_H

#include "fdm_kv_fragment.h"
#include "fdm_kv_aggregate.h"

#define CEMU_FDM_KV_FRAGMENT_PROGRESS_VERSION 3U

enum FDMKVPageState {
    FDM_KV_PAGE_FILLING, FDM_KV_PAGE_READY, FDM_KV_PAGE_CLEAN
};

/* MR0 尾部的持久完成事实；页下放和 input 回收不能清除 K/V 位。 */
typedef struct FDMKV_FragmentProgress {
    uint32_t version, bytes;
    uint64_t window_tokens, bitmap_stride;
    uint8_t *key_bitmap, *value_bitmap;
    uint64_t consumed_bytes[CEMU_FDM_KV_MAX_INPUT_SLOTS];
    uint64_t *reserved_end;
    uint32_t clean_first, clean_last, clean_count;
} FDMKV_FragmentProgress;

/* NAND 完成后才可复用；仍保留哈希映射供 Attention 命中。调用者持元数据锁。 */
static inline void fdm_kv_link_recyclable(FDMKV_Buffer_t *buffer,
    FDMKV_FragmentProgress *progress, uint32_t index)
{
    buffer->staged[index].next = 0;
    if (progress->clean_last) {
        buffer->staged[progress->clean_last].next = index;
    } else {
        progress->clean_first = index;
    }
    progress->clean_last = index;
    progress->clean_count++;
}

static inline void fdm_kv_cache_written_page(FDMKV_Buffer_t *buffer,
    FDMKV_FragmentProgress *progress, uint32_t index)
{
    const FDMKV_Coordinate_t *coord = &buffer->staged[index].coordinate;
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint64_t stream = ((uint64_t)coord->batch * geometry->layers + coord->layer) * geometry->heads + coord->head;
    buffer->head_states[stream].blocked_layouts &= ~(1U << coord->kind);
    buffer->staged[index].ready = FDM_KV_PAGE_CLEAN;
    buffer->stats.staged_pages--;
    if (!buffer->staged[index].coordinate.transpose_link) {
        fdm_kv_link_recyclable(buffer, progress, index);
    }
}

/* 链只保存页号；半页可直接按 token 读，到满页或最终 DRAIN 才转置。 */
typedef struct FDMKV_ChannelQueue {
    uint32_t first, last;
} FDMKV_ChannelQueue;

static inline void fdm_kv_queue_transpose(FDMKV_Buffer_t *buffer,
    FDMKV_ChannelQueue *queue, uint32_t index)
{
    if (queue->last) {
        buffer->staged[queue->last].coordinate.transpose_link = index;
    } else {
        queue->first = index;
    }
    buffer->staged[index].coordinate.transpose_link = UINT32_MAX;
    queue->last = index;
}

typedef long long (*FDMKV_DeferredFragment)(void *, FDMKV_FragmentProgress *, FDMKV_ChannelQueue *);
typedef bool (*FDMKV_TransposePage)(FDMKV_Buffer_t *, FDMKV_FragmentProgress *,
    FDMKV_ChannelQueue *, uint32_t *, void (*)(void *, bool), void *);

typedef long long (*FDMKV_FragmentFunction)(void *args, FDMKV_FragmentProgress *progress);

static inline bool fdm_kv_fragment_done(const uint8_t *bitmap, uint64_t stride,
                                       uint64_t head, uint64_t token)
{
    return (bitmap[head * stride + token / 8] >> (token % 8)) & 1U;
}

struct cemu_args;
/* 调用方持有 KV 元数据锁；每次处理一个有界的连续 head/token 段。 */
long long fdm_kv_aggregate_fragment_v1(struct cemu_args *args,
                                     FDMKV_FragmentProgress *progress);

#endif

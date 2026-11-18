#ifndef CEMU_FDM_KV_FRAGMENT_AGGREGATE_H
#define CEMU_FDM_KV_FRAGMENT_AGGREGATE_H

#include "fdm_kv_fragment.h"
#include "fdm_kv_aggregate.h"

#define CEMU_FDM_KV_FRAGMENT_PROGRESS_VERSION 1U

/* MR0 尾部的持久完成事实；页下放和 input 回收不能清除 K/V 位。 */
typedef struct FDMKV_FragmentProgress {
    uint32_t version, bytes;
    uint64_t window_tokens, bitmap_stride;
    uint8_t *key_bitmap, *value_bitmap;
    uint64_t consumed_bytes[CEMU_FDM_KV_MAX_INPUT_SLOTS];
} FDMKV_FragmentProgress;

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

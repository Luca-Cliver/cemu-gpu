#ifndef CEMU_FDM_KV_REORDER_H
#define CEMU_FDM_KV_REORDER_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"
#include "fdm_kv_aggregate.h"

#define CEMU_FDM_KV_REORDER_VERSION 2U

/* 放在 MR0 元数据尾部；不改变既有同步 buffer 的 424 字节 ABI。 */
typedef struct FDMKV_Reorder {
    uint32_t version;
    uint32_t bytes;
    uint64_t window_tokens;
    uint64_t bitmap_stride;
    uint8_t *token_bitmap;
    uint64_t reserved_transfer[CEMU_FDM_KV_MAX_INPUT_SLOTS];
    /* 补洞准入只预留页数额度；真正分配页仍由整包收齐后的算子完成。 */
    uint64_t rescue_transfer;
    uint64_t rescue_pages;
    FDMKV_AppendHeader_t rescue_header;
} FDMKV_Reorder;

static inline bool fdm_kv_token_done(const FDMKV_Reorder *reorder,
                                    uint64_t head, uint64_t token)
{
    return (reorder->token_bitmap[head * reorder->bitmap_stride + token / 8] >>
            (token % 8)) & 1U;
}

struct cemu_args;
long long fdm_kv_aggregate_reorder_v1(struct cemu_args *args, FDMKV_Reorder *reorder);
typedef long long (*FDMKV_ReorderFunction)(void *, FDMKV_Reorder *,
    FDMKV_AggregateProfile *, FDMKV_ProfileClock);
long long fdm_kv_aggregate_reorder_profile_v1(void *args, FDMKV_Reorder *reorder,
    FDMKV_AggregateProfile *profile, FDMKV_ProfileClock now_ns);
typedef long long (*FDMKV_RescueFunction)(void *, FDMKV_Reorder *,
    const FDMKV_AdmissionDescriptor_t *);
long long fdm_kv_rescue_reserve_v1(void *args, FDMKV_Reorder *reorder,
    const FDMKV_AdmissionDescriptor_t *descriptor);

#endif

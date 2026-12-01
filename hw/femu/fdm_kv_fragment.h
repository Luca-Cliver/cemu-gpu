#ifndef CEMU_FDM_KV_FRAGMENT_H
#define CEMU_FDM_KV_FRAGMENT_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"

#define CEMU_FDM_KV_FRAGMENT_MAGIC 0x31464b46U
#define CEMU_FDM_KV_FRAGMENT_VERSION 1U
#define CEMU_FDM_KV_FRAGMENT_ROWS_VERSION 2U
#define CEMU_FDM_KV_DECODE_MAX_ROWS 52U
#define CEMU_FDM_KV_FRAGMENT_HEADER_BYTES 512U

/* 小端线缆头；不携带包 ID、描述 DMA 地址或设备槽号。 */
typedef struct FDMKV_FragmentHeader {
    uint32_t magic, version, header_bytes, operation;
    uint64_t session_id, generation;
    uint64_t payload_bytes, payload_offset, payload_length;
    uint64_t token_first;
    uint32_t batch, layer, head_first, head_count;
    uint32_t token_count, batch_count, head_dim, element_bytes;
    uint8_t reserved[416];
} FDMKV_FragmentHeader;

/* 主机字节序元数据；payload_offset=0 是原始 K 的首字节。 */
typedef struct FDMKV_Fragment {
    uint64_t session_id, generation;
    uint64_t payload_bytes, payload_offset, payload_length;
    uint64_t token_first;
    uint32_t batch, layer, head_first, head_count;
    uint32_t token_count, batch_count, head_dim, element_bytes;
    /* 可选小端 (slot, token_first) 表，借用当前片段头，与 input 同寿命。 */
    const uint8_t *decode_rows;
} FDMKV_Fragment;

typedef struct FDMKV_FragmentRange {
    uint64_t payload_offset;
    uint32_t payload_length;
    uint32_t wire_bytes;
} FDMKV_FragmentRange;

typedef struct FDMKV_FragmentRun {
    uint32_t kind, batch, layer, head;
    uint64_t token_first;
    uint32_t token_count;
    uint64_t payload_offset, payload_length;
} FDMKV_FragmentRun;

typedef struct FDMKV_FragmentCursor {
    FDMKV_Fragment fragment;
    uint64_t next, end, vector_bytes, kind_bytes;
} FDMKV_FragmentCursor;

#ifdef __cplusplus
extern "C" {
#endif

/* 只规划范围，不分配内存；非末片 KV 长度按控制器页对齐。 */
bool fdm_kv_fragment_plan(uint64_t payload_bytes, uint64_t offset,
    uint32_t max_command_bytes, uint32_t controller_page_bytes,
    FDMKV_FragmentRange *range);

/* 仅写 512B 头，不复制 KV；第一版只接受完整向量。 */
bool fdm_kv_fragment_encode(const FDMKV_Fragment *fragment, void *header,
    size_t header_capacity, uint32_t *wire_bytes);
bool fdm_kv_fragment_decode(const void *header, size_t header_available,
    uint32_t wire_bytes, const FDMKV_Identity_t *identity,
    const FDMKV_Geometry_t *geometry, FDMKV_Fragment *fragment);
bool fdm_kv_fragment_is_drain(const void *header, uint32_t wire_bytes,
    const FDMKV_Identity_t *identity);

/* 每次返回同一 kind/batch/head 的连续 token 范围，不逐元素迭代。 */
bool fdm_kv_fragment_cursor_init(FDMKV_FragmentCursor *cursor,
    const FDMKV_Fragment *fragment);
bool fdm_kv_fragment_next(FDMKV_FragmentCursor *cursor, FDMKV_FragmentRun *run);

#ifdef __cplusplus
}
#endif

#endif

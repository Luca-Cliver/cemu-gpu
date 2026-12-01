#ifndef CEMU_FDM_KV_RECEIVE_H
#define CEMU_FDM_KV_RECEIVE_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"
#include "fdm_kv_fragment.h"

typedef enum FDMKV_ReceiveResult {
    FDM_KV_RECEIVE_ACCEPTED,
    FDM_KV_RECEIVE_READY,
    FDM_KV_RECEIVE_INVALID,
    FDM_KV_RECEIVE_BUSY,
} FDMKV_ReceiveResult;

void fdm_kv_receive_fail(FDMKV_Buffer_t *buffer);
bool fdm_kv_slot_publish(FDMKV_Buffer_t *buffer, uint32_t slot_index, uint64_t now_ns);
bool fdm_kv_slot_begin_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index);
bool fdm_kv_slot_pause_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index);
void fdm_kv_slot_fail(FDMKV_Buffer_t *buffer, uint32_t slot_index);

/* 调用方持有 binding 锁；一个槽仅承载一条命令，不按整包 ID 归组。 */
FDMKV_ReceiveResult fdm_kv_fragment_acquire(FDMKV_Buffer_t *buffer,
    uint32_t wire_bytes, uint32_t *slot_index, uint8_t **destination);
FDMKV_ReceiveResult fdm_kv_fragment_record(FDMKV_Buffer_t *buffer,
    uint32_t slot_index, uint32_t wire_bytes, uint64_t ready_ns,
    FDMKV_Fragment *fragment);
bool fdm_kv_received_append(const FDMKV_Buffer_t *buffer, const uint8_t *data,
                            uint32_t bytes, FDMKV_Fragment *fragment);
/* 复用 slot_publish/begin_unordered/pause_unordered；消费结束使用此回收入口。 */
bool fdm_kv_fragment_release(FDMKV_Buffer_t *buffer, uint32_t slot_index);

#endif

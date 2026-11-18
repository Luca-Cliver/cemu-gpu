#ifndef CEMU_FDM_KV_RECEIVE_H
#define CEMU_FDM_KV_RECEIVE_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"
#include "fdm_kv_ingress.h"
#include "fdm_kv_fragment.h"

typedef enum FDMKV_ReceiveResult {
    FDM_KV_RECEIVE_ACCEPTED,
    FDM_KV_RECEIVE_READY,
    FDM_KV_RECEIVE_INVALID,
    FDM_KV_RECEIVE_BUSY,
} FDMKV_ReceiveResult;

FDMKV_ReceiveResult fdm_kv_receive_check(const FDMKV_Buffer_t *buffer,
                                       uint64_t offset, uint64_t bytes);
FDMKV_ReceiveResult fdm_kv_receive_record(FDMKV_Buffer_t *buffer,
                                        uint64_t offset, uint64_t bytes,
                                        uint64_t ready_ns);
void fdm_kv_receive_fail(FDMKV_Buffer_t *buffer);
bool fdm_kv_receive_release(FDMKV_Buffer_t *buffer);

FDMKV_ReceiveResult fdm_kv_slot_acquire(FDMKV_Buffer_t *buffer,
                                     uint64_t transfer_id, uint64_t wire_bytes,
                                     uint64_t offset, uint64_t bytes,
                                     uint32_t *slot_index, uint8_t **destination);
FDMKV_ReceiveResult fdm_kv_slot_record(FDMKV_Buffer_t *buffer, uint32_t slot_index,
                                    uint64_t offset, uint64_t bytes, uint64_t ready_ns);
bool fdm_kv_slot_publish(FDMKV_Buffer_t *buffer, uint32_t slot_index, uint64_t now_ns);
bool fdm_kv_slot_begin(FDMKV_Buffer_t *buffer, uint32_t slot_index);
bool fdm_kv_slot_release(FDMKV_Buffer_t *buffer, uint32_t slot_index);
bool fdm_kv_slot_begin_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index);
bool fdm_kv_slot_pause_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index);
bool fdm_kv_slot_release_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index);
void fdm_kv_slot_fail(FDMKV_Buffer_t *buffer, uint32_t slot_index);

/* 调用方持有 binding 锁；一个槽仅承载一条命令，不按整包 ID 归组。 */
FDMKV_ReceiveResult fdm_kv_fragment_acquire(FDMKV_Buffer_t *buffer,
    uint32_t wire_bytes, uint32_t *slot_index, uint8_t **destination);
FDMKV_ReceiveResult fdm_kv_fragment_record(FDMKV_Buffer_t *buffer,
    uint32_t slot_index, uint32_t wire_bytes, uint64_t ready_ns,
    FDMKV_Fragment *fragment);
/* 复用 slot_publish/begin_unordered/pause_unordered；消费结束使用此回收入口。 */
bool fdm_kv_fragment_release(FDMKV_Buffer_t *buffer, uint32_t slot_index);

/* 同步完成一次 payload 读取；ready_ns 返回该片段的模型完成时间。 */
typedef bool (*FDMKV_PayloadRead)(void *opaque, const FDMKV_AdmissionCommand *command,
                                 uint8_t *destination, uint64_t *ready_ns);
FDMKV_ReceiveResult fdm_kv_ingress_receive(FDMKV_Ingress *ingress, FDMKV_Buffer_t *buffer,
    uint64_t transfer_id, FDMKV_PayloadRead read, void *opaque,
    FDMKV_AdmissionCommand *completed);

#endif

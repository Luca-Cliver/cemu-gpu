#include "qemu/osdep.h"
#include "qemu/bswap.h"
#include "fdm_kv_receive.h"
static bool bytes_zero(const uint8_t *data, uint64_t bytes)
{
    for (uint64_t index = 0; index < bytes; index++) {
        if (data[index]) {
            return false;
        }
    }
    return true;
}

void fdm_kv_receive_fail(FDMKV_Buffer_t *buffer)
{
    /* writer 不拥有当前 input 槽。逐槽清理由消费线程在接收端停用该槽后执行。 */
    __atomic_store_n(&buffer->failed, 1, __ATOMIC_RELAXED);
}

static bool slot_buffer_valid(const FDMKV_Buffer_t *buffer)
{
    return buffer && buffer->initialized &&
        buffer->version == CEMU_FDM_KV_BUFFER_VERSION && buffer->input_slots &&
        buffer->input_slots <= CEMU_FDM_KV_MAX_INPUT_SLOTS && buffer->slots &&
        !fdm_kv_buffer_failed(buffer);
}

void fdm_kv_slot_fail(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    if (buffer && buffer->slots && slot_index < buffer->input_slots) {
        FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
        slot->state = FDM_KV_SLOT_FAILED;
        slot->dma_active = 0;
        slot->receive->state = FDM_KV_RX_FAILED;
        __atomic_store_n(&buffer->failed, 1, __ATOMIC_RELAXED);
    }
}

FDMKV_ReceiveResult fdm_kv_fragment_acquire(FDMKV_Buffer_t *buffer,
    uint32_t wire_bytes, uint32_t *slot_index, uint8_t **destination)
{
    if (slot_index) {
        *slot_index = UINT32_MAX;
    }
    if (destination) {
        *destination = NULL;
    }
    if (!slot_buffer_valid(buffer) || !slot_index || !destination ||
        buffer->draining || buffer->sealed ||
        wire_bytes < CEMU_FDM_KV_FRAGMENT_HEADER_BYTES || wire_bytes % 512 ||
        wire_bytes > buffer->input_bytes) {
        return FDM_KV_RECEIVE_INVALID;
    }
    for (uint32_t index = 0; index < buffer->input_slots; index++) {
        FDMKV_InputSlot_t *slot = &buffer->slots[index];
        if (slot->state != FDM_KV_SLOT_EMPTY) {
            continue;
        }
        if (!slot->input || !slot->receive || slot->dma_active ||
            slot->receive->state != FDM_KV_RX_EMPTY || slot->receive->received_end) {
            return FDM_KV_RECEIVE_INVALID;
        }
        /* 不读取坐标、不分配内存；DMA 直接落在空闲 input，不经过中间副本。 */
        slot->wire_bytes = wire_bytes;
        slot->dma_offset = 0;
        slot->dma_bytes = wire_bytes;
        slot->dma_active = 1;
        slot->receive->state = FDM_KV_RX_RECEIVING;
        slot->state = FDM_KV_SLOT_RECEIVING;
        *slot_index = index;
        *destination = slot->input;
        return FDM_KV_RECEIVE_ACCEPTED;
    }
    return FDM_KV_RECEIVE_BUSY;
}

bool fdm_kv_received_append(const FDMKV_Buffer_t *buffer, const uint8_t *data,
                            uint32_t bytes, FDMKV_Fragment *fragment)
{
    if (!fdm_kv_fragment_decode(data, bytes, bytes, &buffer->identity,
                                &buffer->layout.geometry, fragment)) {
        return false;
    }
    size_t end = CEMU_FDM_KV_FRAGMENT_HEADER_BYTES + (size_t)fragment->payload_length;
    return end <= bytes && bytes_zero(data + end, bytes - end);
}

FDMKV_ReceiveResult fdm_kv_fragment_record(FDMKV_Buffer_t *buffer,
    uint32_t slot_index, uint32_t wire_bytes, uint64_t ready_ns,
    FDMKV_Fragment *fragment)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots || !fragment) {
        return FDM_KV_RECEIVE_INVALID;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    FDMKV_Fragment decoded = {0};
    bool drain = fdm_kv_fragment_is_drain(slot->input, wire_bytes, &buffer->identity);
    if (slot->state != FDM_KV_SLOT_RECEIVING || !slot->dma_active ||
        slot->dma_offset || slot->dma_bytes != wire_bytes || slot->wire_bytes != wire_bytes ||
        slot->receive->state != FDM_KV_RX_RECEIVING ||
        (!drain && !fdm_kv_received_append(buffer, slot->input, wire_bytes, &decoded))) {
        fdm_kv_slot_fail(buffer, slot_index);
        return FDM_KV_RECEIVE_INVALID;
    }
    slot->dma_active = 0;
    slot->receive->operation = drain ? FDM_KV_OP_DRAIN : FDM_KV_OP_APPEND;
    if (drain) {
        decoded.session_id = buffer->identity.session_id;
        decoded.generation = buffer->identity.generation;
    }
    slot->receive->received_end = wire_bytes;
    slot->receive->max_write_ready_ns = ready_ns;
    slot->receive->state = FDM_KV_RX_READY;
    slot->state = FDM_KV_SLOT_RECEIVED;
    *fragment = decoded;
    /* 一次 DMA 已覆盖整个命令；不扫描旧整包位图，也不提前推进 accepted。 */
    return FDM_KV_RECEIVE_READY;
}

bool fdm_kv_fragment_release(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots ||
        buffer->active_slot != slot_index) {
        return false;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_CONSUMING || slot->dma_active ||
        slot->receive->state != FDM_KV_RX_AGGREGATED) {
        return false;
    }
    FDMKV_ReceiveState_t *receive = slot->receive;
    /* 只重置定长控制信息；片段未使用整包接收位图，无需清零 input 或大位图。 */
    *receive = (FDMKV_ReceiveState_t){ .state = FDM_KV_RX_EMPTY };
    slot->wire_bytes = 0;
    slot->dma_offset = 0;
    slot->dma_bytes = 0;
    slot->state = FDM_KV_SLOT_EMPTY;
    buffer->active_slot = 0;
    buffer->input = buffer->slots[0].input;
    buffer->receive = buffer->slots[0].receive;
    return true;
}

bool fdm_kv_slot_publish(FDMKV_Buffer_t *buffer, uint32_t slot_index, uint64_t now_ns)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots) {
        return false;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_RECEIVED || slot->dma_active ||
        slot->receive->state != FDM_KV_RX_READY ||
        now_ns < slot->receive->max_write_ready_ns) {
        return false;
    }
    slot->state = FDM_KV_SLOT_READY;
    return true;
}

bool fdm_kv_slot_begin_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots) {
        return false;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_READY || slot->dma_active) {
        return false;
    }
    for (uint32_t index = 0; index < buffer->input_slots; index++) {
        if (buffer->slots[index].state == FDM_KV_SLOT_CONSUMING) {
            return false;
        }
    }
    slot->state = FDM_KV_SLOT_CONSUMING;
    buffer->active_slot = slot_index;
    buffer->input = slot->input + slot->dma_offset;
    buffer->receive = slot->receive;
    return true;
}

bool fdm_kv_slot_pause_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots ||
        buffer->active_slot != slot_index || buffer->slots[slot_index].dma_active ||
        buffer->slots[slot_index].state != FDM_KV_SLOT_CONSUMING ||
        buffer->slots[slot_index].receive->state != FDM_KV_RX_READY) {
        return false;
    }
    /* 分轮进度保留在本槽 receive 中，让出执行资格，不释放 input 或预留页。 */
    buffer->slots[slot_index].state = FDM_KV_SLOT_READY;
    buffer->active_slot = 0;
    buffer->input = buffer->slots[0].input;
    buffer->receive = buffer->slots[0].receive;
    return true;
}

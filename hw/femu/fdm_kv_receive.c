#include "qemu/osdep.h"
#include "qemu/bswap.h"
#include "fdm_kv_receive.h"
#include "fdm_kv_ingress.h"

static bool bitmap_matches(const FDMKV_ReceiveState_t *receive,
                           uint64_t offset, uint64_t bytes, bool received)
{
    uint64_t first = offset / CEMU_FDM_KV_RECEIVE_UNIT_BYTES;
    uint64_t count = bytes / CEMU_FDM_KV_RECEIVE_UNIT_BYTES;
    for (uint64_t unit = first; unit < first + count; unit++) {
        bool present = (receive->received_bitmap[unit / 8] >> (unit % 8)) & 1;
        if (present != received) {
            return false;
        }
    }
    return true;
}

FDMKV_ReceiveResult fdm_kv_receive_check(const FDMKV_Buffer_t *buffer,
                                       uint64_t offset, uint64_t bytes)
{
    if (!buffer || !buffer->initialized || !bytes ||
        offset % CEMU_FDM_KV_RECEIVE_UNIT_BYTES ||
        bytes % CEMU_FDM_KV_RECEIVE_UNIT_BYTES ||
        offset > buffer->input_bytes || bytes > buffer->input_bytes - offset) {
        return FDM_KV_RECEIVE_INVALID;
    }
    const FDMKV_ReceiveState_t *receive = buffer->receive;
    if (buffer->failed || buffer->draining || buffer->sealed ||
        (receive->state != FDM_KV_RX_EMPTY && receive->state != FDM_KV_RX_RECEIVING)) {
        return FDM_KV_RECEIVE_BUSY;
    }
    if (receive->header_valid &&
        (offset > receive->header.wire_bytes || bytes > receive->header.wire_bytes - offset)) {
        return FDM_KV_RECEIVE_INVALID;
    }
    if (!bitmap_matches(receive, offset, bytes, false)) {
        return FDM_KV_RECEIVE_BUSY;
    }
    return FDM_KV_RECEIVE_ACCEPTED;
}

static bool bytes_zero(const uint8_t *data, uint64_t bytes)
{
    for (uint64_t index = 0; index < bytes; index++) {
        if (data[index]) {
            return false;
        }
    }
    return true;
}

static bool receive_header(FDMKV_Buffer_t *buffer, bool ordered)
{
    FDMKV_AppendHeader_t wire;
    memcpy(&wire, buffer->input, sizeof(wire));
    FDMKV_AppendHeader_t header = {
        .magic = le32_to_cpu(wire.magic),
        .version = le32_to_cpu(wire.version),
        .header_bytes = le32_to_cpu(wire.header_bytes),
        .operation = le32_to_cpu(wire.operation),
        .session_id = le64_to_cpu(wire.session_id),
        .generation = le64_to_cpu(wire.generation),
        .request_id = le64_to_cpu(wire.request_id),
        .wire_bytes = le64_to_cpu(wire.wire_bytes),
        .payload_bytes = le64_to_cpu(wire.payload_bytes),
        .batch = le32_to_cpu(wire.batch),
        .layer = le32_to_cpu(wire.layer),
        .head_first = le32_to_cpu(wire.head_first),
        .head_count = le32_to_cpu(wire.head_count),
        .token_first = le64_to_cpu(wire.token_first),
        .token_count = le32_to_cpu(wire.token_count),
        .reserved = le32_to_cpu(wire.reserved),
    };
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    bool layer_packet = header.version == CEMU_FDM_KV_LAYER_PACKET_VERSION;
    uint32_t batches = layer_packet ? header.batch_count : 1;
    if (header.magic != CEMU_FDM_KV_PACKET_MAGIC ||
        (!layer_packet && header.version != CEMU_FDM_KV_PACKET_VERSION) ||
        header.header_bytes != CEMU_FDM_KV_PACKET_HEADER_BYTES ||
        (header.operation != FDM_KV_OP_APPEND && header.operation != FDM_KV_OP_DRAIN) ||
        (!layer_packet && header.reserved) ||
        header.session_id != buffer->identity.session_id ||
        header.generation != buffer->identity.generation ||
        !header.request_id ||
        (ordered && header.request_id != buffer->receive->next_request_id) ||
        header.request_id == UINT64_MAX ||
        !bytes_zero(buffer->input + sizeof(wire),
                    CEMU_FDM_KV_PACKET_HEADER_BYTES - sizeof(wire))) {
        return false;
    }
    if (header.operation == FDM_KV_OP_DRAIN) {
        if (header.wire_bytes != CEMU_FDM_KV_PACKET_HEADER_BYTES || header.payload_bytes ||
            header.batch || header.layer || header.head_first || header.head_count ||
            header.token_first || header.token_count || header.batch_count ||
            buffer->receive->received_end > header.wire_bytes) {
            return false;
        }
        buffer->receive->header = header;
        buffer->receive->header_valid = 1;
        return true;
    }
    if (header.batch >= geometry->batches || !batches ||
        batches > geometry->batches - header.batch || header.layer >= geometry->layers ||
        header.head_first >= geometry->heads || !header.head_count ||
        header.head_count > geometry->heads - header.head_first ||
        !header.token_count || (!layer_packet && header.token_count > buffer->append_max_tokens) ||
        header.token_first > geometry->max_tokens ||
        header.token_count > geometry->max_tokens - header.token_first) {
        return false;
    }
    uint64_t rows = (uint64_t)header.head_count * header.token_count;
    if (rows > UINT64_MAX / batches) {
        return false;
    }
    rows *= batches;
    uint64_t row_pair_bytes = 2ULL * buffer->row_bytes;
    if (!row_pair_bytes || rows > UINT64_MAX / row_pair_bytes ||
        header.payload_bytes != rows * row_pair_bytes ||
        header.payload_bytes > buffer->input_bytes - CEMU_FDM_KV_PACKET_HEADER_BYTES) {
        return false;
    }
    uint64_t packet_bytes = CEMU_FDM_KV_PACKET_HEADER_BYTES + header.payload_bytes;
    uint64_t padding = (512 - packet_bytes % 512) % 512;
    if (padding > buffer->input_bytes - packet_bytes ||
        header.wire_bytes != packet_bytes + padding ||
        buffer->receive->received_end > header.wire_bytes) {
        return false;
    }
    buffer->receive->header = header;
    buffer->receive->header_valid = 1;
    return true;
}

void fdm_kv_receive_fail(FDMKV_Buffer_t *buffer)
{
    buffer->receive->state = FDM_KV_RX_FAILED;
    buffer->failed = 1;
}

static bool receive_release(FDMKV_Buffer_t *buffer, bool ordered)
{
    if (!buffer || !buffer->initialized || buffer->failed ||
        buffer->receive->state != FDM_KV_RX_AGGREGATED ||
        (ordered && buffer->receive->next_request_id == UINT64_MAX)) {
        return false;
    }
    FDMKV_ReceiveState_t *receive = buffer->receive;
    memset(receive->received_bitmap, 0, receive->bitmap_bytes);
    memset(&receive->header, 0, sizeof(receive->header));
    receive->header_valid = 0;
    receive->max_write_ready_ns = 0;
    receive->received_units = 0;
    receive->received_end = 0;
    receive->aggregate_batch = 0;
    receive->aggregate_tokens = 0;
    if (ordered) {
        receive->next_request_id++;
    }
    receive->state = FDM_KV_RX_EMPTY;
    return true;
}

bool fdm_kv_receive_release(FDMKV_Buffer_t *buffer)
{
    return receive_release(buffer, true);
}

static FDMKV_ReceiveResult receive_record(FDMKV_Buffer_t *buffer,
                                         uint64_t offset, uint64_t bytes,
                                         uint64_t ready_ns, bool ordered)
{
    FDMKV_ReceiveResult result = fdm_kv_receive_check(buffer, offset, bytes);
    if (result != FDM_KV_RECEIVE_ACCEPTED) {
        return result;
    }
    FDMKV_ReceiveState_t *receive = buffer->receive;
    uint64_t first = offset / CEMU_FDM_KV_RECEIVE_UNIT_BYTES;
    uint64_t count = bytes / CEMU_FDM_KV_RECEIVE_UNIT_BYTES;
    for (uint64_t unit = first; unit < first + count; unit++) {
        receive->received_bitmap[unit / 8] |= 1U << (unit % 8);
    }
    receive->state = FDM_KV_RX_RECEIVING;
    receive->received_units += count;
    receive->received_end = MAX(receive->received_end, offset + bytes);
    receive->max_write_ready_ns = MAX(receive->max_write_ready_ns, ready_ns);
    if (!receive->header_valid &&
        bitmap_matches(receive, 0, CEMU_FDM_KV_PACKET_HEADER_BYTES, true) &&
        !receive_header(buffer, ordered)) {
        fdm_kv_receive_fail(buffer);
        return FDM_KV_RECEIVE_INVALID;
    }
    if (receive->header_valid &&
        receive->received_units == receive->header.wire_bytes / CEMU_FDM_KV_RECEIVE_UNIT_BYTES) {
        uint64_t payload_end = CEMU_FDM_KV_PACKET_HEADER_BYTES + receive->header.payload_bytes;
        if (!bytes_zero(buffer->input + payload_end, receive->header.wire_bytes - payload_end)) {
            fdm_kv_receive_fail(buffer);
            return FDM_KV_RECEIVE_INVALID;
        }
        receive->state = FDM_KV_RX_READY;
        return FDM_KV_RECEIVE_READY;
    }
    return FDM_KV_RECEIVE_ACCEPTED;
}

FDMKV_ReceiveResult fdm_kv_receive_record(FDMKV_Buffer_t *buffer,
                                        uint64_t offset, uint64_t bytes,
                                        uint64_t ready_ns)
{
    return receive_record(buffer, offset, bytes, ready_ns, true);
}

static bool slot_buffer_valid(const FDMKV_Buffer_t *buffer)
{
    return buffer && buffer->initialized &&
        buffer->version == CEMU_FDM_KV_BUFFER_VERSION && buffer->input_slots &&
        buffer->input_slots <= CEMU_FDM_KV_MAX_INPUT_SLOTS && buffer->slots &&
        buffer->received_heads && !buffer->failed;
}

static FDMKV_Buffer_t slot_view(const FDMKV_Buffer_t *buffer, uint32_t index)
{
    FDMKV_Buffer_t view = *buffer;
    view.input = buffer->slots[index].input;
    view.receive = buffer->slots[index].receive;
    return view;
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
        if (!slot->input || !slot->receive || slot->dma_active || slot->transfer_id ||
            slot->receive->state != FDM_KV_RX_EMPTY || slot->receive->header_valid ||
            slot->receive->received_units || slot->receive->received_end) {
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
        (!drain && !fdm_kv_fragment_decode(slot->input, wire_bytes, wire_bytes,
                               &buffer->identity, &buffer->layout.geometry, &decoded))) {
        fdm_kv_slot_fail(buffer, slot_index);
        return FDM_KV_RECEIVE_INVALID;
    }
    uint64_t end = CEMU_FDM_KV_FRAGMENT_HEADER_BYTES + decoded.payload_length;
    if (!bytes_zero(slot->input + end, wire_bytes - end)) {
        fdm_kv_slot_fail(buffer, slot_index);
        return FDM_KV_RECEIVE_INVALID;
    }
    slot->dma_active = 0;
    slot->receive->header.operation = drain ? FDM_KV_OP_DRAIN : FDM_KV_OP_APPEND;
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
    if (slot->state != FDM_KV_SLOT_CONSUMING || slot->dma_active || slot->transfer_id ||
        slot->receive->state != FDM_KV_RX_AGGREGATED) {
        return false;
    }
    FDMKV_ReceiveState_t *receive = slot->receive;
    /* 只重置定长控制信息；片段未使用整包接收位图，无需清零 input 或大位图。 */
    *receive = (FDMKV_ReceiveState_t) {
        .next_request_id = receive->next_request_id,
        .bitmap_bytes = receive->bitmap_bytes,
        .received_bitmap = receive->received_bitmap,
        .state = FDM_KV_RX_EMPTY,
    };
    slot->wire_bytes = 0;
    slot->dma_offset = 0;
    slot->dma_bytes = 0;
    slot->state = FDM_KV_SLOT_EMPTY;
    buffer->active_slot = 0;
    buffer->input = buffer->slots[0].input;
    buffer->receive = buffer->slots[0].receive;
    return true;
}

FDMKV_ReceiveResult fdm_kv_slot_acquire(FDMKV_Buffer_t *buffer,
                                     uint64_t transfer_id, uint64_t wire_bytes,
                                     uint64_t offset, uint64_t bytes,
                                     uint32_t *slot_index, uint8_t **destination)
{
    uint32_t chosen = UINT32_MAX;
    uint32_t empty = UINT32_MAX;
    bool admission_busy = false;

    if (!slot_buffer_valid(buffer) || !slot_index || !destination || !transfer_id ||
        !wire_bytes || wire_bytes % 512 || wire_bytes > UINT32_MAX ||
        wire_bytes > buffer->input_bytes || !bytes ||
        offset % CEMU_FDM_KV_RECEIVE_UNIT_BYTES ||
        bytes % CEMU_FDM_KV_RECEIVE_UNIT_BYTES ||
        offset > wire_bytes || bytes > wire_bytes - offset) {
        return FDM_KV_RECEIVE_INVALID;
    }
    if (buffer->draining || buffer->sealed) {
        return FDM_KV_RECEIVE_INVALID;
    }

    //选空闲槽位
    for (uint32_t index = 0; index < buffer->input_slots; index++) {
        FDMKV_InputSlot_t *slot = &buffer->slots[index];
        if (slot->state == FDM_KV_SLOT_EMPTY) {
            if (empty == UINT32_MAX) {
                empty = index;
            }
        } else {
            if (slot->transfer_id == transfer_id) {
                chosen = index;
            }
            admission_busy |= slot->state == FDM_KV_SLOT_RECEIVING ||
                              slot->state == FDM_KV_SLOT_RECEIVED;
            if (slot->receive->header_valid &&
                slot->receive->header.operation == FDM_KV_OP_DRAIN) {
                return FDM_KV_RECEIVE_INVALID;
            }
        }
    }
    if (chosen == UINT32_MAX) {
        if (transfer_id <= buffer->last_transfer_id ||
            buffer->next_receive_id == UINT64_MAX) {
            return FDM_KV_RECEIVE_INVALID;
        }
        if (admission_busy) {
            return FDM_KV_RECEIVE_INVALID;
        }
        if (empty == UINT32_MAX) {
            return FDM_KV_RECEIVE_BUSY;
        }
        chosen = empty;
        FDMKV_InputSlot_t *slot = &buffer->slots[chosen];
        slot->transfer_id = transfer_id;
        slot->wire_bytes = wire_bytes;
        slot->receive->next_request_id = buffer->next_receive_id;
        slot->state = FDM_KV_SLOT_RECEIVING;
        buffer->last_transfer_id = transfer_id;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[chosen];
    if (slot->wire_bytes != wire_bytes) {
        return FDM_KV_RECEIVE_INVALID;
    }
    if (slot->state != FDM_KV_SLOT_RECEIVING || slot->dma_active) {
        return FDM_KV_RECEIVE_BUSY;
    }

    FDMKV_Buffer_t view = slot_view(buffer, chosen);
    FDMKV_ReceiveResult result = fdm_kv_receive_check(&view, offset, bytes);
    if (result != FDM_KV_RECEIVE_ACCEPTED) {
        return result;
    }

    slot->dma_offset = offset;
    slot->dma_bytes = bytes;
    slot->dma_active = 1;
    *slot_index = chosen;
    *destination = slot->input + offset;
    return FDM_KV_RECEIVE_ACCEPTED;
}

static bool receive_prefix(FDMKV_Buffer_t *buffer, const FDMKV_AppendHeader_t *header)
{
    const FDMKV_Geometry_t *geometry = &buffer->layout.geometry;
    uint32_t batches = header->version == CEMU_FDM_KV_LAYER_PACKET_VERSION ?
                       header->batch_count : 1;
    if (header->operation == FDM_KV_OP_DRAIN) {
        return true;
    }
    for (uint32_t batch = header->batch; batch < header->batch + batches; batch++) {
        uint64_t first = ((uint64_t)batch * geometry->layers + header->layer) *
                         geometry->heads + header->head_first;
        for (uint32_t head = 0; head < header->head_count; head++) {
            if (buffer->received_heads[first + head] != header->token_first) {
                return false;
            }
        }
    }
    for (uint32_t batch = header->batch; batch < header->batch + batches; batch++) {
        uint64_t first = ((uint64_t)batch * geometry->layers + header->layer) *
                         geometry->heads + header->head_first;
        for (uint32_t head = 0; head < header->head_count; head++) {
            buffer->received_heads[first + head] = header->token_first + header->token_count;
        }
    }
    return true;
}

static FDMKV_ReceiveResult slot_record(FDMKV_Buffer_t *buffer, uint32_t slot_index,
    uint64_t offset, uint64_t bytes, uint64_t ready_ns, bool ordered)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots) {
        return FDM_KV_RECEIVE_INVALID;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_RECEIVING || !slot->dma_active ||
        slot->dma_offset != offset || slot->dma_bytes != bytes) {
        return FDM_KV_RECEIVE_INVALID;
    }
    slot->dma_active = 0;
    FDMKV_Buffer_t view = slot_view(buffer, slot_index);
    FDMKV_ReceiveResult result = receive_record(&view, offset, bytes, ready_ns, ordered);
    if ((result != FDM_KV_RECEIVE_ACCEPTED && result != FDM_KV_RECEIVE_READY) ||
        (slot->receive->header_valid && slot->receive->header.wire_bytes != slot->wire_bytes) ||
        (ordered && result == FDM_KV_RECEIVE_READY &&
         !receive_prefix(buffer, &slot->receive->header))) {
        fdm_kv_slot_fail(buffer, slot_index);
        return FDM_KV_RECEIVE_INVALID;
    }
    if (result == FDM_KV_RECEIVE_READY) {
        slot->state = FDM_KV_SLOT_RECEIVED;
        if (ordered) {
            buffer->next_receive_id++;
        }
    }
    return result;
}

FDMKV_ReceiveResult fdm_kv_slot_record(FDMKV_Buffer_t *buffer, uint32_t slot_index,
    uint64_t offset, uint64_t bytes, uint64_t ready_ns)
{
    return slot_record(buffer, slot_index, offset, bytes, ready_ns, true);
}

static FDMKV_ReceiveResult assigned_acquire(FDMKV_Buffer_t *buffer,
    const FDMKV_AdmissionCommand *command, uint32_t wire_bytes, uint8_t **destination)
{
    if (!slot_buffer_valid(buffer) || command->slot >= buffer->input_slots ||
        !command->transfer_id || buffer->draining || buffer->sealed ||
        !wire_bytes || wire_bytes > buffer->input_bytes || wire_bytes % 512 ||
        !command->bytes || command->offset % 512 || command->bytes % 512 ||
        command->offset > wire_bytes || command->bytes > wire_bytes - command->offset) {
        return FDM_KV_RECEIVE_INVALID;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[command->slot];
    if (slot->state == FDM_KV_SLOT_EMPTY) {
        /* 槽由准入索引独占分配；不能再依据到达编号或全局 next_receive_id 选槽。 */
        if (slot->dma_active || slot->receive->state != FDM_KV_RX_EMPTY ||
            slot->receive->received_units || slot->receive->header_valid) {
            return FDM_KV_RECEIVE_INVALID;
        }
        slot->transfer_id = command->transfer_id;
        slot->wire_bytes = wire_bytes;
        slot->state = FDM_KV_SLOT_RECEIVING;
    }
    if (slot->transfer_id != command->transfer_id || slot->wire_bytes != wire_bytes ||
        slot->state != FDM_KV_SLOT_RECEIVING || slot->dma_active) {
        return FDM_KV_RECEIVE_INVALID;
    }
    FDMKV_Buffer_t view = slot_view(buffer, command->slot);
    if (fdm_kv_receive_check(&view, command->offset, command->bytes) != FDM_KV_RECEIVE_ACCEPTED) {
        /* 已接收范围不能再次 DMA，避免在发现重复片段前覆盖有效输入。 */
        return FDM_KV_RECEIVE_INVALID;
    }
    slot->dma_offset = command->offset;
    slot->dma_bytes = command->bytes;
    slot->dma_active = 1;
    *destination = slot->input + command->offset;
    return FDM_KV_RECEIVE_ACCEPTED;
}

FDMKV_ReceiveResult fdm_kv_ingress_receive(FDMKV_Ingress *ingress, FDMKV_Buffer_t *buffer,
    uint64_t transfer_id, FDMKV_PayloadRead read, void *opaque,
    FDMKV_AdmissionCommand *completed)
{
    if (!completed) {
        return FDM_KV_RECEIVE_INVALID;
    }
    *completed = (FDMKV_AdmissionCommand){0};
    FDMKV_Admission *admission = fdm_kv_ingress_admission(ingress);
    FDMKV_AdmissionInfo info;
    if (!admission || !read || !slot_buffer_valid(buffer) ||
        fdm_kv_admission_stats(admission).failed ||
        !fdm_kv_admission_info(admission, transfer_id, &info)) {
        return FDM_KV_RECEIVE_INVALID;
    }
    if (info.slot == UINT32_MAX || info.descriptor_reading) {
        return FDM_KV_RECEIVE_BUSY;
    }
    if (info.slot >= buffer->input_slots) {
        fdm_kv_admission_fail(admission);
        buffer->failed = 1;
        return FDM_KV_RECEIVE_INVALID;
    }
    if (buffer->slots[info.slot].dma_active ||
        !fdm_kv_admission_pop(admission, transfer_id, completed)) {
        return FDM_KV_RECEIVE_BUSY;
    }
    uint8_t *destination;
    uint64_t ready_ns = 0;
    FDMKV_ReceiveResult result = assigned_acquire(buffer, completed, info.wire_bytes, &destination);
    if (result != FDM_KV_RECEIVE_ACCEPTED ||
        !read(opaque, completed, destination, &ready_ns)) {
        goto fail;
    }
    result = slot_record(buffer, completed->slot, completed->offset,
                          completed->bytes, ready_ns, false);
    if (result != FDM_KV_RECEIVE_ACCEPTED && result != FDM_KV_RECEIVE_READY) {
        goto fail;
    }
    FDMKV_ReceiveState_t *receive = buffer->slots[completed->slot].receive;
    if (receive->header_valid &&
        !fdm_kv_admission_match_header(admission, transfer_id, &receive->header)) {
        goto fail;
    }
    /* 这里只发布整包接收状态，不推进 received_heads／accepted，也不释放最终命令。 */
    if (result == FDM_KV_RECEIVE_READY && !fdm_kv_admission_close(admission, transfer_id)) {
        goto fail;
    }
    return result;
fail:
    fdm_kv_slot_fail(buffer, completed->slot);
    fdm_kv_admission_fail(admission);
    /* 调用者仍持有 completed.handle，必须以错误结束请求，不能在这里悄悄回收。 */
    return FDM_KV_RECEIVE_INVALID;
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

static bool slot_begin(FDMKV_Buffer_t *buffer, uint32_t slot_index, bool ordered)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots) {
        return false;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_READY || slot->dma_active ||
        (ordered && slot->receive->header.request_id != buffer->next_aggregate_id)) {
        return false;
    }
    for (uint32_t index = 0; index < buffer->input_slots; index++) {
        if (buffer->slots[index].state == FDM_KV_SLOT_CONSUMING) {
            return false;
        }
    }
    slot->state = FDM_KV_SLOT_CONSUMING;
    buffer->active_slot = slot_index;
    buffer->input = slot->input;
    buffer->receive = slot->receive;
    return true;
}

static bool slot_release(FDMKV_Buffer_t *buffer, uint32_t slot_index, bool ordered)
{
    if (!slot_buffer_valid(buffer) || slot_index >= buffer->input_slots) {
        return false;
    }
    FDMKV_InputSlot_t *slot = &buffer->slots[slot_index];
    if (slot->state != FDM_KV_SLOT_CONSUMING || slot->dma_active ||
        (ordered && slot->receive->header.request_id != buffer->next_aggregate_id)) {
        return false;
    }
    FDMKV_Buffer_t view = slot_view(buffer, slot_index);
    if (!receive_release(&view, ordered)) {
        return false;
    }
    slot->transfer_id = 0;
    slot->wire_bytes = 0;
    slot->dma_offset = 0;
    slot->dma_bytes = 0;
    slot->state = FDM_KV_SLOT_EMPTY;
    if (ordered) {
        buffer->next_aggregate_id++;
    }
    buffer->active_slot = 0;
    buffer->input = buffer->slots[0].input;
    buffer->receive = buffer->slots[0].receive;
    return true;
}

bool fdm_kv_slot_begin(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    return slot_begin(buffer, slot_index, true);
}

bool fdm_kv_slot_release(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    return slot_release(buffer, slot_index, true);
}

bool fdm_kv_slot_begin_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    return slot_begin(buffer, slot_index, false);
}

bool fdm_kv_slot_release_unordered(FDMKV_Buffer_t *buffer, uint32_t slot_index)
{
    return slot_release(buffer, slot_index, false);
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

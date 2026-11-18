#ifndef CEMU_FDM_KV_PROTOCOL_H
#define CEMU_FDM_KV_PROTOCOL_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"

static inline uint32_t fdm_kv_wire_u32(const void *wire, size_t offset)
{
    const uint8_t *bytes = (const uint8_t *)wire + offset;
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static inline uint64_t fdm_kv_wire_u64(const void *wire, size_t offset)
{
    return fdm_kv_wire_u32(wire, offset) |
           ((uint64_t)fdm_kv_wire_u32(wire, offset + 4) << 32);
}

static inline bool fdm_kv_io_config_decode(const void *wire, size_t bytes,
                                          uint32_t input_slots, uint64_t max_tokens,
                                          FDMKV_IoConfig_t *result)
{
    FDMKV_IoConfig_t config;
    if (!wire || !result || bytes != sizeof(config)) {
        return false;
    }
    config.completion_policy = fdm_kv_wire_u32(wire, 0);
    config.flags = fdm_kv_wire_u32(wire, 4);
    config.max_inflight_packets = fdm_kv_wire_u32(wire, 8);
    config.max_pending_commands = fdm_kv_wire_u32(wire, 12);
    config.rescue_slots = fdm_kv_wire_u32(wire, 16);
    config.descriptor_bytes = fdm_kv_wire_u32(wire, 20);
    config.reorder_window_tokens = fdm_kv_wire_u64(wire, 24);
    if ((config.completion_policy != FDM_KV_COMPLETE_RECEIVED &&
         config.completion_policy != FDM_KV_COMPLETE_CONSUMED) || config.flags ||
        config.rescue_slots != 1 || input_slots <= config.rescue_slots ||
        !config.max_inflight_packets ||
        config.max_pending_commands < config.max_inflight_packets ||
        config.descriptor_bytes != CEMU_FDM_KV_ADMISSION_BYTES ||
        !config.reorder_window_tokens || config.reorder_window_tokens > max_tokens) {
        return false;
    }
    *result = config;
    return true;
}

static inline bool fdm_kv_admission_decode(const void *wire, size_t bytes,
                                          const FDMKV_Identity_t *identity,
                                          const FDMKV_Geometry_t *geometry,
                                          uint64_t transfer_id, uint64_t packet_bytes,
                                          FDMKV_AdmissionDescriptor_t *result)
{
    FDMKV_AdmissionDescriptor_t descriptor;
    if (!wire || !identity || !geometry || !result || bytes != sizeof(descriptor)) {
        return false;
    }
    descriptor.magic = fdm_kv_wire_u32(wire, 0);
    descriptor.version = fdm_kv_wire_u32(wire, 4);
    descriptor.bytes = fdm_kv_wire_u32(wire, 8);
    descriptor.operation = fdm_kv_wire_u32(wire, 12);
    descriptor.session_id = fdm_kv_wire_u64(wire, 16);
    descriptor.generation = fdm_kv_wire_u64(wire, 24);
    descriptor.transfer_id = fdm_kv_wire_u64(wire, 32);
    descriptor.request_id = fdm_kv_wire_u64(wire, 40);
    descriptor.wire_bytes = fdm_kv_wire_u64(wire, 48);
    descriptor.token_first = fdm_kv_wire_u64(wire, 56);
    descriptor.batch = fdm_kv_wire_u32(wire, 64);
    descriptor.layer = fdm_kv_wire_u32(wire, 68);
    descriptor.head_first = fdm_kv_wire_u32(wire, 72);
    descriptor.head_count = fdm_kv_wire_u32(wire, 76);
    descriptor.token_count = fdm_kv_wire_u32(wire, 80);
    descriptor.batch_count = fdm_kv_wire_u32(wire, 84);
    descriptor.reserved = fdm_kv_wire_u64(wire, 88);
    if (descriptor.magic != CEMU_FDM_KV_ADMISSION_MAGIC ||
        descriptor.version != CEMU_FDM_KV_ADMISSION_VERSION ||
        descriptor.bytes != sizeof(descriptor) || descriptor.reserved ||
        descriptor.session_id != identity->session_id ||
        descriptor.generation != identity->generation || !transfer_id ||
        descriptor.transfer_id != transfer_id || !descriptor.request_id ||
        descriptor.request_id == UINT64_MAX ||
        descriptor.wire_bytes != packet_bytes || packet_bytes > UINT32_MAX ||
        packet_bytes < CEMU_FDM_KV_PACKET_HEADER_BYTES || packet_bytes % 512) {
        return false;
    }
    if (descriptor.operation == FDM_KV_OP_DRAIN) {
        if (packet_bytes != CEMU_FDM_KV_PACKET_HEADER_BYTES || descriptor.batch ||
            descriptor.layer || descriptor.head_first || descriptor.head_count ||
            descriptor.token_first || descriptor.token_count || descriptor.batch_count) {
            return false;
        }
        *result = descriptor;
        return true;
    }
    if (descriptor.operation != FDM_KV_OP_APPEND ||
        !descriptor.batch_count || descriptor.batch >= geometry->batches ||
        descriptor.batch_count > geometry->batches - descriptor.batch ||
        descriptor.layer >= geometry->layers || !descriptor.head_count ||
        descriptor.head_first >= geometry->heads ||
        descriptor.head_count > geometry->heads - descriptor.head_first ||
        !descriptor.token_count || descriptor.token_first >= geometry->max_tokens ||
        descriptor.token_count > geometry->max_tokens - descriptor.token_first) {
        return false;
    }
    uint64_t payload = 2;
    const uint32_t factors[] = { descriptor.batch_count, descriptor.head_count,
        descriptor.token_count, geometry->head_dim, geometry->element_bytes };
    for (size_t index = 0; index < sizeof(factors) / sizeof(factors[0]); index++) {
        if (!factors[index] || payload > (UINT32_MAX - CEMU_FDM_KV_PACKET_HEADER_BYTES) / factors[index]) {
            return false;
        }
        payload *= factors[index];
    }
    uint64_t expected = CEMU_FDM_KV_PACKET_HEADER_BYTES + payload;
    expected += (512 - expected % 512) % 512;
    if (expected != packet_bytes) {
        return false;
    }
    *result = descriptor;
    return true;
}

static inline bool fdm_kv_admission_matches_header(const FDMKV_AdmissionDescriptor_t *descriptor,
                                                  const FDMKV_AppendHeader_t *header)
{
    if (!descriptor || !header || header->magic != CEMU_FDM_KV_PACKET_MAGIC ||
        header->header_bytes != CEMU_FDM_KV_PACKET_HEADER_BYTES ||
        (header->operation == FDM_KV_OP_DRAIN && (header->payload_bytes || header->batch_count)) ||
        (header->version != CEMU_FDM_KV_PACKET_VERSION &&
         header->version != CEMU_FDM_KV_LAYER_PACKET_VERSION) ||
        (header->version == CEMU_FDM_KV_PACKET_VERSION && header->reserved)) {
        return false;
    }
    uint32_t batches = header->operation == FDM_KV_OP_DRAIN ? 0 :
        (header->version == CEMU_FDM_KV_LAYER_PACKET_VERSION ? header->batch_count : 1);
    return descriptor->operation == header->operation &&
        descriptor->session_id == header->session_id &&
        descriptor->generation == header->generation &&
        descriptor->request_id == header->request_id &&
        descriptor->wire_bytes == header->wire_bytes &&
        descriptor->batch == header->batch && descriptor->layer == header->layer &&
        descriptor->head_first == header->head_first &&
        descriptor->head_count == header->head_count &&
        descriptor->token_first == header->token_first &&
        descriptor->token_count == header->token_count && descriptor->batch_count == batches;
}

#endif

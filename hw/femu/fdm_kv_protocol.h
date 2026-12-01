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

#endif

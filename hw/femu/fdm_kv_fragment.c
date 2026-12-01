#include "fdm_kv_fragment.h"
#include "fdm_kv_protocol.h"
#include <string.h>

_Static_assert(sizeof(FDMKV_FragmentHeader) == 512, "fragment header size");
_Static_assert(offsetof(FDMKV_FragmentHeader, payload_offset) == 40, "fragment offset");
_Static_assert(offsetof(FDMKV_FragmentHeader, reserved) == 96, "fragment reserved");

static void put_u32(void *wire, size_t offset, uint32_t value)
{
    uint8_t *bytes = (uint8_t *)wire + offset;
    for (size_t index = 0; index < 4; index++) {
        bytes[index] = value >> (8 * index);
    }
}

static void put_u64(void *wire, size_t offset, uint64_t value)
{
    put_u32(wire, offset, value);
    put_u32(wire, offset + 4, value >> 32);
}

bool fdm_kv_fragment_is_drain(const void *header, uint32_t wire_bytes,
    const FDMKV_Identity_t *identity)
{
    if (!header || !identity || wire_bytes != CEMU_FDM_KV_FRAGMENT_HEADER_BYTES) {
        return false;
    }
    uint8_t expected[CEMU_FDM_KV_FRAGMENT_HEADER_BYTES] = {0};
    put_u32(expected, 0, CEMU_FDM_KV_FRAGMENT_MAGIC);
    put_u32(expected, 4, CEMU_FDM_KV_FRAGMENT_VERSION);
    put_u32(expected, 8, CEMU_FDM_KV_FRAGMENT_HEADER_BYTES);
    put_u32(expected, 12, FDM_KV_OP_DRAIN);
    put_u64(expected, 16, identity->session_id);
    put_u64(expected, 24, identity->generation);
    return !memcmp(header, expected, sizeof(expected));
}

static bool fragment_size(const FDMKV_Fragment *fragment, uint32_t *wire_bytes)
{
    if (!fragment || !fragment->batch_count || !fragment->head_count ||
        !fragment->token_count || !fragment->head_dim || !fragment->element_bytes ||
        (fragment->decode_rows ? (fragment->batch_count > CEMU_FDM_KV_DECODE_MAX_ROWS ||
                                  fragment->token_count != 1) :
         fragment->batch_count - 1 > UINT32_MAX - fragment->batch) ||
        fragment->head_count - 1 > UINT32_MAX - fragment->head_first ||
        fragment->token_count > UINT64_MAX - fragment->token_first) {
        return false;
    }
    uint64_t expected = 2;
    const uint32_t factors[] = {fragment->batch_count, fragment->head_count,
        fragment->token_count, fragment->head_dim, fragment->element_bytes};
    for (size_t index = 0; index < sizeof(factors) / sizeof(factors[0]); index++) {
        if (expected > UINT64_MAX / factors[index]) {
            return false;
        }
        expected *= factors[index];
    }
    uint64_t vector_bytes = (uint64_t)fragment->head_dim * fragment->element_bytes;
    if (fragment->payload_bytes != expected || !fragment->payload_length ||
        fragment->payload_offset >= expected ||
        fragment->payload_length > expected - fragment->payload_offset ||
        fragment->payload_offset % vector_bytes || fragment->payload_length % vector_bytes ||
        fragment->payload_length > UINT32_MAX - 1023U) {
        return false;
    }
    *wire_bytes = (fragment->payload_length + 512U + 511U) & ~UINT64_C(511);
    return true;
}

bool fdm_kv_fragment_plan(uint64_t payload_bytes, uint64_t offset,
    uint32_t max_command_bytes, uint32_t controller_page_bytes,
    FDMKV_FragmentRange *range)
{
    if (!range || controller_page_bytes < 4096 ||
        (controller_page_bytes & (controller_page_bytes - 1)) ||
        offset >= payload_bytes || offset % controller_page_bytes) {
        return false;
    }
    uint32_t limit = max_command_bytes & ~511U;
    if (limit <= CEMU_FDM_KV_FRAGMENT_HEADER_BYTES) {
        return false;
    }
    uint32_t capacity = limit - CEMU_FDM_KV_FRAGMENT_HEADER_BYTES;
    uint64_t remaining = payload_bytes - offset;
    uint32_t length = remaining <= capacity ? (uint32_t)remaining :
        capacity / controller_page_bytes * controller_page_bytes;
    if (!length) {
        return false;
    }
    *range = (FDMKV_FragmentRange){offset, length, (length + 1023U) & ~511U};
    return true;
}

bool fdm_kv_fragment_encode(const FDMKV_Fragment *fragment, void *header,
    size_t header_capacity, uint32_t *wire_bytes)
{
    uint32_t bytes;
    if (!header || !wire_bytes || header_capacity < CEMU_FDM_KV_FRAGMENT_HEADER_BYTES ||
        !fragment_size(fragment, &bytes)) {
        return false;
    }
    memset(header, 0, CEMU_FDM_KV_FRAGMENT_HEADER_BYTES);
    put_u32(header, 0, CEMU_FDM_KV_FRAGMENT_MAGIC);
    put_u32(header, 4, fragment->decode_rows ? CEMU_FDM_KV_FRAGMENT_ROWS_VERSION :
                                              CEMU_FDM_KV_FRAGMENT_VERSION);
    put_u32(header, 8, CEMU_FDM_KV_FRAGMENT_HEADER_BYTES);
    put_u32(header, 12, FDM_KV_OP_APPEND);
    put_u64(header, 16, fragment->session_id);
    put_u64(header, 24, fragment->generation);
    put_u64(header, 32, fragment->payload_bytes);
    put_u64(header, 40, fragment->payload_offset);
    put_u64(header, 48, fragment->payload_length);
    put_u64(header, 56, fragment->token_first);
    put_u32(header, 64, fragment->batch);
    put_u32(header, 68, fragment->layer);
    put_u32(header, 72, fragment->head_first);
    put_u32(header, 76, fragment->head_count);
    put_u32(header, 80, fragment->token_count);
    put_u32(header, 84, fragment->batch_count);
    put_u32(header, 88, fragment->head_dim);
    put_u32(header, 92, fragment->element_bytes);
    if (fragment->decode_rows) {
        memcpy((uint8_t *)header + 96, fragment->decode_rows, fragment->batch_count * 8);
    }
    *wire_bytes = bytes;
    return true;
}

bool fdm_kv_fragment_decode(const void *header, size_t header_available,
    uint32_t wire_bytes, const FDMKV_Identity_t *identity,
    const FDMKV_Geometry_t *geometry, FDMKV_Fragment *fragment)
{
    if (!header || !identity || !geometry || !fragment || header_available < 512 ||
        fdm_kv_wire_u32(header, 0) != CEMU_FDM_KV_FRAGMENT_MAGIC ||
        fdm_kv_wire_u32(header, 8) != CEMU_FDM_KV_FRAGMENT_HEADER_BYTES ||
        fdm_kv_wire_u32(header, 12) != FDM_KV_OP_APPEND) {
        return false;
    }
    uint32_t version = fdm_kv_wire_u32(header, 4);
    uint32_t rows = version == CEMU_FDM_KV_FRAGMENT_ROWS_VERSION ? fdm_kv_wire_u32(header, 84) : 0;
    if (version != CEMU_FDM_KV_FRAGMENT_VERSION &&
        (version != CEMU_FDM_KV_FRAGMENT_ROWS_VERSION || !rows || rows > CEMU_FDM_KV_DECODE_MAX_ROWS)) {
        return false;
    }
    for (size_t offset = 96 + rows * 8; offset < 512; offset++) {
        if (((const uint8_t *)header)[offset]) {
            return false;
        }
    }
    FDMKV_Fragment decoded = {
        .session_id = fdm_kv_wire_u64(header, 16),
        .generation = fdm_kv_wire_u64(header, 24),
        .payload_bytes = fdm_kv_wire_u64(header, 32),
        .payload_offset = fdm_kv_wire_u64(header, 40),
        .payload_length = fdm_kv_wire_u64(header, 48),
        .token_first = fdm_kv_wire_u64(header, 56),
        .batch = fdm_kv_wire_u32(header, 64),
        .layer = fdm_kv_wire_u32(header, 68),
        .head_first = fdm_kv_wire_u32(header, 72),
        .head_count = fdm_kv_wire_u32(header, 76),
        .token_count = fdm_kv_wire_u32(header, 80),
        .batch_count = fdm_kv_wire_u32(header, 84),
        .head_dim = fdm_kv_wire_u32(header, 88),
        .element_bytes = fdm_kv_wire_u32(header, 92),
        .decode_rows = rows ? (const uint8_t *)header + 96 : NULL,
    };
    uint32_t expected;
    if (!fragment_size(&decoded, &expected) || expected != wire_bytes ||
        decoded.session_id != identity->session_id || decoded.generation != identity->generation ||
        decoded.head_dim != geometry->head_dim || decoded.element_bytes != geometry->element_bytes ||
        decoded.batch >= geometry->batches || decoded.batch_count > geometry->batches - (rows ? 0 : decoded.batch) ||
        decoded.layer >= geometry->layers || decoded.head_first >= geometry->heads ||
        decoded.head_count > geometry->heads - decoded.head_first ||
        decoded.token_first >= geometry->max_tokens ||
        decoded.token_count > geometry->max_tokens - decoded.token_first) {
        return false;
    }
    for (uint32_t row = 0; row < rows; row++) {
        uint32_t slot = fdm_kv_wire_u32(decoded.decode_rows, row * 8);
        uint32_t token = fdm_kv_wire_u32(decoded.decode_rows, row * 8 + 4);
        if (slot >= geometry->batches || token >= geometry->max_tokens ||
            (!row && (slot != decoded.batch || token != decoded.token_first))) {
            return false;
        }
        for (uint32_t prev = 0; prev < row; prev++) {
            if (fdm_kv_wire_u32(decoded.decode_rows, prev * 8) == slot) {
                return false;
            }
        }
    }
    *fragment = decoded;
    return true;
}

bool fdm_kv_fragment_cursor_init(FDMKV_FragmentCursor *cursor,
    const FDMKV_Fragment *fragment)
{
    uint32_t ignored;
    if (!cursor || !fragment_size(fragment, &ignored)) {
        return false;
    }
    *cursor = (FDMKV_FragmentCursor){
        .fragment = *fragment,
        .next = fragment->payload_offset,
        .end = fragment->payload_offset + fragment->payload_length,
        .vector_bytes = (uint64_t)fragment->head_dim * fragment->element_bytes,
        .kind_bytes = fragment->payload_bytes / 2,
    };
    return true;
}

bool fdm_kv_fragment_next(FDMKV_FragmentCursor *cursor, FDMKV_FragmentRun *run)
{
    if (!cursor || !run || cursor->next >= cursor->end) {
        return false;
    }
    const FDMKV_Fragment *fragment = &cursor->fragment;
    bool value = cursor->next >= cursor->kind_bytes;
    uint64_t vector = (cursor->next - (value ? cursor->kind_bytes : 0)) / cursor->vector_bytes;
    uint32_t token = vector % fragment->token_count;
    uint64_t stream = vector / fragment->token_count;
    uint32_t row = stream / fragment->head_count;
    uint64_t remaining = (cursor->end - cursor->next) / cursor->vector_bytes;
    uint32_t count = fragment->token_count - token;
    if (remaining < count) {
        count = remaining;
    }
    *run = (FDMKV_FragmentRun){
        .kind = value ? FDM_KV_TOKEN_V : FDM_KV_TOKEN_K,
        .batch = fragment->decode_rows ? fdm_kv_wire_u32(fragment->decode_rows, row * 8) :
                                        fragment->batch + row,
        .layer = fragment->layer,
        .head = fragment->head_first + stream % fragment->head_count,
        .token_first = fragment->decode_rows ? fdm_kv_wire_u32(fragment->decode_rows, row * 8 + 4) :
                                              fragment->token_first + token,
        .token_count = count,
        .payload_offset = cursor->next,
        .payload_length = (uint64_t)count * cursor->vector_bytes,
    };
    cursor->next += run->payload_length;
    return true;
}

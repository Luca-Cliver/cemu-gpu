#include "fdm_kv_fragment.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef CEMU_FRAGMENT_UAPI_HEADER
#include CEMU_FRAGMENT_UAPI_HEADER
_Static_assert(sizeof(struct cemu_fdm_fragment_header) == sizeof(FDMKV_FragmentHeader), "UAPI size");
#define CHECK_ABI(member) _Static_assert(offsetof(struct cemu_fdm_fragment_header, member) == \
    offsetof(FDMKV_FragmentHeader, member), "UAPI offset: " #member)
CHECK_ABI(magic);
CHECK_ABI(version);
CHECK_ABI(header_bytes);
CHECK_ABI(operation);
CHECK_ABI(session_id);
CHECK_ABI(generation);
CHECK_ABI(payload_bytes);
CHECK_ABI(payload_offset);
CHECK_ABI(payload_length);
CHECK_ABI(token_first);
CHECK_ABI(batch);
CHECK_ABI(layer);
CHECK_ABI(head_first);
CHECK_ABI(head_count);
CHECK_ABI(token_count);
CHECK_ABI(batch_count);
CHECK_ABI(head_dim);
CHECK_ABI(element_bytes);
CHECK_ABI(reserved);
#endif

#define CHECK(expression) do { \
    if (!(expression)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static const FDMKV_Identity_t identity = {.session_id = 17, .generation = 29};
static const FDMKV_Geometry_t geometry = {
    .batches = 8, .layers = 40, .heads = 40, .head_dim = 128,
    .max_tokens = 1041, .element_bytes = 2,
};

static FDMKV_Fragment example(void)
{
    return (FDMKV_Fragment){
        .session_id = 17, .generation = 29,
        .payload_bytes = 2 * 2 * 3 * 17 * 256,
        .payload_length = 2 * 2 * 3 * 17 * 256,
        .token_first = 1024, .batch = 2, .layer = 39, .head_first = 5,
        .head_count = 3, .token_count = 17, .batch_count = 2,
        .head_dim = 128, .element_bytes = 2,
    };
}

static void check_runs(const FDMKV_Fragment *fragment)
{
    FDMKV_FragmentCursor cursor;
    FDMKV_FragmentRun run;
    CHECK(fdm_kv_fragment_cursor_init(&cursor, fragment));
    uint64_t next = fragment->payload_offset;
    uint64_t vector_bytes = (uint64_t)fragment->head_dim * fragment->element_bytes;
    while (fdm_kv_fragment_next(&cursor, &run)) {
        CHECK(run.payload_offset == next);
        CHECK(run.token_count && run.payload_length == run.token_count * vector_bytes);
        CHECK(run.token_first >= fragment->token_first);
        CHECK(run.token_first + run.token_count <= fragment->token_first + fragment->token_count);
        CHECK(run.layer == fragment->layer);
        for (uint32_t token = 0; token < run.token_count; token++) {
            /* 独立正向布局公式，验证反解没有串 batch/head/K/V。 */
            uint64_t vector = ((uint64_t)(run.batch - fragment->batch) * fragment->head_count +
                run.head - fragment->head_first) * fragment->token_count +
                run.token_first - fragment->token_first + token;
            uint64_t expected = vector * vector_bytes;
            CHECK(run.kind == FDM_KV_TOKEN_K || run.kind == FDM_KV_TOKEN_V);
            if (run.kind == FDM_KV_TOKEN_V) {
                expected += fragment->payload_bytes / 2;
            }
            CHECK(expected == next + token * vector_bytes);
        }
        next += run.payload_length;
    }
    CHECK(next == fragment->payload_offset + fragment->payload_length);
    CHECK(!fdm_kv_fragment_next(&cursor, &run));
}

static void test_ranges(void)
{
    FDMKV_Fragment fragment = example();
    uint8_t wire[513];
    uint32_t wire_bytes;
    uint64_t vectors = fragment.payload_bytes / 256;
    for (uint64_t first = 0; first < vectors; first++) {
        for (uint64_t count = 1; count <= vectors - first; count++) {
            fragment.payload_offset = first * 256;
            fragment.payload_length = count * 256;
            memset(wire, 0xa5, sizeof(wire));
            CHECK(fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
            CHECK(wire[512] == 0xa5);
            CHECK(wire_bytes % 512 == 0 && wire_bytes >= fragment.payload_length + 512);
            FDMKV_Fragment decoded;
            CHECK(fdm_kv_fragment_decode(wire, 512, wire_bytes, &identity, &geometry, &decoded));
            CHECK(decoded.payload_offset == fragment.payload_offset);
            CHECK(decoded.payload_length == fragment.payload_length);
            check_runs(&decoded);
        }
    }
}

static void test_invalid(void)
{
    FDMKV_Fragment fragment = example(), decoded;
    uint8_t wire[512];
    uint32_t wire_bytes;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 511, &wire_bytes));
    CHECK(fdm_kv_fragment_encode(&fragment, wire, sizeof(wire), &wire_bytes));
    CHECK(!fdm_kv_fragment_decode(wire, 511, wire_bytes, &identity, &geometry, &decoded));
    CHECK(!fdm_kv_fragment_decode(wire, 512, wire_bytes + 512, &identity, &geometry, &decoded));
    uint8_t unaligned[513];
    memcpy(unaligned + 1, wire, 512);
    CHECK(fdm_kv_fragment_decode(unaligned + 1, 512, wire_bytes, &identity, &geometry, &decoded));
    /* 每个固定/身份/范围/尺寸字段损坏，以及非零保留字段，必须拒绝。 */
    const size_t offsets[] = {0, 4, 8, 12, 16, 24, 32, 40, 48, 56, 68, 88, 92, 96, 511};
    for (size_t index = 0; index < sizeof(offsets) / sizeof(offsets[0]); index++) {
        wire[offsets[index]] ^= 0x80;
        memset(&decoded, 0xa5, sizeof(decoded));
        CHECK(!fdm_kv_fragment_decode(wire, 512, wire_bytes, &identity, &geometry, &decoded));
        const uint8_t *output = (const uint8_t *)&decoded;
        for (size_t byte = 0; byte < sizeof(decoded); byte++) {
            CHECK(output[byte] == 0xa5);
        }
        wire[offsets[index]] ^= 0x80;
    }
    fragment.payload_length--;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    fragment = example();
    fragment.payload_offset = 1;
    fragment.payload_length -= 256;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    fragment = example();
    fragment.batch = UINT32_MAX;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    fragment = example();
    fragment.token_first = UINT64_MAX;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    fragment = example();
    fragment.head_dim = fragment.element_bytes = UINT32_MAX;
    CHECK(!fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    fragment = example();
    fragment.batch = geometry.batches;
    CHECK(fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    CHECK(!fdm_kv_fragment_decode(wire, 512, wire_bytes, &identity, &geometry, &decoded));
    fragment = example();
    fragment.head_first = geometry.heads;
    CHECK(fdm_kv_fragment_encode(&fragment, wire, 512, &wire_bytes));
    CHECK(!fdm_kv_fragment_decode(wire, 512, wire_bytes, &identity, &geometry, &decoded));
}

static void test_planner(void)
{
    FDMKV_FragmentRange range;
    CHECK(!fdm_kv_fragment_plan(4096, 0, 512, 4096, &range));
    CHECK(!fdm_kv_fragment_plan(8192, 0, 4096, 4096, &range));
    CHECK(!fdm_kv_fragment_plan(8192, 512, 8192, 4096, &range));
    CHECK(!fdm_kv_fragment_plan(8192, 0, 8192, 6000, &range));
    CHECK(!fdm_kv_fragment_plan(8192, 8192, 8192, 4096, &range));
    CHECK(fdm_kv_fragment_plan(UINT64_MAX, 0, UINT32_MAX, 4096, &range));
    CHECK(range.payload_length && range.wire_bytes <= UINT32_MAX - 511U);
    const uint64_t sizes[] = {256, 512, 4096, 4097, 20480, 167772160};
    const uint32_t limits[] = {4608, 8192, 131072, 1310720};
    for (size_t size = 0; size < sizeof(sizes) / sizeof(sizes[0]); size++) {
        for (size_t limit = 0; limit < sizeof(limits) / sizeof(limits[0]); limit++) {
            uint64_t offset = 0;
            while (offset < sizes[size]) {
                CHECK(fdm_kv_fragment_plan(sizes[size], offset, limits[limit], 4096, &range));
                CHECK(range.payload_offset == offset && range.payload_length);
                CHECK(range.wire_bytes <= limits[limit] && range.wire_bytes % 512 == 0);
                CHECK(range.wire_bytes >= range.payload_length + 512);
                CHECK(range.wire_bytes - range.payload_length - 512 < 512);
                offset += range.payload_length;
                CHECK(offset == sizes[size] || range.payload_length % 4096 == 0);
            }
            CHECK(offset == sizes[size]);
        }
    }
}

static void test_other_geometry(void)
{
    FDMKV_Fragment fragment = example();
    fragment.head_dim = 80;
    fragment.element_bytes = 4;
    fragment.payload_bytes = 2 * 2 * 3 * 17 * 320;
    fragment.payload_length = fragment.payload_bytes;
    check_runs(&fragment);
    fragment.payload_length = 4096;
    FDMKV_FragmentCursor cursor;
    CHECK(!fdm_kv_fragment_cursor_init(&cursor, &fragment));
}

int main(void)
{
    /* 后半 K 和前半 V 落在不同 slot/位置，且包的首行是最后一个槽。 */
    uint8_t rows[16] = {7,0,0,0,9,0,0,0, 2,0,0,0,3,0,0,0};
    FDMKV_Fragment fragment = example(), decoded;
    fragment.batch = 7;
    fragment.token_first = 9;
    fragment.token_count = 1;
    fragment.decode_rows = rows;
    fragment.payload_bytes = 12 * 256;
    fragment.payload_length = 6 * 256;
    fragment.payload_offset = 3 * 256;
    uint32_t bytes;
    uint8_t wire[512];
    CHECK(fdm_kv_fragment_encode(&fragment, wire, sizeof(wire), &bytes));
    CHECK(fdm_kv_fragment_decode(wire, sizeof(wire), bytes, &identity, &geometry, &decoded));
    FDMKV_FragmentCursor cursor;
    FDMKV_FragmentRun run;
    CHECK(fdm_kv_fragment_cursor_init(&cursor, &decoded));
    for (unsigned index = 0; index < 6; index++) {
        CHECK(fdm_kv_fragment_next(&cursor, &run));
        CHECK(run.batch == (index < 3 ? 2 : 7) && run.token_first == (index < 3 ? 3 : 9));
        CHECK(run.kind == (index < 3 ? FDM_KV_TOKEN_K : FDM_KV_TOKEN_V));
        CHECK(run.head == 5 + index % 3 && run.token_count == 1);
    }
    CHECK(!fdm_kv_fragment_next(&cursor, &run));
    wire[104] = 7;
    CHECK(!fdm_kv_fragment_decode(wire, sizeof(wire), bytes, &identity, &geometry, &decoded));
    test_ranges();
    test_invalid();
    test_planner();
    test_other_geometry();
    puts("PASS: fragment header, byte-range planning, complete-vector coordinates; no device DMA exercised");
    return 0;
}

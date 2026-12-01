#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/cemu_fdm_fragment.h>
#include "fdm_kv_fragment.h"

#define CONFIG_NVME_CEMU 1
#define NVME_CTRL_PAGE_SIZE 4096
#define NVME_MAX_NR_ALLOCATIONS 5
#define GFP_ATOMIC 0
#define BLK_STS_OK 0
#define BLK_STS_RESOURCE 1
#define BLK_STS_IOERR 2
#define BLK_STS_NOSPC 4
#define cpu_to_le16(value) htole16(value)
struct fdm_ssd_extent { u64 start, sectors, next; };
#define atomic64_read(ptr) (*(ptr))
#define atomic64_try_cmpxchg(ptr, expected, desired) \
    __atomic_compare_exchange_n(ptr, expected, desired, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)
#define BUILD_BUG_ON(expression) _Static_assert(!(expression), #expression)
#define DIV_ROUND_UP(value, divisor) (((value) + (divisor) - 1) / (divisor))
#define min_t(type, left, right) ((type)(left) < (type)(right) ? (type)(left) : (type)(right))
#define unlikely(expression) (expression)
#define DO_ONCE(...) false
#define WARN(...) ((void)0)
#define WARN_ON_ONCE(expression) assert(!(expression))
#define PAGE_SIZE 4096
#define SECTOR_SHIFT 9
#define GFP_NOIO 0
#define REQ_NOWAIT 1U
#define BLK_STS_AGAIN 3
#define ERR_PTR(error) ((void *)(intptr_t)(error))
#define ALIGN_DOWN(value, alignment) ((value) & ~((alignment) - 1))
#define min(left, right) ((left) < (right) ? (left) : (right))

typedef uint64_t dma_addr_t;
typedef int blk_status_t;

struct dma_pool { unsigned bytes; };
struct scatterlist { uint64_t address; unsigned length; struct scatterlist *next; };
struct sg_table { struct scatterlist *sgl; unsigned nents; };
struct nvme_rw_command {
    uint8_t opcode, flags;
    uint16_t cid;
    uint32_t nsid, cdw2[2];
    uint64_t metadata;
    struct { uint64_t prp1, prp2; } dptr;
    uint64_t slba;
    uint32_t length, reserved[3];
};
struct nvme_command {
    union { struct nvme_rw_command rw, common; };
};
struct nvme_iod {
    struct nvme_command cmd;
    int nr_allocations;
    unsigned dma_len;
    dma_addr_t first_dma, fragment_dma;
    void *fragment_page;
    struct sg_table sgt;
    union { __le64 *prp_list; void *sg_list; } list[NVME_MAX_NR_ALLOCATIONS];
};
struct page { uint64_t address; };
struct bio_vec { struct page *bv_page; unsigned bv_len, bv_offset; };
struct bvec_iter { unsigned bi_size, bi_idx; uint64_t bi_sector; };
struct queue_limits {
    unsigned logical_block_size, max_segments, max_segment_size;
    unsigned long seg_boundary_mask, virt_boundary_mask;
};
struct bio_set { unsigned unused; };
struct bio {
    struct bio *bi_next;
    struct {
        const struct cemu_fdm_fragment_io *fragment;
        u64 ssd_lba;
    } bi_cemu;
    struct bvec_iter bi_iter;
    struct bio_vec *vectors;
    unsigned vector_count, bi_opf, bi_status, ended;
};
struct request_queue { unsigned max_hw_sectors, logical_block_size; };
struct request {
    struct bio *bio;
    struct nvme_iod *iod;
    struct request_queue *q;
    unsigned bytes;
    uint64_t sector;
    bool integrity;
};
struct nvme_dev {
    struct dma_pool *prp_page_pool, *prp_small_pool;
    void *dev, *iod_mempool;
};

#define blk_mq_rq_to_pdu(request) ((request)->iod)
#define blk_rq_payload_bytes(request) ((request)->bytes)
#define blk_rq_bytes(request) ((request)->bytes)
#define blk_rq_pos(request) ((request)->sector)
#define blk_integrity_rq(request) ((request)->integrity)
#define queue_max_hw_sectors(queue) ((queue)->max_hw_sectors)
#define queue_logical_block_size(queue) ((queue)->logical_block_size)
#define sg_dma_len(segment) ((segment)->length)
#define sg_dma_address(segment) ((segment)->address)
#define sg_next(segment) ((segment)->next)
#define rq_dma_dir(request) 0
#define page_to_phys(page) ((page)->address)
#define bio_for_each_bvec(vector, bio, iter) \
    for ((iter).bi_idx = 0; (iter).bi_idx < (bio)->vector_count && \
         ((vector) = (bio)->vectors[(iter).bi_idx], true); (iter).bi_idx++)

static void bio_endio(struct bio *bio) { bio->ended++; }
static void bio_clear_polled(struct bio *bio) { (void)bio; }
static struct bio *bio_split(struct bio *bio, unsigned sectors, int flags, struct bio_set *set)
{
    (void)flags; (void)set;
    assert(sectors && sectors * 512 < bio->bi_iter.bi_size);
    struct bio *split = malloc(sizeof(*split));
    assert(split);
    *split = *bio;
    split->bi_iter.bi_size = sectors * 512;
    bio->bi_iter.bi_size -= sectors * 512;
    bio->bi_iter.bi_sector += sectors;
    return split;
}

struct Allocation { void *pointer; uint64_t dma; unsigned bytes; bool active; };
static struct Allocation allocations[32];
static unsigned allocation_calls, active_allocations, fail_at, unmaps;

static void *dma_pool_alloc(struct dma_pool *pool, int flags, dma_addr_t *dma)
{
    (void)flags;
    unsigned index = allocation_calls++;
    assert(index < 32);
    if (allocation_calls == fail_at)
        return NULL;
    struct Allocation *allocation = &allocations[index];
    allocation->pointer = calloc(1, pool->bytes);
    assert(allocation->pointer);
    allocation->bytes = pool->bytes;
    allocation->dma = UINT64_C(0x10000000) + index * 4096;
    allocation->active = true;
    *dma = allocation->dma;
    active_allocations++;
    return allocation->pointer;
}

static void dma_pool_free(struct dma_pool *pool, void *pointer, dma_addr_t dma)
{
    for (unsigned index = 0; index < allocation_calls; index++) {
        struct Allocation *allocation = &allocations[index];
        if (allocation->dma == dma && allocation->pointer == pointer) {
            assert(allocation->active && allocation->bytes == pool->bytes);
            allocation->active = false;
            active_allocations--;
            free(pointer);
            return;
        }
    }
    assert(false);
}

static __le64 *dma_list(uint64_t dma)
{
    for (unsigned index = 0; index < allocation_calls; index++) {
        struct Allocation *allocation = &allocations[index];
        if (allocation->active && allocation->dma == dma)
            return allocation->pointer;
    }
    assert(false);
    return NULL;
}

static void dma_unmap_page(void *device, dma_addr_t address, unsigned bytes, int direction)
{
    (void)device; (void)address; (void)bytes; (void)direction;
    unmaps++;
}

static void dma_unmap_sgtable(void *device, struct sg_table *table, int direction, int flags)
{
    (void)device; (void)table; (void)direction; (void)flags;
    unmaps++;
}

static void mempool_free(void *address, void *pool)
{
    (void)pool;
    free(address);
}

/* 从当前 pci.c 提取生产函数；仅 DMA 分配/映射外设接口用上述桩替代。 */
#include "nvme_fragment_under_test.inc"
#include "blk_fragment_under_test.inc"
_Static_assert(sizeof(struct nvme_memory_rw_cmd) == 64, "NVMe command must remain 64 bytes");

static void reset_allocations(void)
{
    assert(active_allocations == 0);
    memset(allocations, 0, sizeof(allocations));
    allocation_calls = 0;
    fail_at = 0;
    unmaps = 0;
}

static struct cemu_fdm_fragment_io make_io(unsigned bytes)
{
    struct cemu_fdm_fragment_io io = {
        .input_sector = 0x10000, .max_wire_bytes = 16 * 1024 * 1024,
        .header = {
            .magic = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_MAGIC),
            .version = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_VERSION),
            .header_bytes = cpu_to_le32(512), .operation = cpu_to_le32(1),
            .session_id = cpu_to_le64(17), .generation = cpu_to_le64(29),
            .payload_bytes = cpu_to_le64(bytes == 512 ? 512 : 16 * 1024 * 1024),
            .head_count = cpu_to_le32(bytes == 512 ? 1 : 32),
            .token_count = cpu_to_le32(bytes == 512 ? 1 : 1024),
            .batch_count = cpu_to_le32(1),
            .head_dim = cpu_to_le32(128), .element_bytes = cpu_to_le32(2),
        },
    };
    return io;
}

static struct dma_pool page_pool = {4096}, small_pool = {256};
static struct nvme_dev device = {.prp_page_pool = &page_pool, .prp_small_pool = &small_pool};

static void check_data_prps(struct nvme_iod *iod, unsigned pages, bool fragment)
{
    uint64_t second = le64_to_cpu(iod->cmd.rw.dptr.prp2);
    unsigned first = fragment ? 0 : 1;
    unsigned remaining = pages - first;
    unsigned stride = pages > 128 ? 4096 : 8192;
    if (!remaining) {
        assert(!second);
        return;
    }
    if (remaining == 1) {
        assert(second == UINT64_C(0x80000000) + first * stride);
        return;
    }
    __le64 *list = dma_list(second);
    unsigned entry = 0;
    for (unsigned page = first; page < pages; page++) {
        if (entry == 511 && page + 1 < pages) {
            list = dma_list(le64_to_cpu(list[entry]));
            entry = 0;
        }
        assert(le64_to_cpu(list[entry++]) == UINT64_C(0x80000000) + page * stride);
    }
}

static void exercise(unsigned bytes, bool fragment, unsigned fail_allocation, unsigned bad_segment)
{
    reset_allocations();
    fail_at = fail_allocation;
    unsigned pages = DIV_ROUND_UP(bytes, 4096);
    unsigned segment_count = pages > 128 ? 1 : pages;
    struct scatterlist *segments = calloc(segment_count, sizeof(*segments));
    assert(segments);
    for (unsigned index = 0; index < segment_count; index++) {
        segments[index].address = UINT64_C(0x80000000) + index * 8192;
        segments[index].length = index + 1 < segment_count ? 4096 : bytes - index * 4096;
        segments[index].next = index + 1 < segment_count ? &segments[index + 1] : NULL;
    }
    if (bad_segment)
        segments[bad_segment - 1].address += 128;
    struct nvme_iod iod = {.nr_allocations = -1, .sgt = {.sgl = segments, .nents = segment_count}};
    struct cemu_fdm_fragment_io io = make_io(bytes);
    struct bio bio = {.bi_cemu.fragment = fragment ? &io : NULL};
    struct request_queue queue = {.max_hw_sectors = 16384, .logical_block_size = 512};
    struct request request = {.bio = &bio, .iod = &iod, .q = &queue,
                              .bytes = bytes, .sector = io.input_sector};
    blk_status_t result = fragment ? nvme_cemu_prepare_fragment(&device, &request) : BLK_STS_OK;
    if (!result)
        result = nvme_pci_setup_prps(&device, &request, &iod.cmd.rw);
    if (fail_allocation || bad_segment) {
        assert(result == (bad_segment ? BLK_STS_IOERR : BLK_STS_RESOURCE));
        nvme_cemu_free_fragment(&device, &iod);
        free(segments);
        assert(!active_allocations);
        return;
    }
    assert(result == BLK_STS_OK);
    if (fragment) {
        assert(le64_to_cpu(iod.cmd.rw.dptr.prp1) == iod.fragment_dma + 3584);
        const struct nvme_memory_rw_cmd *command = (void *)&iod.cmd;
        assert(le64_to_cpu(command->sb) == io.input_sector * 512);
        assert(le32_to_cpu(command->length) == bytes + 512);
        assert(!iod.cmd.common.cdw2[0] && !iod.cmd.common.cdw2[1]);
        struct cemu_fdm_fragment_header *header = iod.fragment_page + 3584;
        FDMKV_Identity_t identity = {.session_id = 17, .generation = 29};
        FDMKV_Geometry_t geometry = {.batches = 8, .layers = 40, .heads = 40,
            .head_dim = 128, .element_bytes = 2, .max_tokens = 1041};
        FDMKV_Fragment decoded;
        assert(fdm_kv_fragment_decode(header, 512, bytes + 512, &identity, &geometry, &decoded));
    } else {
        assert(le64_to_cpu(iod.cmd.rw.dptr.prp1) == segments[0].address);
    }
    check_data_prps(&iod, pages, fragment);
    nvme_unmap_data(&device, &request);
    nvme_cemu_free_fragment(&device, &iod);
    assert(!active_allocations && unmaps == 1);
}

static void test_ranges(void)
{
    struct cemu_fdm_fragment_io io = make_io(4096);
    struct cemu_fdm_fragment_header header;
    assert(cemu_fdm_fragment_limit(1310720, 1310720, 167772160) == 1306624);
    assert(cemu_fdm_fragment_limit(4198400, 1310720, 4194304) == 1306624);
    assert(cemu_fdm_fragment_limit(1310720, 4198400, 4194304) == 1306624);
    assert(cemu_fdm_fragment_limit(4198400, 4198400, 4194304) >= 4194304);
    assert(cemu_fdm_fragment_limit(8192, 8192, 8192) == 4096);
    assert(cemu_fdm_fragment_limit(1024, 8192, 512) == 512);
    assert(!cemu_fdm_fragment_limit(512, 8192, 512));
    assert(!cemu_fdm_fragment_limit(4096, 8192, 4096));
    assert(cemu_fdm_fragment_build(&io, io.input_sector + 8, 4096, &header));
    assert(le64_to_cpu(header.payload_offset) == 4096);
    assert(le64_to_cpu(header.payload_length) == 4096);
    assert(!cemu_fdm_fragment_build(&io, io.input_sector + 1, 4096, &header));
    assert(!cemu_fdm_fragment_build(&io, io.input_sector, 512, &header));
    assert(!cemu_fdm_fragment_build(&io, io.input_sector - 1, 4096, &header));
    assert(!cemu_fdm_fragment_build(&io, UINT64_MAX, 4096, &header));
    io.header.payload_bytes = cpu_to_le64(4096 + 256);
    assert(cemu_fdm_fragment_build(&io, io.input_sector + 8, 512, &header));
    assert(le64_to_cpu(header.payload_length) == 256);
    assert(!cemu_fdm_fragment_build(&io, io.input_sector + 8, 1024, &header));
    io.header.payload_offset = cpu_to_le64(1);
    assert(!cemu_fdm_fragment_build(&io, io.input_sector, 4096, &header));
}

static void test_prepare_rejection(void)
{
    reset_allocations();
    struct cemu_fdm_fragment_io io = make_io(4096);
    struct nvme_iod iod = {.nr_allocations = -1};
    struct bio bio = {.bi_cemu.fragment = &io};
    struct request_queue queue = {.max_hw_sectors = 8, .logical_block_size = 512};
    struct request request = {.bio = &bio, .iod = &iod, .q = &queue,
                              .bytes = 4096, .sector = io.input_sector};
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    assert(!allocation_calls);
    queue.max_hw_sectors = 16384;
    queue.logical_block_size = 4096;
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    assert(!allocation_calls);
    queue.logical_block_size = 512;
    request.integrity = true;
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    assert(!allocation_calls);
    request.integrity = false;
    bio.bi_next = &bio;
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    bio.bi_next = NULL;
    io.max_wire_bytes = 4096;
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    assert(!allocation_calls);
    io.max_wire_bytes = 8192;
    io.header.version = cpu_to_le32(99);
    assert(nvme_cemu_prepare_fragment(&device, &request) == BLK_STS_IOERR);
    assert(active_allocations == 1);
    // 对应 nvme_prep_rq 的 out_free_cmd，拒绝格式后也必须释放头页。
    nvme_cemu_free_fragment(&device, &iod);
    nvme_cemu_free_fragment(&device, &iod);
    assert(!active_allocations);
}

static void test_ssd_destination(void)
{
    reset_allocations();
    struct cemu_fdm_fragment_io io = make_io(4096);
    struct fdm_ssd_extent extent = {.start = 2048, .sectors = 26, .next = 8};
    io.ssd = &extent;
    struct nvme_iod iod = {.nr_allocations = -1};
    struct bio bio = {.bi_cemu.fragment = &io};
    struct request_queue queue = {.max_hw_sectors = 2560, .logical_block_size = 512};
    struct request request = {.bio = &bio, .iod = &iod, .q = &queue,
                              .sector = extent.start + io.input_sector, .bytes = 4096};
    for (unsigned attempt = 0; attempt < 4; attempt++) {
        if (attempt >= 2)
            bio.bi_cemu.ssd_lba = 0;
        int result = nvme_cemu_prepare_fragment(&device, &request);
        if (attempt < 3) {
            assert(result == BLK_STS_OK);
            assert(le64toh(iod.cmd.rw.slba) == extent.start + (attempt == 2 ? 17 : 8));
            assert(le16toh(iod.cmd.rw.length) == 8);
        } else {
            assert(result == BLK_STS_NOSPC);
        }
        nvme_cemu_free_fragment(&device, &iod);
    }
    assert(extent.next == 26);
}

static void test_block_split(bool fragment, unsigned total, unsigned maximum,
                             unsigned segments, unsigned expected, unsigned flags)
{
    struct cemu_fdm_fragment_io io = make_io(4096);
    struct page page = {.address = 0x100000};
    struct bio_vec vectors[4];
    unsigned count = DIV_ROUND_UP(total, 4096);
    assert(count <= 4);
    for (unsigned index = 0; index < count; index++)
        vectors[index] = (struct bio_vec){.bv_page = &page,
            .bv_len = index + 1 < count ? 4096 : total - index * 4096};
    struct bio bio = {.bi_cemu.fragment = fragment ? &io : NULL,
        .bi_iter.bi_size = total, .vectors = vectors, .vector_count = count, .bi_opf = flags};
    struct queue_limits limits = {.logical_block_size = 512, .max_segments = segments,
        .max_segment_size = 4096, .seg_boundary_mask = ULONG_MAX};
    unsigned used = 0;
    struct bio *split = bio_split_rw(&bio, &limits, &used, NULL, maximum);
    if (expected == UINT_MAX) {
        assert(split == ERR_PTR(flags & REQ_NOWAIT ? -EAGAIN : -EIO));
        assert(bio.ended == 1);
        assert(bio.bi_status == (flags & REQ_NOWAIT ? BLK_STS_AGAIN : BLK_STS_IOERR));
    } else if (expected == total) {
        assert(!split && !bio.ended && bio.bi_iter.bi_size == total);
    } else {
        assert(split && split->bi_iter.bi_size == expected);
        assert(split->bi_cemu.fragment == bio.bi_cemu.fragment);
        assert(bio.bi_iter.bi_size == total - expected && used <= segments);
        free(split);
    }
}

int main(void)
{
    test_ssd_destination();
    test_ranges();
    test_prepare_rejection();
    test_block_split(true, 8192, 8192, 128, 4096, 0);
    test_block_split(false, 8192, 8192, 128, 8192, 0);
    test_block_split(true, 4608, 8192, 128, 4608, 0);
    test_block_split(true, 8192, 16384, 1, 4096, 0);
    test_block_split(true, 8192, 4096, 128, UINT_MAX, 0);
    test_block_split(true, 8192, 8192, 128, UINT_MAX, REQ_NOWAIT);
    test_block_split(false, 8192, 7680, 128, 7680, 0);
    test_block_split(true, 8192, 7680, 128, 4096, 0);
    const unsigned sizes[] = {512, 4096, 8192, 32 * 4096, 33 * 4096, 514 * 4096, 2047 * 4096};
    for (unsigned index = 0; index < sizeof(sizes) / sizeof(sizes[0]); index++) {
        exercise(sizes[index], true, 0, 0);
        exercise(sizes[index], false, 0, 0);
    }
    exercise(8192, true, 1, 0);
    exercise(8192, true, 2, 0);
    exercise(514 * 4096, true, 3, 0);
    exercise(8192, true, 0, 1);
    exercise(8192, true, 0, 2);
    puts("PASS: production block splitting and NVMe header/PRP functions, legacy regression, pool cleanup (mock DMA)");
    return 0;
}

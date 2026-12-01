#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <linux/cemu_fdm_fragment.h>
#include <uapi/linux/cemu_fdm.h>

#define IOCB_HIPRI 1U
#define IOCB_NOWAIT 2U
#define IOCB_DIO_CALLER_COMP 4U
#define REQ_NOMERGE 8U
#define BLK_STS_IOERR 1
#define EIOCBQUEUED 529
#define ERESTARTSYS 512
#define GFP_KERNEL 0
#define MAX_RW_COUNT 0x7ffff000U
#undef S64_MAX
#define S64_MAX INT64_MAX
#define EXPORT_SYMBOL_GPL(name)
#define static_assert _Static_assert
#define WRITE_ONCE(target, value) ((target) = (value))
#define READ_ONCE(target) (target)
#define container_of(pointer, type, member) ((type *)((char *)(pointer) - offsetof(type, member)))

typedef unsigned refcount_t;
typedef int atomic_t;
struct mutex { bool held; };
struct fdm_region { int64_t off; size_t size; };
struct fdmfs_inode {
    struct fdm_ssd_extent *ssd;
    struct fdm_region *region;
    unsigned region_pins;
    bool region_closing, kv_registered, kv_failed, kv_fragment_draining;
    u64 kv_input_bytes, kv_session, kv_generation;
    u32 kv_fragment_bytes, kv_head_dim, kv_element_bytes, kv_inflight_limit;
    atomic_t kv_inflight;
    unsigned kv_wait;
    struct mutex kv_write_lock;
};
struct inode { struct fdmfs_inode *private; bool locked; };
struct file { struct inode *inode; unsigned references; };
struct kiocb {
    struct file *ki_filp;
    loff_t ki_pos;
    unsigned ki_flags;
    void *private;
    void (*ki_complete)(struct kiocb *, long);
};
struct iov_iter { unsigned char *ubuf; size_t iov_offset, count; bool user; };
struct iomap_iter { void *private; };
struct bio {
    struct { size_t bi_size; u64 bi_sector; } bi_iter;
    struct {
        const struct cemu_fdm_fragment_io *fragment;
    } bi_cemu;
    unsigned bi_opf;
    int bi_status;
};
struct iomap_dio_ops {
    void (*submit_io)(const struct iomap_iter *, struct bio *, loff_t);
};

static const int fdmfs_iomap_ops;
static unsigned allocations, frees, iomap_calls, bio_calls, bio_errors, completions;
static unsigned copied_bytes, waits, wakeups, control_bio_calls, dio_waits;
static u64 valid_bytes;
static long completion_result;
static bool allocation_fail, copy_fail, interrupt_wait, fail_wait;
static bool close_wait, drain_wait, fail_copy, close_copy, drain_copy, fail_submit, close_submit;
static void (*wait_hook)(void);
static struct fdmfs_inode *waiting_inode;
static struct kiocb *pending;
static const struct cemu_fdm_fragment_io *pending_fragment;
static unsigned char *expected_payload;
static long dio_result;
static int dio_mode;
enum { DIO_INLINE, DIO_DEFERRED, DIO_CALLBACK_FIRST };

static void mutex_lock(struct mutex *mutex) { assert(!mutex->held); mutex->held = true; }
static void mutex_unlock(struct mutex *mutex) { assert(mutex->held); mutex->held = false; }
static void inode_lock(struct inode *inode) { assert(!inode->locked); inode->locked = true; }
static void inode_unlock(struct inode *inode) { assert(inode->locked); inode->locked = false; }
static void inode_dio_wait(struct inode *inode) { assert(inode->locked); ++dio_waits; }
static struct inode *file_inode(struct file *file) { return file->inode; }
static struct fdmfs_inode *FDMFS_I(struct inode *inode) { return inode->private; }
static void atomic_inc(atomic_t *value) { ++*value; }
static void atomic_dec(atomic_t *value) { assert(*value > 0); --*value; }
static int atomic_read(atomic_t *value) { return *value; }
static void wake_up_all(unsigned *queue) { ++*queue; ++wakeups; }
static void refcount_set(refcount_t *value, unsigned count) { *value = count; }
static bool refcount_dec_and_test(refcount_t *value) { assert(*value); return --*value == 0; }
static bool is_sync_kiocb(struct kiocb *iocb) { return !iocb->ki_complete; }
static struct file *get_file(struct file *file) { ++file->references; return file; }
static void fput(struct file *file) { assert(file->references > 1); --file->references; }
static void *kzalloc(size_t bytes, int flags)
{
    assert(flags == GFP_KERNEL);
    if (allocation_fail)
        return NULL;
    void *pointer = calloc(1, bytes);
    assert(pointer);
    ++allocations;
    return pointer;
}
static void kfree(void *pointer) { assert(pointer); ++frees; free(pointer); }
static size_t iov_iter_count(const struct iov_iter *iter) { return iter->count; }
static void iov_iter_advance(struct iov_iter *iter, size_t bytes)
{
    assert(bytes <= iter->count);
    iter->iov_offset += bytes;
    iter->count -= bytes;
}
static bool copy_from_iter_full(void *destination, size_t bytes, struct iov_iter *iter)
{
    if (copy_fail || bytes > iter->count)
        return false;
    memcpy(destination, iter->ubuf + iter->iov_offset, bytes);
    copied_bytes += bytes;
    iov_iter_advance(iter, bytes);
    if (fail_copy)
        waiting_inode->kv_failed = true;
    if (close_copy)
        waiting_inode->region_closing = true;
    if (drain_copy)
        waiting_inode->kv_fragment_draining = true;
    return true;
}
static void *memchr_inv(const void *pointer, int value, size_t bytes)
{
    const unsigned char *data = pointer;
    for (size_t index = 0; index < bytes; ++index)
        if (data[index] != (unsigned char)value)
            return (void *)(data + index);
    return NULL;
}
static bool iter_is_ubuf(const struct iov_iter *iter) { return iter->user; }
static size_t iov_iter_alignment(const struct iov_iter *iter)
{
    return (uintptr_t)(iter->ubuf + iter->iov_offset) | iter->count;
}
static int simulate_wait(void)
{
    ++waits;
    assert(waiting_inode && !waiting_inode->kv_write_lock.held);
    if (wait_hook)
        wait_hook();
    if (interrupt_wait)
        return -ERESTARTSYS;
    if (fail_wait)
        waiting_inode->kv_failed = true;
    else if (close_wait)
        waiting_inode->region_closing = true;
    else if (drain_wait)
        waiting_inode->kv_fragment_draining = true;
    else
        --waiting_inode->kv_inflight;
    return 0;
}
#define wait_event_interruptible(queue, condition) \
    ({ (void)(queue); int wait_result = 0; \
       while (!(condition) && !(wait_result = simulate_wait())) {} \
       wait_result; })
static void bio_endio(struct bio *bio) { assert(bio->bi_status == BLK_STS_IOERR); ++bio_errors; }
static void submit_bio(struct bio *bio)
{
    const struct cemu_fdm_fragment_io *fragment = bio->bi_cemu.fragment;
    struct cemu_fdm_fragment_header header;

    assert(bio->bi_opf & REQ_NOMERGE);
    if (!fragment) {
        const struct cemu_fdm_fragment_header *control = (void *)expected_payload;
        assert(bio->bi_iter.bi_size == 512);
        assert(bio->bi_iter.bi_sector == (u64)waiting_inode->region->off >> 9);
        assert(waiting_inode->kv_fragment_draining && waiting_inode->kv_inflight == 1);
        assert(le32_to_cpu(control->magic) == CEMU_FDM_KV_FRAGMENT_MAGIC);
        assert(le32_to_cpu(control->operation) == 2);
        ++control_bio_calls;
        return;
    }
    assert(cemu_fdm_fragment_build(fragment, bio->bi_iter.bi_sector,
                                   bio->bi_iter.bi_size, &header));
    if (le32_to_cpu(header.version) == CEMU_FDM_KV_FRAGMENT_ROWS_VERSION)
        assert(!memcmp(header.reserved, expected_payload - 512 + sizeof(struct cemu_fdm_packet_header), 16));
    assert(le64_to_cpu(header.payload_offset) ==
           (bio->bi_iter.bi_sector - fragment->input_sector) * 512);
    valid_bytes += le64_to_cpu(header.payload_length);
    ++bio_calls;
    pending_fragment = fragment;
}
static ssize_t iomap_dio_rw(struct kiocb *iocb, struct iov_iter *iter, const int *ops,
                            const struct iomap_dio_ops *dops, unsigned flags,
                            void *private, size_t done_before)
{
    size_t payload_bytes = iter->count;
    struct iomap_iter mapping = { .private = private };
    struct fdmfs_inode *inode = FDMFS_I(file_inode(iocb->ki_filp));

    ++iomap_calls;
    assert(ops == &fdmfs_iomap_ops && !flags && !done_before);
    assert(!iocb->ki_pos && !iocb->private);
    assert(!(iocb->ki_flags & IOCB_DIO_CALLER_COMP));
    assert(iter->ubuf + iter->iov_offset == expected_payload);
    assert(inode->kv_inflight > 0 && !inode->kv_write_lock.held);
    if (fail_submit)
        inode->kv_failed = true;
    if (close_submit)
        inode->region_closing = true;
    bool failed = false;
    for (size_t offset = 0; offset < payload_bytes;) {
        size_t bytes = payload_bytes - offset > 4096 ? 4096 : payload_bytes - offset;
        struct bio bio = { .bi_iter = { bytes, (u64)(inode->region->off + offset) >> 9 } };
        dops->submit_io(&mapping, &bio, offset);
        failed |= bio.bi_status != 0;
        offset += bytes;
    }
    iov_iter_advance(iter, payload_bytes);
    long result = dio_result == LONG_MAX ? (long)payload_bytes : dio_result;
    if (failed)
        result = -EIO;
    if (result > 0)
        iocb->ki_pos = result;
    if (dio_mode == DIO_INLINE)
        return result;
    assert(iocb->ki_complete);
    if (dio_mode == DIO_CALLBACK_FIRST) {
        unsigned previous_frees = frees;
        iocb->ki_complete(iocb, result);
        assert(frees == previous_frees);
    } else {
        pending = iocb;
    }
    return -EIOCBQUEUED;
}

#include "fdmfs_fragment_under_test.inc"

static struct fdm_region region = { .off = 8192, .size = 1 << 20 };
static struct fdmfs_inode inode_data;
static struct inode inode = { .private = &inode_data };
static struct file file = { .inode = &inode, .references = 1 };
static _Alignas(4096) unsigned char source[32768];
static _Alignas(512) unsigned char control_source[512];
static unsigned char *application = source + 4096 - 512;

static void completed(struct kiocb *iocb, long result)
{
    assert(iocb->ki_filp == &file);
    ++completions;
    completion_result = result;
}

static void reset(void)
{
    assert(allocations == frees && file.references == 1 && !pending);
    inode_data = (struct fdmfs_inode){ .region = &region, .region_pins = 1 };
    inode.locked = false;
    allocation_fail = copy_fail = interrupt_wait = fail_wait = false;
    close_wait = drain_wait = fail_copy = close_copy = drain_copy = fail_submit = close_submit = false;
    wait_hook = NULL;
    allocations = frees = iomap_calls = bio_calls = bio_errors = completions = 0;
    copied_bytes = waits = wakeups = control_bio_calls = dio_waits = 0;
    valid_bytes = 0;
    dio_result = LONG_MAX;
    dio_mode = DIO_INLINE;
    waiting_inode = &inode_data;
    pending_fragment = NULL;
    assert(!fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 128, 2, 2));
    assert(inode_data.kv_failed && inode_data.kv_registered);
    assert(!inode_data.kv_fragment_draining && dio_waits == 1);
    inode_data.kv_failed = false;
}

static struct iov_iter packet(size_t payload_bytes)
{
    size_t wire_bytes = (payload_bytes + 512 + 511) & ~(size_t)511;
    struct cemu_fdm_packet_header header = {
        .magic = cpu_to_le32(0x31564b46), .version = cpu_to_le32(2),
        .header_bytes = cpu_to_le32(512), .operation = cpu_to_le32(1),
        .session_id = cpu_to_le64(11), .generation = cpu_to_le64(12),
        .wire_bytes = cpu_to_le64(wire_bytes), .payload_bytes = cpu_to_le64(payload_bytes),
        .head_count = cpu_to_le32(1), .token_count = cpu_to_le32(payload_bytes / 512),
        .batch_count = cpu_to_le32(1),
    };
    memcpy(application, &header, sizeof(header));
    expected_payload = application + 512;
    memset(expected_payload, 0x5a, payload_bytes);
    memset(expected_payload + payload_bytes, 0, wire_bytes - 512 - payload_bytes);
    return (struct iov_iter){ application, 0, wire_bytes, true };
}

static void test_completion(int mode, bool asynchronous, long result)
{
    reset();
    struct iov_iter iter = packet(8192);
    struct kiocb iocb = { .ki_filp = &file, .ki_flags = IOCB_DIO_CALLER_COMP,
                          .private = (void *)1, .ki_complete = asynchronous ? completed : NULL };
    dio_mode = mode;
    dio_result = result;
    long expected = result == LONG_MAX ? 8704 : result < 0 ? result : -EIO;
    long actual = fdmfs_fragment_write_iter(&iocb, &iter);
    assert(copied_bytes == 88 && iomap_calls == 1 && bio_calls == 2 && !iter.count);
    if (mode == DIO_DEFERRED) {
        assert(actual == -EIOCBQUEUED && allocations == 1 && !frees);
        assert(file.references == 2 && inode_data.kv_inflight == 1 && !completions);
        assert(pending_fragment && le64_to_cpu(pending_fragment->header.payload_bytes) == 8192);
        struct kiocb *callback = pending;
        pending = NULL;
        callback->ki_complete(callback, result == LONG_MAX ? 8192 : result);
    }
    if (mode != DIO_INLINE) {
        assert(actual == -EIOCBQUEUED && completions == 1 && completion_result == expected);
    } else {
        assert(actual == expected && !completions);
    }
    assert(allocations == 1 && frees == 1 && file.references == 1);
    assert(!inode_data.kv_inflight && wakeups == 1);
    assert(iocb.ki_pos == (expected > 0 ? expected : 0));
    assert(inode_data.kv_failed == (expected < 0));
    assert(iocb.private == (void *)1);
    for (size_t offset = 0; offset < 8192; ++offset)
        assert(expected_payload[offset] == 0x5a);
}

static void test_errors(void)
{
    for (unsigned fault = 0; fault < 14; ++fault) {
        reset();
        struct iov_iter iter = packet(4096);
        struct kiocb iocb = { .ki_filp = &file };
        struct cemu_fdm_packet_header *header = (void *)application;
        long expected = -EINVAL;
        switch (fault) {
        case 0: allocation_fail = true; expected = -ENOMEM; break;
        case 1: copy_fail = true; expected = -EFAULT; break;
        case 2: iocb.ki_flags = IOCB_NOWAIT; expected = -EAGAIN; break;
        case 3: iocb.ki_flags = IOCB_HIPRI; expected = -EOPNOTSUPP; break;
        case 4: inode_data.kv_failed = true; expected = -EIO; break;
        case 5: iocb.ki_pos = 512; break;
        case 6: header->operation = cpu_to_le32(2); break;
        case 7: header->session_id = cpu_to_le64(99); break;
        case 8: header->payload_bytes = cpu_to_le64(4097); break;
        case 9: header->payload_bytes = cpu_to_le64(3584); break;
        case 10: iter.user = false; break;
        case 11:
            memmove(application + 512, application, iter.count);
            iter.ubuf += 512;
            break;
        case 12: header->batch_count = 0; break;
        case 13: iter.count -= 1; break;
        }
        size_t original_count = iter.count;
        assert(fdmfs_fragment_write_iter(&iocb, &iter) == expected);
        assert(!iomap_calls && !bio_calls && allocations == frees && file.references == 1);
        assert(!inode_data.kv_inflight && iter.count == original_count && !iter.iov_offset);
    }
}

static void test_credit(void)
{
    for (unsigned scenario = 0; scenario < 5; ++scenario) {
        reset();
        struct iov_iter iter = packet(4096);
        struct kiocb iocb = { .ki_filp = &file };
        inode_data.kv_inflight = 2;
        interrupt_wait = scenario == 1;
        fail_wait = scenario == 2;
        close_wait = scenario == 3;
        drain_wait = scenario == 4;
        long result = fdmfs_fragment_write_iter(&iocb, &iter);
        assert(result == (scenario == 0 ? 4608 : scenario == 1 ? -ERESTARTSYS :
                          scenario == 2 ? -EIO : -ESHUTDOWN));
        assert(waits == 1 && allocations == frees);
        assert(inode_data.kv_inflight == (scenario == 0 ? 1 : 2));
    }
}

static void test_bio_boundaries(void)
{
    reset();
    struct fdmfs_fragment_write write = { .bytes = 512 + 8192,
        .fragment = { .input_sector = 16 } };
    struct iomap_iter mapping = { .private = &write };
    const struct { loff_t offset; size_t bytes; u64 sector; } invalid[] = {
        { -512, 512, 15 }, { 512, 4096, 17 }, { 0, 512, 16 },
        { 8192, 512, 32 }, { 4096, 8192, 24 }, { 0, 4096, 0 }, { 0, 0, 16 },
    };
    for (size_t index = 0; index < sizeof(invalid) / sizeof(*invalid); ++index) {
        struct bio bio = { .bi_iter = { invalid[index].bytes, invalid[index].sector } };
        fdmfs_submit_fragment(&mapping, &bio, invalid[index].offset);
        assert(bio.bi_status == BLK_STS_IOERR && !bio.bi_cemu.fragment);
    }
    assert(bio_errors == sizeof(invalid) / sizeof(*invalid) && !bio_calls);
}

static void test_registration(void)
{
    reset();
    assert(fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 128, 2, 2) == -EINVAL);
    inode_data.kv_registered = false;
    assert(fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 120, 2, 2) == -EINVAL);
    assert(fdmfs_register_fragment_input(&file, 16384, 4096, 11, 12, 128, 2, 2) == -EINVAL);
    assert(fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 128, 2, 0) == -EINVAL);
    inode_data.region_closing = true;
    assert(fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 128, 2, 2) == -EINVAL);
    inode_data.region_closing = false;
    inode_data.kv_fragment_draining = true;
    assert(!fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 128, 2, 2));
    assert(inode_data.kv_failed && !inode_data.kv_inflight && !inode_data.kv_fragment_draining);
    struct iov_iter iter = packet(4096);
    struct kiocb iocb = { .ki_filp = &file };
    assert(fdmfs_fragment_write_iter(&iocb, &iter) == -EIO);
    assert(!iomap_calls && !allocations);
}

static void test_tail_padding(void)
{
    const size_t payloads[] = { 128, 4224, 8320 };
    for (size_t index = 0; index < sizeof(payloads) / sizeof(*payloads); ++index) {
        reset();
        inode_data.kv_registered = false;
        assert(!fdmfs_register_fragment_input(&file, 16384, 8192, 11, 12, 64, 1, 2));
        inode_data.kv_failed = false;
        struct iov_iter iter = packet(payloads[index]);
        size_t wire_bytes = iter.count;
        struct kiocb iocb = { .ki_filp = &file };
        struct cemu_fdm_packet_header *header = (void *)application;
        header->token_count = cpu_to_le32(1);
        assert(fdmfs_fragment_write_iter(&iocb, &iter) == (long)wire_bytes);
        assert(valid_bytes == payloads[index] && bio_calls == index + 1 && copied_bytes == 88);
        assert(!iter.count && allocations == frees && !inode_data.kv_inflight);
        for (size_t offset = payloads[index]; offset < wire_bytes - 512; ++offset)
            assert(!expected_payload[offset]);
    }
}

static struct iov_iter drain_packet(void)
{
    struct cemu_fdm_fragment_header header = {
        .magic = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_MAGIC),
        .version = cpu_to_le32(CEMU_FDM_KV_FRAGMENT_VERSION),
        .header_bytes = cpu_to_le32(512), .operation = cpu_to_le32(2),
        .session_id = cpu_to_le64(11), .generation = cpu_to_le64(12),
    };
    memcpy(control_source, &header, sizeof(header));
    expected_payload = control_source;
    return (struct iov_iter){ control_source, 0, sizeof(header), true };
}

static void test_drain_completion(int mode, bool asynchronous, long result)
{
    reset();
    struct iov_iter iter = drain_packet();
    unsigned char original[512];
    memcpy(original, control_source, sizeof(original));
    struct kiocb iocb = { .ki_filp = &file, .ki_flags = IOCB_DIO_CALLER_COMP,
                          .private = (void *)1, .ki_complete = asynchronous ? completed : NULL };
    dio_mode = mode;
    dio_result = result;
    long expected = result == LONG_MAX ? 512 : result < 0 ? result : -EIO;
    long actual = fdmfs_fragment_write_iter(&iocb, &iter);
    assert(copied_bytes == 512 && iomap_calls == 1 && control_bio_calls == 1);
    assert(!bio_calls && !valid_bytes && !pending_fragment && !iter.count);
    if (mode == DIO_DEFERRED) {
        assert(actual == -EIOCBQUEUED && allocations == 1 && !frees);
        assert(file.references == 2 && inode_data.kv_inflight == 1 && !completions);
        struct kiocb *callback = pending;
        pending = NULL;
        callback->ki_complete(callback, result == LONG_MAX ? 512 : result);
    }
    if (mode != DIO_INLINE)
        assert(actual == -EIOCBQUEUED && completions == 1 && completion_result == expected);
    else
        assert(actual == expected && !completions);
    assert(allocations == 1 && frees == 1 && file.references == 1);
    assert(!inode_data.kv_inflight && inode_data.kv_fragment_draining);
    assert(inode_data.kv_failed == (expected < 0));
    assert(iocb.ki_pos == (expected > 0 ? expected : 0) && iocb.private == (void *)1);
    assert(!memcmp(original, control_source, sizeof(original)));
    struct kiocb next = { .ki_filp = &file };
    iter = packet(4096);
    assert(fdmfs_fragment_write_iter(&next, &iter) == -ESHUTDOWN);
    iter = drain_packet();
    assert(fdmfs_fragment_write_iter(&next, &iter) == -ESHUTDOWN);
    assert(iomap_calls == 1 && !iter.iov_offset && iter.count == 512);
}

static void test_drain_validation(void)
{
    for (size_t offset = 0; offset < 512; ++offset) {
        reset();
        struct iov_iter iter = drain_packet();
        struct kiocb iocb = { .ki_filp = &file };
        control_source[offset] ^= 1;
        assert(fdmfs_fragment_write_iter(&iocb, &iter) == -EINVAL);
        assert(!inode_data.kv_fragment_draining && !inode_data.kv_inflight);
        assert(!inode_data.kv_failed && !iomap_calls && !allocations);
        assert(iter.count == 512 && !iter.iov_offset);
    }
    for (unsigned fault = 0; fault < 7; ++fault) {
        reset();
        struct iov_iter iter = drain_packet();
        struct kiocb iocb = { .ki_filp = &file };
        long expected;
        switch (fault) {
        case 0: copy_fail = true; expected = -EFAULT; break;
        case 1: iter.ubuf++; expected = -EINVAL; break;
        case 2: iocb.ki_flags = IOCB_NOWAIT; expected = -EAGAIN; break;
        case 3: iocb.ki_flags = IOCB_HIPRI; expected = -EOPNOTSUPP; break;
        case 4: iocb.ki_pos = 512; expected = -EINVAL; break;
        case 5: inode_data.kv_failed = true; expected = -EIO; break;
        default: inode_data.region_closing = true; expected = -ESHUTDOWN; break;
        }
        assert(fdmfs_fragment_write_iter(&iocb, &iter) == expected);
        assert(!inode_data.kv_fragment_draining && !inode_data.kv_inflight);
        assert(!iomap_calls && !allocations && iter.count == 512 && !iter.iov_offset);
    }
}

static void reject_append_during_drain(void)
{
    assert(inode_data.kv_fragment_draining && inode_data.kv_inflight > 0);
    struct iov_iter iter = { application, 0, 4608, true };
    struct kiocb iocb = { .ki_filp = &file };
    assert(fdmfs_fragment_write_iter(&iocb, &iter) == -ESHUTDOWN);
    assert(!iter.iov_offset && iter.count == 4608 && !iomap_calls);
}

static void test_drain_wait(void)
{
    for (unsigned scenario = 0; scenario < 4; ++scenario) {
        reset();
        struct iov_iter iter = drain_packet();
        struct kiocb iocb = { .ki_filp = &file };
        inode_data.kv_inflight = 2;
        wait_hook = reject_append_during_drain;
        interrupt_wait = scenario == 1;
        fail_wait = scenario == 2;
        close_wait = scenario == 3;
        long result = fdmfs_fragment_write_iter(&iocb, &iter);
        assert(result == (scenario == 0 ? 512 : scenario == 1 ? -ERESTARTSYS :
                          scenario == 2 ? -EIO : -ESHUTDOWN));
        assert(waits == (scenario ? 1U : 2U) && allocations == frees);
        assert(inode_data.kv_fragment_draining && inode_data.kv_failed == (scenario != 0));
        assert(inode_data.kv_inflight == (scenario ? 2 : 0));
        assert(iomap_calls == (scenario ? 0U : 1U));
    }
}

static void test_terminal_checks(void)
{
    for (unsigned drain = 0; drain < 2; ++drain) {
        for (unsigned fault = 0; fault < 5; ++fault) {
            reset();
            struct iov_iter iter = drain ? drain_packet() : packet(4096);
            struct kiocb iocb = { .ki_filp = &file };
            allocation_fail = fault == 0;
            fail_copy = fault == 1;
            close_copy = fault == 2;
            fail_submit = fault == 3;
            close_submit = fault == 4;
            long expected = fault == 0 ? -ENOMEM : fault == 2 ? -ESHUTDOWN : -EIO;
            assert(fdmfs_fragment_write_iter(&iocb, &iter) == expected);
            assert(!inode_data.kv_inflight && allocations == frees && file.references == 1);
            assert(!bio_calls && !control_bio_calls);
            assert(iomap_calls == (fault >= 3 ? 1U : 0U));
            if (drain && fault != 1 && fault != 2)
                assert(inode_data.kv_fragment_draining && inode_data.kv_failed);
        }
    }
    reset();
    struct iov_iter iter = packet(4096);
    struct kiocb iocb = { .ki_filp = &file };
    drain_copy = true;
    assert(fdmfs_fragment_write_iter(&iocb, &iter) == 4608);
    assert(inode_data.kv_fragment_draining && !inode_data.kv_failed);
    assert(!inode_data.kv_inflight && bio_calls == 1 && allocations == frees);
}

int main(void)
{
    for (int mode = DIO_INLINE; mode <= DIO_CALLBACK_FIRST; ++mode) {
        test_completion(mode, true, LONG_MAX);
        test_completion(mode, true, -EIO);
        test_completion(mode, true, 4096);
        test_completion(mode, true, 0);
        test_drain_completion(mode, true, LONG_MAX);
        test_drain_completion(mode, true, -EIO);
        test_drain_completion(mode, true, 256);
        test_drain_completion(mode, true, 0);
    }
    test_completion(DIO_INLINE, false, LONG_MAX);
    test_completion(DIO_INLINE, false, -EIO);
    test_completion(DIO_INLINE, false, 4096);
    test_drain_completion(DIO_INLINE, false, LONG_MAX);
    test_drain_completion(DIO_INLINE, false, -EIO);
    test_drain_completion(DIO_INLINE, false, 256);
    test_drain_validation();
    test_drain_wait();
    test_terminal_checks();
    test_errors();
    test_credit();
    test_bio_boundaries();
    test_registration();
    test_tail_padding();
    reset();
    struct iov_iter mapped = packet(8192);
    struct cemu_fdm_packet_header *mapped_header = (void *)application;
    mapped_header->version = cpu_to_le32(CEMU_FDM_KV_PACKET_ROWS_VERSION);
    mapped_header->batch_count = cpu_to_le32(2);
    mapped_header->head_count = cpu_to_le32(8);
    mapped_header->token_count = cpu_to_le32(1);
    __le32 rows[] = {0, 0, cpu_to_le32(3), cpu_to_le32(5)};
    memcpy(application + sizeof(*mapped_header), rows, sizeof(rows));
    struct kiocb mapped_iocb = {.ki_filp = &file};
    assert(fdmfs_fragment_write_iter(&mapped_iocb, &mapped) == 8704);
    assert(copied_bytes == 88 + 16 && bio_calls == 2);
    reset();
    struct iov_iter iter = packet(512);
    struct kiocb iocb = { .ki_filp = &file };
    struct cemu_fdm_packet_header *header = (void *)application;
    header->version = cpu_to_le32(1);
    header->batch_count = 0;
    assert(fdmfs_fragment_write_iter(&iocb, &iter) == 1024);
    assert(bio_calls == 1 && copied_bytes == 88 && allocations == frees);
    puts("PASS: actual FDMFS APPEND/DRAIN; sync/async/early completion, terminal gate, identity/zero fields, failure cleanup, original pages and padding");
    return 0;
}

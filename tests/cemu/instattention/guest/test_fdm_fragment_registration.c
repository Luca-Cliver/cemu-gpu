#include <assert.h>
#include <endian.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/cemu_ioctl.h>
#include <linux/cemu_fdm.h>

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
#define __user
#define static_assert _Static_assert
#define cpu_to_le32(value) htole32(value)
#define cpu_to_le64(value) htole64(value)
#define le32_to_cpu(value) le32toh(value)
#define le64_to_cpu(value) le64toh(value)
#define CAP_SYS_ADMIN 1
#define GFP_KERNEL 0
#define MAX_RW_COUNT 0x7ffff000U
#define CEMU_FDM_FRAGMENT_PAGE_BYTES 4096U

struct mutex { bool held; };
struct inode { bool locked, registered, failed; };
struct file { struct inode *inode; };
struct device { int unused; };
struct pci_dev { struct device dev; };
struct nvme_memory_range { u64 sb; u32 len; };
struct nvme_command { struct { u32 opcode, nsid, cdw10, cdw11, cdw12; } common; };
struct cemu_dev { struct mutex mrs_lock; struct pci_dev *pdev; void *admin_q; };
struct cemu_pinned_mrs {
    u16 rsid;
    bool input_registered;
    struct file *files[2];
    struct nvme_memory_range ranges[2];
};

#include "wire.inc"

static struct inode inode;
static struct file file = { .inode = &inode };
static struct pci_dev pci;
static struct cemu_dev device = { .pdev = &pci };
static struct cemu_pinned_mrs entry;
static struct ioctl_fdm_kv_bind_fragment request;
static union cemu_kv_bind_payload wire;
static unsigned registers, enables, rollbacks, commands, allocations, frees;
static int registration_result, command_result, expected_version;
static bool permission, allocation_fail, copy_fail;

static bool capable(int capability) { assert(capability == CAP_SYS_ADMIN); return permission; }
static void *u64_to_user_ptr(u64 address) { return (void *)(uintptr_t)address; }
static int copy_from_user(void *destination, const void *source, size_t bytes)
{
    if (copy_fail || !source)
        return 1;
    memcpy(destination, source, bytes);
    return 0;
}
static void *kmemdup(const void *source, size_t bytes, int flags)
{
    assert(flags == GFP_KERNEL);
    if (allocation_fail)
        return NULL;
    void *copy = malloc(bytes);
    assert(copy);
    memcpy(copy, source, bytes);
    ++allocations;
    return copy;
}
static void kfree(void *pointer) { assert(pointer); ++frees; free(pointer); }
static void mutex_lock(struct mutex *mutex) { assert(!mutex->held); mutex->held = true; }
static void mutex_unlock(struct mutex *mutex) { assert(mutex->held); mutex->held = false; }
static struct inode *file_inode(struct file *input) { assert(input == &file); return input->inode; }
static void inode_lock(struct inode *target) { assert(!target->locked); target->locked = true; }
static void inode_unlock(struct inode *target) { assert(target->locked); target->locked = false; }
static struct cemu_pinned_mrs *find_mrs(struct cemu_dev *dev, u16 rsid)
{
    assert(dev == &device && dev->mrs_lock.held);
    return rsid == entry.rsid ? &entry : NULL;
}
static int fdmfs_get_memory_range(struct file *input, struct nvme_memory_range *range)
{
    assert(input == &file);
    *range = (struct nvme_memory_range){ .sb = 8192, .len = 1 << 20 };
    return 0;
}
static int register_input(struct file *input, int version, u64 input_bytes)
{
    assert(input == &file && version == expected_version && !inode.registered);
    assert(input_bytes == (version == 4 ? request.write_bytes : le64_to_cpu(wire.slots.input_bytes)));
    ++registers;
    if (!registration_result) {
        inode.registered = true;
        inode.failed = true;
    }
    return registration_result;
}
static int fdmfs_register_input(struct file *input, u64 input_bytes)
{
    return register_input(input, 2, input_bytes);
}
static int fdmfs_register_async_input(struct file *input, u64 input_bytes,
                                    struct device *dev, u64 session, u64 generation, u32 max_inflight)
{
    assert(dev == &pci.dev && session == 11 && generation == 12 && max_inflight == 2);
    return register_input(input, 3, input_bytes);
}
static int fdmfs_register_fragment_input(struct file *input, u64 write_bytes, u32 fragment_bytes,
                                       u64 session, u64 generation, u32 head_dim,
                                       u32 element_bytes, u32 max_inflight)
{
    assert(fragment_bytes == 8192 && write_bytes == 262144);
    assert(session == 11 && generation == 12 && head_dim == 128 && element_bytes == 2);
    assert(max_inflight == request.max_inflight);
    return register_input(input, 4, write_bytes);
}
static void fdmfs_enable_input(struct file *input)
{
    assert(input == &file && inode.registered && inode.failed && !command_result);
    assert(entry.input_registered && commands == 1);
    inode.failed = false;
    ++enables;
}
static void fdmfs_unregister_input_locked(struct file *input)
{
    assert(input == &file && inode.locked && inode.registered && inode.failed);
    assert(entry.input_registered && commands == 1 && command_result);
    inode.registered = inode.failed = false;
    ++rollbacks;
}
static int nvme_submit_sync_cmd(void *queue, struct nvme_command *command, void *payload, u32 bytes)
{
    assert(queue == device.admin_q && inode.registered && inode.failed && entry.input_registered);
    assert(command->common.opcode == 0x21 && le32_to_cpu(command->common.nsid) == 3);
    assert(le32_to_cpu(command->common.cdw10) == (2U | ((u32)entry.rsid << 16)));
    assert(le32_to_cpu(command->common.cdw11) == bytes);
    assert(le32_to_cpu(command->common.cdw12) == request.pind);
    assert(bytes == request.bytes && !memcmp(payload, &wire, bytes));
    ++commands;
    return command_result;
}

#include "binding.inc"

static void reset(int version)
{
    assert(allocations == frees && !device.mrs_lock.held && !inode.locked);
    inode = (struct inode){};
    entry = (struct cemu_pinned_mrs){ .rsid = 7, .files = { NULL, &file },
        .ranges = { { 0, 0 }, { cpu_to_le64(8192), cpu_to_le32(1 << 20) } } };
    wire = (union cemu_kv_bind_payload){};
    wire.slots = (struct cemu_kv_bind_wire){
        .magic = cpu_to_le32(0x31424b46), .version = cpu_to_le32(version),
        .session = cpu_to_le64(11), .generation = cpu_to_le64(12),
        .input_bytes = cpu_to_le64(8192), .slots = cpu_to_le32(2),
        .protocol = cpu_to_le32(version - 1),
    };
    wire.slots.geometry[3] = cpu_to_le32(128);
    wire.slots.geometry[4] = cpu_to_le32(1024);
    wire.slots.geometry[7] = cpu_to_le32(2);
    wire.slots.geometry[8] = cpu_to_le32(4096);
    if (version == 4) {
        wire.fragment.completion_policy = cpu_to_le32(CEMU_FDM_COMPLETE_RECEIVED);
        wire.fragment.max_pending_commands = cpu_to_le32(2);
        wire.fragment.window_tokens = cpu_to_le64(512);
    } else if (version == 3) {
        wire.io = (struct cemu_fdm_io_config){
            .completion_policy = cpu_to_le32(CEMU_FDM_COMPLETE_CONSUMED),
            .max_inflight_packets = cpu_to_le32(2), .max_pending_commands = cpu_to_le32(2),
            .rescue_slots = cpu_to_le32(1), .descriptor_bytes = cpu_to_le32(96),
            .reorder_window_tokens = cpu_to_le64(512),
        };
    }
    request = (struct ioctl_fdm_kv_bind_fragment){
        .rsid = 7, .pind = 3, .bytes = version == 2 ? 88 : 120,
        .addr = (uintptr_t)&wire, .write_bytes = 262144, .max_inflight = 8,
    };
    registers = enables = rollbacks = commands = allocations = frees = 0;
    registration_result = command_result = 0;
    expected_version = version;
    permission = true;
    allocation_fail = copy_fail = false;
}

static int bind_request(bool fragment)
{
    int result = fragment ? cemu_kv_bind_fragment(&device, (unsigned long)&request) :
                            cemu_kv_bind(&device, (unsigned long)&request);
    assert(allocations == frees && !device.mrs_lock.held && !inode.locked);
    return result;
}

static void test_success_and_rollback(void)
{
    for (int version = 2; version <= 4; ++version) {
        const int results[] = { 0, 1, -EIO, -ETIMEDOUT };
        for (size_t index = 0; index < sizeof(results) / sizeof(*results); ++index) {
            reset(version);
            command_result = results[index];
            assert(bind_request(version == 4) == (command_result > 0 ? -EREMOTEIO : command_result));
            assert(registers == 1 && commands == 1);
            assert(enables == (command_result ? 0U : 1U) && rollbacks == (command_result ? 1U : 0U));
            assert(entry.input_registered == !command_result && inode.registered == !command_result);
            assert(!inode.failed && le32_to_cpu(entry.ranges[1].len) == 1 << 20);
            if (command_result) {
                command_result = 0;
                commands = 0;
                assert(!bind_request(version == 4));
                assert(inode.registered && !inode.failed);
            }
        }
    }
    reset(4);
    wire.fragment.completion_policy = cpu_to_le32(CEMU_FDM_COMPLETE_CONSUMED);
    assert(!bind_request(true) && enables == 1);
    assert(bind_request(true) == -EBUSY);
}

static void test_rejections(void)
{
    for (unsigned fault = 0; fault < 22; ++fault) {
        reset(4);
        int expected = -EINVAL;
        switch (fault) {
        case 0: request.reserved = 1; break;
        case 1: request.bytes = 88; break;
        case 2: request.pind = 0; break;
        case 3: wire.slots.version = cpu_to_le32(3); break;
        case 4: wire.slots.protocol = cpu_to_le32(2); break;
        case 5: wire.fragment.completion_policy = 0; break;
        case 6: wire.fragment.max_pending_commands = cpu_to_le32(1); break;
        case 7: wire.fragment.max_pending_commands = cpu_to_le32(65537); break;
        case 8: wire.fragment.window_tokens = 0; break;
        case 9: wire.fragment.window_tokens = cpu_to_le64(1025); break;
        case 10: wire.fragment.reserved[0] = cpu_to_le64(1); break;
        case 11: wire.fragment.reserved[1] = cpu_to_le64(1); break;
        case 12: wire.slots.geometry[8] = cpu_to_le32(8192); break;
        case 13: entry.ranges[1].len = cpu_to_le32(8192); break;
        case 14: request.write_bytes = (1 << 20) + 512; break;
        case 15: entry.ranges[1].sb = cpu_to_le64(8704); break;
        case 16: permission = false; expected = -EPERM; break;
        case 17: allocation_fail = true; expected = -ENOMEM; break;
        case 18: copy_fail = true; expected = -EFAULT; break;
        case 19: request.rsid++; expected = -ENOENT; break;
        case 20: entry.input_registered = true; expected = -EBUSY; break;
        default: registration_result = -EINVAL; break;
        }
        assert(bind_request(true) == expected);
        assert(!commands && !enables && !rollbacks && !inode.registered);
        assert(registers == (fault == 21 ? 1U : 0U));
    }
    reset(4);
    assert(bind_request(false) == -EINVAL && !registers);
    reset(3);
    assert(bind_request(true) == -EINVAL && !registers);
}

int main(void)
{
    test_success_and_rollback();
    test_rejections();
    puts("PASS: actual kernel bind routing, v2/v3 compatibility, v4 host-only config, disable/enable and rollback");
    return 0;
}

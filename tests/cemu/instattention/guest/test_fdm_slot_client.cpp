#include "cemu_client.h"
#include "../../cemu_ioctl.h"
#include "../../../../hw/femu/fdm_kv_buffer_abi.h"
#include "../../../../hw/femu/fdm_kv_fragment.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <unistd.h>
#include <utility>

using namespace cemu::instattention;

static unsigned pinned_creates, legacy_creates, binds, deletes;
static bool missing_kernel, bind_failure, delete_failure;
static unsigned fragment_binds, fragment_writes;

static void require(bool valid, const char *message)
{
    if (!valid) throw std::runtime_error(message);
}

extern "C" ssize_t __wrap_pwrite(int, const void *source, size_t bytes, off_t offset)
{
    require(reinterpret_cast<std::uintptr_t>(source) % 4096 == 3584 && offset == 0,
            "fragment KV source is not page aligned after header");
    if (bytes == 512) {
        const auto *header = static_cast<const FDMKV_FragmentHeader *>(source);
        require(header->magic == CEMU_FDM_KV_FRAGMENT_MAGIC && header->operation == FDM_KV_OP_DRAIN &&
                header->session_id == 17 && header->generation == 1 && !header->payload_bytes,
                "DRAIN was not translated to fragment control payload");
    } else {
        const auto *header = static_cast<const FDMKV_AppendHeader_t *>(source);
        require(bytes == 4608 && header->operation == FDM_KV_OP_APPEND && header->token_count == 8,
                "original APPEND metadata was changed before kernel fragmentation");
        const auto *payload = static_cast<const unsigned char *>(source) + 512;
        for (size_t index = 0; index < bytes - 512; ++index)
            require(payload[index] == 0x6b, "source payload changed");
    }
    fragment_writes++;
    return bytes;
}

extern "C" int __wrap_ioctl(int, unsigned long command, ...)
{
    va_list arguments;
    va_start(arguments, command);
    void *payload = va_arg(arguments, void *);
    va_end(arguments);
    if (command == IOCTL_CEMU_CREATE_MRS_PINNED || command == IOCTL_CEMU_CREATE_MRS) {
        if (command == IOCTL_CEMU_CREATE_MRS_PINNED) {
            pinned_creates++;
            if (missing_kernel) {
                errno = ENOTTY;
                return -1;
            }
        } else {
            legacy_creates++;
        }
        auto *request = static_cast<ioctl_create_mrs *>(payload);
        require(request->nr_fd == 2, "wrong MR count");
        request->rsid = 11;
        return 0;
    }
    if (command == IOCTL_CEMU_DOWNLOAD) {
        static_cast<ioctl_download *>(payload)->pind = 9;
        return 1;
    }
    if (command == IOCTL_CEMU_BIND_FDM_KV) {
        binds++;
        auto *request = static_cast<ioctl_fdm_kv_bind *>(payload);
        require(request->rsid == 11 && request->pind == 9 && request->bytes == 88, "wrong joint bind");
        FDMKV_BindSlotsParams_t descriptor;
        std::memcpy(&descriptor, reinterpret_cast<void *>(request->addr), sizeof(descriptor));
        require(descriptor.base.version == 2 && descriptor.input_slots == 2 &&
                descriptor.transfer_protocol == 1, "wrong slot protocol");
        if (bind_failure) {
            errno = EINVAL;
            return -1;
        }
        return 0;
    }
    if (command == IOCTL_CEMU_BIND_FDM_KV_FRAGMENT) {
        const auto *request = static_cast<ioctl_fdm_kv_bind_fragment *>(payload);
        require(request->bytes == 120 && request->write_bytes == 4608 &&
                request->max_inflight == 1 && !request->reserved, "wrong fragment host options");
        const auto *wire = reinterpret_cast<const FDMKV_BindFragmentParams_t *>(request->addr);
        require(wire->slots.base.version == 4 && wire->slots.transfer_protocol == 3 &&
                wire->completion_policy == 1 && !wire->reserved[0] && !wire->reserved[1],
                "host ownership options leaked into device descriptor");
        fragment_binds++;
        return 0;
    }
    if (command == IOCTL_CEMU_DELETE_MRS) {
        deletes++;
        require(static_cast<ioctl_create_mrs *>(payload)->rsid == 11, "wrong MRS deletion");
        if (delete_failure) {
            errno = EBUSY;
            return -1;
        }
        return 0;
    }
    if (command == IOCTL_CEMU_ACTIVATE || command == IOCTL_CEMU_DEACTIVATE || command == IOCTL_CEMU_UNLOAD)
        return 0;
    throw std::runtime_error("unexpected ioctl or unsafe passthrough fallback");
}

int main()
{
    char first[] = "/tmp/cemu-slot-meta-XXXXXX";
    char second[] = "/tmp/cemu-slot-data-XXXXXX";
    int meta = mkstemp(first), data = mkstemp(second);
    if (meta < 0 || data < 0) return 1;
    close(meta);
    close(data);
    int result = 0;
    try {
        const std::vector<MemoryRange> ranges = {{first, 0, 4096}, {second, 0, 8192}};
        FDMKV_BindSlotsParams_t wire = {};
        wire.base.version = 2;
        wire.input_slots = 2;
        wire.transfer_protocol = 1;
        {
            CemuClient client("/dev/null", "/dev/null");
            client.create_memory_ranges(ranges, true);
            client.load_program("slots", "/unused.so", "fdm_kv_aggregate");
            client.activate_program();
            client.bind_fdm_kv_buffer(&wire, sizeof(wire));
            FDMKV_BindIoParams_t future = {};
            future.slots = wire;
            future.slots.base.version = CEMU_FDM_KV_BIND_IO_VERSION;
            future.slots.transfer_protocol = CEMU_FDM_KV_TRANSFER_DESCRIPTOR_PROTOCOL;
            future.io.completion_policy = FDM_KV_COMPLETE_CONSUMED;
            bool unsupported = false;
            try {
                client.bind_fdm_kv_buffer(&future, sizeof(future));
            } catch (const std::system_error &error) {
                unsupported = error.code() == std::errc::operation_not_supported;
            }
            require(unsupported && binds == 1, "unfinished async protocol fell back to synchronous binding");
            CemuClient moved(std::move(client));
            delete_failure = true;
            bool rejected = false;
            try { moved.release_memory_ranges(); } catch (const std::runtime_error &) { rejected = true; }
            require(rejected, "busy deletion was accepted");
            delete_failure = false;
            moved.release_memory_ranges();
        }
        require(pinned_creates == 1 && binds == 1 && deletes == 2, "pinned lifetime lost on move/retry");
        {
            CemuClient client("/dev/null", "/dev/null");
            client.create_memory_ranges(ranges, true);
            client.load_program("fail", "/unused.so", "fdm_kv_aggregate");
            client.activate_program();
            bind_failure = true;
            bool rejected = false;
            try { client.bind_fdm_kv_buffer(&wire, sizeof(wire)); } catch (const std::runtime_error &) { rejected = true; }
            bind_failure = false;
            require(rejected, "bind failure ignored");
            client.release_memory_ranges();
        }
        missing_kernel = true;
        {
            CemuClient client("/dev/null", "/dev/null");
            bool rejected = false;
            try { client.create_memory_ranges(ranges, true); } catch (const std::runtime_error &) { rejected = true; }
            require(rejected && !legacy_creates, "unsupported kernel silently fell back");
        }
        missing_kernel = false;
        {
            CemuClient client("/dev/null", "/dev/null");
            client.create_memory_ranges(ranges);
            client.load_program("legacy", "/unused.so", "fdm_kv_aggregate");
            client.activate_program();
            bool rejected = false;
            try { client.bind_fdm_kv_buffer(&wire, sizeof(wire)); } catch (const std::invalid_argument &) { rejected = true; }
            require(rejected && binds == 2, "untracked MRS reached tagged bind");
        }
        {
            CemuClient client("/dev/null", "/dev/null");
            client.create_memory_ranges(ranges, true);
            client.load_program("fragment", "/unused.so", "fdm_kv_aggregate");
            client.activate_program();
            FDMKV_BindFragmentParams_t fragment = {};
            fragment.slots.base.version = 4;
            fragment.slots.base.session_id = 17;
            fragment.slots.base.generation = 1;
            fragment.slots.base.input_bytes = 4608;
            fragment.slots.base.geometry = {1, 1, 1, 128, 16, 8, 2, 4096};
            fragment.slots.input_slots = 1;
            fragment.slots.transfer_protocol = 3;
            fragment.completion_policy = 1;
            fragment.max_pending_commands = 32;
            fragment.window_tokens = 16;
            client.bind_fdm_kv_buffer(&fragment, sizeof(fragment), 4608, 1);
            std::vector<unsigned char> bytes(4608, 0x6b);
            FDMKV_AppendHeader_t header = {};
            header.magic = CEMU_FDM_KV_PACKET_MAGIC;
            header.version = 2;
            header.header_bytes = 512;
            header.operation = FDM_KV_OP_APPEND;
            header.session_id = 17;
            header.generation = 1;
            header.request_id = 1;
            header.wire_bytes = bytes.size();
            header.payload_bytes = 4096;
            header.head_count = header.batch_count = 1;
            header.token_count = 8;
            std::memset(bytes.data(), 0, 512);
            std::memcpy(bytes.data(), &header, sizeof(header));
            client.write_range(1, bytes.data(), bytes.size());
            header.operation = FDM_KV_OP_DRAIN;
            header.wire_bytes = 512;
            header.payload_bytes = header.head_count = header.batch_count = header.token_count = 0;
            std::memcpy(bytes.data(), &header, sizeof(header));
            client.write_range(1, bytes.data(), 512);
            bool rejected = false;
            try { client.write_range(1, bytes.data(), 512); }
            catch (const std::invalid_argument &) { rejected = true; }
            require(rejected && fragment_binds == 1 && fragment_writes == 2,
                    "fragment lifecycle did not seal after DRAIN");
        }
        std::puts("FDM slot client: legacy and fragment bind, ownership, DRAIN, rollback and no fallback PASS");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        result = 1;
    }
    unlink(first);
    unlink(second);
    return result;
}

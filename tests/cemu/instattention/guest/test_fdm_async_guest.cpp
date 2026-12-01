#include "cemu_client.h"
#include "io_transport.h"
#include "../../cemu_ioctl.h"
#include "../../../../hw/femu/fdm_kv_buffer_abi.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <unistd.h>

using namespace cemu::instattention;

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

static std::vector<std::uint8_t> packet(std::uint64_t request, std::uint64_t first,
                                        std::uint32_t count, bool drain = false)
{
    FDMKV_AppendHeader_t header = {};
    header.magic = CEMU_FDM_KV_PACKET_MAGIC;
    header.version = CEMU_FDM_KV_LAYER_PACKET_VERSION;
    header.header_bytes = CEMU_FDM_KV_PACKET_HEADER_BYTES;
    header.operation = drain ? FDM_KV_OP_DRAIN : FDM_KV_OP_APPEND;
    header.session_id = 123;
    header.generation = 1;
    header.request_id = request;
    header.payload_bytes = drain ? 0 : std::uint64_t(count) * 2 * 128 * 2 * 2;
    header.wire_bytes = 512 + header.payload_bytes;
    header.head_count = drain ? 0 : 2;
    header.token_first = first;
    header.token_count = count;
    header.batch_count = drain ? 0 : 1;
    std::vector<std::uint8_t> result(header.wire_bytes, 0);
    std::memcpy(result.data(), &header, sizeof(header));
    for (std::size_t offset = 512; offset < result.size(); offset++)
        result[offset] = static_cast<std::uint8_t>(offset % 97);
    return result;
}

static FDMKV_Buffer_t snapshot(CemuClient &client)
{
    auto bytes = client.read_range(0, 512);
    FDMKV_Buffer_t result;
    std::memcpy(&result, bytes.data(), sizeof(result));
    return result;
}

int main(int argc, char **argv)
{
    if (argc != 2 && (argc != 3 || std::strcmp(argv[2], "--sync"))) {
        std::puts("SKIP: requires isolated Guest, mounted FDM, poll service and host aggregate .so path");
        return 77;
    }
    bool synchronous = argc == 3;
    try {
        char directory[] = "/mnt/fdm0/async-kv-XXXXXX";
        require(mkdtemp(directory), "create test directory");
        std::string meta = std::string(directory) + "/meta";
        std::string data = std::string(directory) + "/data";
        CemuClient client;
        client.create_memory_ranges({{meta, 0, 1024 * 1024},
                                                 {data, 0, 16 * 1024 * 1024}}, true);
        client.load_program("async-guest-smoke", argv[1], "fdm_kv_aggregate");
        client.activate_program();
        FDMKV_BindFragmentParams_t wire = {};
        wire.slots.base.magic = CEMU_FDM_KV_BIND_MAGIC;
        wire.slots.base.version = CEMU_FDM_KV_BIND_FRAGMENT_VERSION;
        wire.slots.base.nvm_nsid = 1;
        wire.slots.base.batch_pages = 16;
        wire.slots.base.session_id = 123;
        wire.slots.base.generation = 1;
        wire.slots.base.input_bytes = 2 * 1024 * 1024;
        wire.slots.base.geometry = {1, 1, 2, 128, 1600, 8, 2, 4096, 0};
        wire.slots.input_slots = 2;
        wire.slots.transfer_protocol = CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL;
        wire.completion_policy = synchronous ? FDM_KV_COMPLETE_RECEIVED : FDM_KV_COMPLETE_CONSUMED;
        wire.window_tokens = 1600;
        wire.max_pending_commands = 65536;
        setenv("CEMU_IO_BACKEND", synchronous ? "ioctl" : "uring", 1);
        client.bind_fdm_kv_buffer(&wire, sizeof(wire), 2 * 1024 * 1024, synchronous ? 1 : 2);
        auto initial = snapshot(client);
        auto base = reinterpret_cast<std::uintptr_t>(initial.receive) - sizeof(FDMKV_Buffer_t);
        auto head_offset = reinterpret_cast<std::uintptr_t>(initial.head_states) - base;
        require(head_offset + 2 * sizeof(FDMKV_HeadState_t) <= 1024 * 1024, "head offset");
        auto prefill = packet(1, 0, 1536);
        client.write_range(1, prefill.data(), prefill.size());
        std::fill(prefill.begin(), prefill.end(), 0xff);
        auto later = packet(2, 1536, 16);
        client.write_range(1, later.data(), later.size());
        for (unsigned token = 1552; token < 1568; token++) {
            auto next = packet(token - 1549, token, 1);
            client.write_range(1, next.data(), next.size());
        }
        auto drain = packet(19, 0, 0, true);
        client.write_range(1, drain.data(), drain.size());
        auto final = snapshot(client);
        require(final.sealed && !final.failed && !final.stats.staged_pages &&
                !final.stats.inflight_blocks && final.stats.append_commands >= 18,
                "drain/statistics mismatch");
        auto metadata = client.read_range(0, 1024 * 1024);
        for (unsigned head = 0; head < 2; head++) {
            FDMKV_HeadState_t state;
            std::memcpy(&state, metadata.data() + head_offset + head * sizeof(state), sizeof(state));
            require(state.accepted == 1568, "accepted prefix mismatch");
            for (auto committed : state.committed)
                require(committed == 1568, "committed prefix mismatch");
        }
        client.release_memory_ranges();
        unlink(meta.c_str());
        unlink(data.c_str());
        rmdir(directory);
        std::puts("PASS: fragment append, committed prefix and final drain");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s (errno=%d)\n", error.what(), errno);
        return 1;
    }
}

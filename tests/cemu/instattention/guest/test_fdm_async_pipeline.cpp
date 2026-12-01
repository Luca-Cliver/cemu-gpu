#include "cemu_client.h"
#include "../../../../hw/femu/fdm_kv_buffer_abi.h"
#include "../../../../include/hw/femu/sparf_workflow_abi.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

using namespace cemu::instattention;

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

static std::vector<std::uint8_t> packet(unsigned id, unsigned first, unsigned count)
{
    FDMKV_AppendHeader_t header = {};
    header.magic = CEMU_FDM_KV_PACKET_MAGIC;
    header.version = 2;
    header.header_bytes = 512;
    header.operation = count ? FDM_KV_OP_APPEND : FDM_KV_OP_DRAIN;
    header.session_id = 4321;
    header.generation = 1;
    header.request_id = id;
    header.token_first = first;
    header.token_count = count;
    header.head_count = count ? 2 : 0;
    header.batch_count = count ? 1 : 0;
    header.payload_bytes = std::uint64_t(count) * 2 * 128 * 2 * 2;
    header.wire_bytes = 512 + header.payload_bytes;
    std::vector<std::uint8_t> bytes(header.wire_bytes, 0);
    std::memcpy(bytes.data(), &header, sizeof(header));
    for (std::size_t offset = 512 + header.payload_bytes / 2; offset < bytes.size(); offset += 2) {
        bytes[offset] = 0;
        bytes[offset + 1] = 0x3c;
    }
    return bytes;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5) {
        std::puts("SKIP: isolated Guest required: aggregate.so attention.so [--sync] [--cuda]");
        return 77;
    }
    bool synchronous = false, cuda = false;
    for (int index = 3; index < argc; index++) {
        if (!std::strcmp(argv[index], "--sync")) synchronous = true;
        else if (!std::strcmp(argv[index], "--cuda")) cuda = true;
        else return 1;
    }
    setenv("CEMU_IO_BACKEND", synchronous ? "ioctl" : "uring", 1);
    try {
        char directory[] = "/mnt/fdm0/async-pipeline-XXXXXX";
        require(mkdtemp(directory), "create directory");
        std::string root(directory);
        CemuClient kv;
        kv.create_memory_ranges({{root + "/meta", 0, 1024 * 1024},
                                 {root + "/data", 0, 16 * 1024 * 1024}}, true);
        kv.load_program("pipeline-aggregate", argv[1], "fdm_kv_aggregate");
        kv.activate_program();
        FDMKV_BindFragmentParams_t binding = {};
        binding.slots.base = {CEMU_FDM_KV_BIND_MAGIC,
            CEMU_FDM_KV_BIND_FRAGMENT_VERSION,
            1, 16, 4321, 1, 2 * 1024 * 1024, {1, 1, 2, 128, 1600, 8, 2, 4096, 0}};
        binding.slots.input_slots = 2;
        binding.slots.transfer_protocol = CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL;
        binding.completion_policy = synchronous ? FDM_KV_COMPLETE_RECEIVED : FDM_KV_COMPLETE_CONSUMED;
        binding.max_pending_commands = 65536;
        binding.window_tokens = 1600;
        kv.bind_fdm_kv_buffer(&binding, sizeof(binding), 2 * 1024 * 1024, synchronous ? 1 : 2);

        std::vector<MemoryRange> ranges;
        const unsigned sizes[] = {1024, 8192, 512, 1024, 1024, 512, 512, 512, 512, 512, 512};
        for (unsigned index = 0; index < 11; index++)
            ranges.push_back({root + "/attention" + std::to_string(index), 0, sizes[index]});
        CemuClient attention;
        attention.create_memory_ranges(ranges, true);
        attention.load_program("pipeline-attention", argv[2], "sparf_attention",
                               cuda ? ProgramTarget::CudaDevicePointer : ProgramTarget::Host);
        attention.activate_program();
        if (!synchronous) attention.enable_async_attention();
        auto prefill = packet(1, 0, 1536);
        kv.write_range(1, prefill.data(), prefill.size());
        std::fill(prefill.begin(), prefill.end(), 0xff);
        for (unsigned step = 0; step < 16; step++) {
            auto append = packet(step + 2, 1536 + step, 1);
            kv.write_range(1, append.data(), append.size());
            std::fill(append.begin(), append.end(), 0xff);
            std::vector<std::uint16_t> query(256, 0), mean(256, 0x3c00);
            attention.write_range(0, query.data(), 512);
            attention.write_range(4, mean.data(), 512);
            std::fill(mean.begin(), mean.end(), 0);
            struct Metadata {
                cemu_sparf_workflow_header header;
                cemu_sparf_fdm_binding binding;
            } metadata = {};
            metadata.header.version = 3;
            metadata.header.flags = CEMU_SPARF_WORKFLOW_GROUPED | CEMU_SPARF_WORKFLOW_FDM;
            metadata.header.dtype = 2;
            metadata.header.batch_size = 1;
            metadata.header.num_query_heads = 2;
            metadata.header.num_kv_heads = 2;
            metadata.header.head_dim = 128;
            metadata.header.max_seq_len = 1600;
            metadata.header.valid_tokens = 1537 + step;
            metadata.header.top_r = 1;
            metadata.header.top_k = 1;
            metadata.header.scale = 1;
            metadata.binding = {4321, 1, 0, 1};
            ExecuteOptions options;
            options.cparam1 = CEMU_SPARF_WORKFLOW_COMMAND;
            require(attention.execute(options, &metadata, sizeof(metadata)) == 256, "Attention result");
            auto output = attention.read_range(9, 512);
            for (unsigned index = 0; index < 256; index++) {
                std::uint16_t value;
                std::memcpy(&value, output.data() + index * 2, 2);
                require(value == 0x3c00, "Attention numerical mismatch / stale input");
            }
        }
        attention.release_memory_ranges();
        auto drain = packet(18, 0, 0);
        kv.write_range(1, drain.data(), drain.size());
        auto bytes = kv.read_range(0, 512);
        FDMKV_Buffer_t final;
        std::memcpy(&final, bytes.data(), sizeof(final));
        require(final.sealed && !final.failed && final.stats.append_commands >= 17 &&
                final.stats.appended_head_tokens == 2 * (1536 + 16) &&
                final.stats.write_bytes && final.stats.read_bytes &&
                !final.stats.staged_pages && !final.stats.inflight_blocks, "pipeline drain/statistics");
        kv.release_memory_ranges();
        for (const auto &range : ranges) unlink(range.path.c_str());
        unlink((root + "/meta").c_str());
        unlink((root + "/data").c_str());
        rmdir(root.c_str());
        std::puts(synchronous ? "PASS: synchronous production client Prefill + 16 Decode + NAND read/write + drain" :
            "PASS: asynchronous production client Prefill + 16 Decode + Q/mean generations + NAND read/write + drain");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace cemu::instattention {

struct PackedKv {
    std::shared_ptr<void> owner;
    std::size_t payload_bytes;
    std::size_t wire_bytes;
    std::uint8_t *data() const {
        return static_cast<std::uint8_t *>(owner.get()) + 4096 - 512;
    }
};

class KvPacketPool {
    struct Slot {
        std::shared_ptr<void> base;
        std::size_t capacity = 0;
    };
    using Allocate = std::shared_ptr<void> (*)(std::size_t);
    std::vector<Slot> slots_;
    std::mutex mutex_;
    Allocate allocate_;

    static std::shared_ptr<void> allocate_aligned(std::size_t bytes)
    {
        void *base = nullptr;
        const int error = posix_memalign(&base, 4096, bytes);
        if (error) throw std::system_error(error, std::generic_category(), "KV source buffer");
        return {base, std::free};
    }

public:
    explicit KvPacketPool(std::size_t slots, Allocate allocate = allocate_aligned)
        : slots_(slots), allocate_(allocate) {}

    PackedKv reserve(std::size_t tokens, std::size_t heads, std::size_t row_bytes)
    {
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        if (!tokens || !heads || !row_bytes ||
            heads > limit / tokens || tokens * heads > (limit - 4607) / 2 / row_bytes)
            throw std::invalid_argument("invalid KV payload shape");
        const auto plane = tokens * heads * row_bytes;
        const auto wire = (512 + 2 * plane + 511) / 512 * 512;
        // 只复用无人持有的槽；异步 Request 在 CQE 前持有同一个 owner。
        std::unique_lock<std::mutex> guard(mutex_);
        auto slot = std::find_if(slots_.begin(), slots_.end(), [](const Slot &entry) {
            return entry.base.use_count() <= 1;
        });
        if (slot == slots_.end()) throw std::logic_error("all KV source buffers in use");
        if (slot->capacity < wire) {
            slot->base = allocate_(wire + 4096 - 512);
            slot->capacity = wire;
        }
        PackedKv packet{slot->base, 2 * plane, wire};
        guard.unlock();
        std::memset(packet.data() + 512 + 2 * plane, 0, wire - 512 - 2 * plane);
        return packet;
    }

    PackedKv pack(const void *keys, const void *values, std::size_t tokens,
                  std::size_t heads, std::size_t row_bytes)
    {
        if (!keys || !values) throw std::invalid_argument("missing KV source");
        auto packet = reserve(tokens, heads, row_bytes);
        const auto plane = packet.payload_bytes / 2;
        auto *payload = packet.data() + 512;
        auto transpose = [&](const void *source, std::uint8_t *dest) {
            if (tokens == 1 || heads == 1) {
                std::memcpy(dest, source, plane);
                return;
            }
            auto *src = static_cast<const std::uint8_t *>(source);
            for (std::size_t head = 0; head < heads; ++head)
                for (std::size_t token = 0; token < tokens; ++token)
                    std::memcpy(dest + (head * tokens + token) * row_bytes,
                                src + (token * heads + head) * row_bytes, row_bytes);
        };
        transpose(keys, payload);
        transpose(values, payload + plane);
        return packet;
    }
};

}

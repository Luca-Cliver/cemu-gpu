#ifndef CEMU_INSTATTENTION_OWNED_WRITE_BUFFER_H
#define CEMU_INSTATTENTION_OWNED_WRITE_BUFFER_H

#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cemu::instattention {

struct FreeWriteBuffer {
    void operator()(void *address) const noexcept { std::free(address); }
};

using WriteBufferOwner = std::unique_ptr<void, FreeWriteBuffer>;

class OwnedWriteBuffer {
public:
    OwnedWriteBuffer(const void *source, std::size_t source_bytes, std::size_t wire_bytes,
                     std::size_t prefix_bytes = 0, std::size_t page_bytes = 4096)
    {
        if (!source || !source_bytes || source_bytes > wire_bytes ||
            page_bytes < 4096 || (page_bytes & (page_bytes - 1)) ||
            prefix_bytes >= page_bytes || prefix_bytes > source_bytes || prefix_bytes % 512) {
            throw std::invalid_argument("invalid owned write buffer layout");
        }
        std::size_t shift = prefix_bytes ? page_bytes - prefix_bytes : 0;
        if (wire_bytes > std::numeric_limits<std::size_t>::max() - shift) {
            throw std::overflow_error("owned write buffer size overflow");
        }
        void *base = nullptr;
        int status = posix_memalign(&base, page_bytes, wire_bytes + shift);
        if (status) {
            throw std::system_error(status, std::generic_category(), "owned write allocation");
        }
        owner_.reset(base);
        data_ = static_cast<std::uint8_t *>(base) + shift;
        // 复用唯一一次源复制；不预先清零随后马上被覆盖的大块 KV。
        std::memcpy(data_, source, source_bytes);
        std::memset(data_ + source_bytes, 0, wire_bytes - source_bytes);
    }

    void *data() const noexcept { return data_; }
    WriteBufferOwner release_owner() noexcept { return std::move(owner_); }

private:
    WriteBufferOwner owner_;
    std::uint8_t *data_ = nullptr;
};

}

#endif

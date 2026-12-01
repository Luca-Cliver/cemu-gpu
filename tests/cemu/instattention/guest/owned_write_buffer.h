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

inline WriteBufferOwner allocate_write_buffer(std::size_t bytes, std::size_t alignment)
{
    void *base = nullptr;
    int status = posix_memalign(&base, alignment, bytes);
    if (status)
        throw std::system_error(status, std::generic_category(), "owned write allocation");
    return WriteBufferOwner(base);
}

inline WriteBufferOwner make_attention_write_buffer(const void *header, std::size_t header_bytes,
                                                    const void *payload, std::size_t payload_bytes,
                                                    std::size_t wire_bytes)
{
    constexpr std::size_t payload_offset = 512;
    if (!header || header_bytes > payload_offset || !payload || wire_bytes < payload_offset ||
        payload_bytes > wire_bytes - payload_offset)
        throw std::invalid_argument("invalid Attention write buffer layout");
    auto owner = allocate_write_buffer(wire_bytes, 4096);
    auto *data = static_cast<std::uint8_t *>(owner.get());
    // 直接填最终的 DMA 源缓冲区，只清零头部和有效载荷以外的填充。
    std::memcpy(data, header, header_bytes);
    std::memset(data + header_bytes, 0, payload_offset - header_bytes);
    std::memcpy(data + payload_offset, payload, payload_bytes);
    std::memset(data + payload_offset + payload_bytes, 0, wire_bytes - payload_offset - payload_bytes);
    return owner;
}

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
        owner_ = allocate_write_buffer(wire_bytes + shift, page_bytes);
        data_ = static_cast<std::uint8_t *>(owner_.get()) + shift;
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

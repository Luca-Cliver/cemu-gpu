#include "owned_write_buffer.h"
#include <cstdio>
#include <vector>

#define CHECK(expression) do { \
    if (!(expression)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

using cemu::instattention::OwnedWriteBuffer;
using cemu::instattention::WriteBufferOwner;

template <typename Exception, typename Function>
static void rejects(Function function)
{
    try {
        function();
    } catch (const Exception &) {
        return;
    }
    CHECK(false);
}

static void check_layout(std::size_t page, std::size_t prefix)
{
    std::vector<std::uint8_t> source(512 + 20480 - 13);
    for (std::size_t index = 0; index < source.size(); index++) {
        source[index] = index % 251;
    }
    WriteBufferOwner owner;
    const std::uint8_t *view;
    {
        OwnedWriteBuffer buffer(source.data(), source.size(), 512 + 20480, prefix, page);
        view = static_cast<const std::uint8_t *>(buffer.data());
        CHECK((reinterpret_cast<std::uintptr_t>(view) + prefix) % page == 0);
        CHECK(std::memcmp(view, source.data(), source.size()) == 0);
        for (std::size_t index = source.size(); index < 512 + 20480; index++) {
            CHECK(view[index] == 0);
        }
        owner = buffer.release_owner();
        CHECK(owner);
        CHECK(reinterpret_cast<std::uintptr_t>(owner.get()) % page == 0);
        CHECK(view == static_cast<const std::uint8_t *>(owner.get()) + (prefix ? page - prefix : 0));
    }
    // 模拟提交栈退出及调用方重用源数据，完成方仍独占有效副本。
    source.assign(source.size(), 0xff);
    CHECK(view[0] == 0 && view[1] == 1);
    owner.reset();
}

int main()
{
    check_layout(4096, 0);
    check_layout(4096, 512);
    check_layout(8192, 512);
    std::uint8_t data[512] = {};
    rejects<std::invalid_argument>([&] { OwnedWriteBuffer buffer(nullptr, 512, 512); });
    rejects<std::invalid_argument>([&] { OwnedWriteBuffer buffer(data, 512, 511); });
    rejects<std::invalid_argument>([&] { OwnedWriteBuffer buffer(data, 512, 512, 1); });
    rejects<std::invalid_argument>([&] { OwnedWriteBuffer buffer(data, 512, 512, 4096); });
    rejects<std::invalid_argument>([&] { OwnedWriteBuffer buffer(data, 512, 512, 0, 6000); });
    rejects<std::overflow_error>([&] {
        OwnedWriteBuffer buffer(data, 512, std::numeric_limits<std::size_t>::max(), 512);
    });
    std::puts("PASS: owned base/view, aligned KV start, tail padding and completion ownership");
}

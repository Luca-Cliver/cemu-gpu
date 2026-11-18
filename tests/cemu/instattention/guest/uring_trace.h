#ifndef CEMU_URING_TRACE_H
#define CEMU_URING_TRACE_H

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unistd.h>

namespace cemu::instattention {

// 每进程独立写文件；请求记录由 CQ 线程输出，close 显式刷新。默认不取时、不记录。
class UringTraceSink {
public:
    static UringTraceSink &get()
    {
        static UringTraceSink sink;
        return sink;
    }
    bool enabled() const { return file_ != nullptr; }
    std::unique_lock<std::mutex> lock() { return std::unique_lock<std::mutex>(mutex_); }
    std::uint64_t next_id() { return next_.fetch_add(1, std::memory_order_relaxed); }
    FILE *file() { ++records_; return file_; }
    void check() { if (std::ferror(file_)) failed_ = true; }
    void checkpoint()
    {
        auto guard = lock();
        if (!file_) return;
        std::fprintf(file_, "{\"type\":\"checkpoint\",\"records\":%llu,\"issued\":%llu,\"write_errors\":%s}\n",
            static_cast<unsigned long long>(records_),
            static_cast<unsigned long long>(next_.load() - 1), failed_ ? "true" : "false");
        if (std::fflush(file_)) failed_ = true;
    }
    ~UringTraceSink()
    {
        if (file_) {
            std::fprintf(file_, "{\"type\":\"end\",\"records\":%llu,\"issued\":%llu,\"write_errors\":%s}\n",
                static_cast<unsigned long long>(records_),
                static_cast<unsigned long long>(next_.load() - 1), failed_ ? "true" : "false");
            if (std::fclose(file_)) std::fputs("CEMU io_uring trace flush failed\n", stderr);
        }
    }
private:
    UringTraceSink()
    {
        const char *prefix = std::getenv("CEMU_URING_TRACE");
        if (!prefix || !*prefix) return;
        std::string path = std::string(prefix) + "." + std::to_string(getpid()) + ".jsonl";
        file_ = std::fopen(path.c_str(), "wx");
        if (!file_) throw std::runtime_error("cannot create io_uring trace: " + path);
        std::setvbuf(file_, nullptr, _IOFBF, 65536);
        std::fprintf(file_, "{\"type\":\"header\",\"version\":1,\"pid\":%ld,"
            "\"clock\":\"CLOCK_MONOTONIC\",\"submission_mode\":\"caller_direct\"}\n", static_cast<long>(getpid()));
    }
    FILE *file_ = nullptr;
    std::atomic<std::uint64_t> next_{1};
    std::uint64_t records_ = 0;
    bool failed_ = false;
    std::mutex mutex_;
};

struct UringTrace {
    std::uint64_t id = 0, created = 0, ready = 0, queued = 0, sqe = 0;
    std::uint64_t submit_begin = 0, submit_end = 0, cqe = 0, released = 0;
    const char *payload_kind = "unclassified";
    std::uint64_t session = 0, packet = 0, generation = 0;

    UringTrace()
    {
        if (UringTraceSink::get().enabled()) {
            id = UringTraceSink::get().next_id();
            stamp(created);
        }
    }
    void stamp(std::uint64_t &destination) const
    {
        if (!id) return;
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        destination = std::uint64_t(now.tv_sec) * 1000000000 + now.tv_nsec;
    }
    void classify(const void *data, std::size_t bytes)
    {
        if (!id || !data || bytes < 32) return;
        const auto *source = static_cast<const unsigned char *>(data);
        auto integer = [source](unsigned offset, unsigned length) {
            std::uint64_t value = 0;
            for (unsigned index = 0; index < length; index++) value |= std::uint64_t(source[offset + index]) << (8 * index);
            return value;
        };
        if (bytes >= 88 && integer(0, 4) == 0x31564b46 && integer(8, 4) == 512) {
            payload_kind = integer(12, 4) == 2 ? "kv_drain" : "kv_append";
            session = integer(16, 8);
            generation = integer(24, 8);
            packet = integer(32, 8);
        } else if (integer(0, 4) == 0x31494146 && integer(4, 4) == 1) {
            payload_kind = integer(24, 4) == 0 ? "query" : integer(24, 4) == 4 ? "mean" : "unclassified";
            generation = integer(8, 8);
        }
    }
    void record(const char *operation, int fd, std::uint64_t bytes, std::uint64_t offset,
                int status, bool error, bool owned) const
    {
        if (!id) return;
        auto &sink = UringTraceSink::get();
        auto guard = sink.lock();
        std::fprintf(sink.file(), "{\"type\":\"request\",\"id\":%llu,\"operation\":\"%s\","
            "\"fd\":%d,\"bytes\":%llu,\"offset\":%llu,\"status\":%d,\"exception\":%s,"
            "\"payload_kind\":\"%s\",\"session\":%llu,\"packet_id\":%llu,\"generation\":%llu,"
            "\"owned_source\":%s,\"created_ns\":%llu,\"ready_ns\":%llu,\"queued_ns\":%llu,"
            "\"sqe_ns\":%llu,\"submit_begin_ns\":%llu,\"submit_end_ns\":%llu,"
            "\"cqe_ns\":%llu,\"released_ns\":%llu}\n",
            static_cast<unsigned long long>(id), operation, fd,
            static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(offset), status,
            error ? "true" : "false", payload_kind,
            static_cast<unsigned long long>(session), static_cast<unsigned long long>(packet),
            static_cast<unsigned long long>(generation), owned ? "true" : "false",
            static_cast<unsigned long long>(created), static_cast<unsigned long long>(ready),
            static_cast<unsigned long long>(queued), static_cast<unsigned long long>(sqe),
            static_cast<unsigned long long>(submit_begin), static_cast<unsigned long long>(submit_end),
            static_cast<unsigned long long>(cqe), static_cast<unsigned long long>(released));
        sink.check();
    }
};
}
#endif

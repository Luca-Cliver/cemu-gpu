#ifndef CEMU_INSTATTENTION_IO_TRANSPORT_H
#define CEMU_INSTATTENTION_IO_TRANSPORT_H

#include <cstddef>
#include <cstdint>
#include <future>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
#include <linux/nvme_ioctl.h>
#include <sys/types.h>

namespace cemu::instattention {

constexpr unsigned kUringDepth = 64;

struct NvmeCompletion {
    int status;
    std::uint64_t result;
};

class UringNvmeRequest {
public:
    UringNvmeRequest(std::shared_future<NvmeCompletion> completion,
                     std::shared_ptr<std::vector<std::uint8_t>> data);
    bool done() const;
    NvmeCompletion result() const;
    const std::vector<std::uint8_t> &data() const;

private:
    std::shared_future<NvmeCompletion> completion_;
    std::shared_ptr<std::vector<std::uint8_t>> data_;
};

UringNvmeRequest uring_submit_nvme(int descriptor, const nvme_passthru_cmd &command,
                                  std::vector<std::uint8_t> payload);
std::size_t uring_wait_any(const std::vector<UringNvmeRequest> &requests);

class UringWriteRequest {
public:
    UringWriteRequest(std::shared_future<NvmeCompletion> completion, std::size_t size);
    bool done() const;
    std::size_t result() const;

private:
    std::shared_future<NvmeCompletion> completion_;
    std::size_t size_;
};

// prefix_bytes 只调整源布局，不启用片段协议；默认为旧路径的页对齐提交地址。
UringWriteRequest uring_submit_write(int descriptor, const void *data, std::size_t size,
                                    std::uint64_t offset, std::size_t prefix_bytes = 0,
                                    std::shared_ptr<void> source_owner = {});

class UringWriteQueue {
public:
    UringWriteQueue();
    UringWriteQueue(std::size_t max_requests, std::size_t max_bytes);
    ~UringWriteQueue();
    UringWriteQueue(const UringWriteQueue &) = delete;
    UringWriteQueue &operator=(const UringWriteQueue &) = delete;
    void submit(int descriptor, const void *data, std::size_t size, std::uint64_t offset,
                std::size_t prefix_bytes = 0, std::shared_ptr<void> source_owner = {});
    void reap();
    void drain();

private:
    struct Pending {
        UringWriteRequest request;
        std::size_t bytes;
    };
    void reap_locked();
    void wait_locked();
    std::mutex mutex_;
    std::deque<Pending> pending_;
    std::exception_ptr failure_;
    std::size_t bytes_ = 0;
    const std::size_t max_requests_;
    const std::size_t max_bytes_;
};

bool use_io_uring();
bool io_uring_available();
void uring_flush_trace() noexcept;
int uring_execute(int descriptor, nvme_passthru_cmd &command);
ssize_t uring_read(int descriptor, void *data, std::size_t size, std::uint64_t offset);
ssize_t uring_write(int descriptor, const void *data, std::size_t size, std::uint64_t offset);
ssize_t uring_copy(int source, int destination, std::size_t size,
                   std::uint64_t source_offset, std::uint64_t destination_offset);

}

#endif

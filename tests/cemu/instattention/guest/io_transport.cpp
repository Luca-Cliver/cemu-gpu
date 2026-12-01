#include "io_transport.h"
#include "owned_write_buffer.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef CEMU_HAVE_URING
#include "uring_trace.h"
#include <liburing.h>
#include <algorithm>
#include <deque>
#include <fcntl.h>
#include <future>
#include <memory>
#include <poll.h>
#include <sys/eventfd.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#endif

namespace cemu::instattention {

namespace {
std::mutex completion_mutex;
std::condition_variable completion_ready;
}

UringNvmeRequest::UringNvmeRequest(std::shared_future<NvmeCompletion> completion,
                                  std::shared_ptr<std::vector<std::uint8_t>> data)
    : completion_(std::move(completion)), data_(std::move(data)) {}

bool UringNvmeRequest::done() const
{
    return completion_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

NvmeCompletion UringNvmeRequest::result() const
{
    auto completion = completion_.get();
    if (completion.status < 0)
        throw std::system_error(-completion.status, std::generic_category(), "io_uring completion");
    return completion;
}

const std::vector<std::uint8_t> &UringNvmeRequest::data() const { return *data_; }

std::size_t uring_wait_any(const std::vector<UringNvmeRequest> &requests)
{
    if (requests.empty()) throw std::invalid_argument("cannot wait on an empty request list");
    std::size_t ready = 0;
    std::unique_lock<std::mutex> guard(completion_mutex);
    completion_ready.wait(guard, [&] {
        for (ready = 0; ready < requests.size(); ++ready)
            if (requests[ready].done()) return true;
        return false;
    });
    return ready;
}

UringWriteRequest::UringWriteRequest(std::shared_future<NvmeCompletion> completion,
                                    std::size_t size)
    : completion_(std::move(completion)), size_(size) {}

bool UringWriteRequest::done() const
{
    return completion_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

std::size_t UringWriteRequest::result() const
{
    auto completion = completion_.get();
    if (completion.status < 0)
        throw std::system_error(-completion.status, std::generic_category(), "io_uring write");
    if (static_cast<std::size_t>(completion.status) != size_)
        throw std::runtime_error("incomplete io_uring packet write; do not retry a partial packet");
    return size_;
}

UringWriteQueue::UringWriteQueue() : max_requests_(0), max_bytes_(0) {}

UringWriteQueue::UringWriteQueue(std::size_t max_requests, std::size_t max_bytes)
    : max_requests_(max_requests), max_bytes_(max_bytes)
{
    if (!max_requests || !max_bytes)
        throw std::invalid_argument("async write queue requires nonzero request and byte budgets");
}

UringWriteQueue::~UringWriteQueue()
{
    try { drain(); } catch (...) {}
}

void UringWriteQueue::reap_locked()
{
    for (auto entry = pending_.begin(); entry != pending_.end();) {
        if (!entry->request.done()) {
            ++entry;
            continue;
        }
        try { entry->request.result(); }
        catch (...) { if (!failure_) failure_ = std::current_exception(); }
        bytes_ -= entry->bytes;
        entry = pending_.erase(entry);
    }
}

void UringWriteQueue::wait_locked()
{
    std::unique_lock<std::mutex> guard(completion_mutex);
    completion_ready.wait(guard, [this] {
        for (const auto &entry : pending_)
            if (entry.request.done()) return true;
        return pending_.empty();
    });
}

void UringWriteQueue::submit(int descriptor, const void *data, std::size_t size,
                             std::uint64_t offset, std::size_t prefix_bytes,
                             std::shared_ptr<void> source_owner)
{
    if (!data || !size || (max_requests_ && size > max_bytes_))
        throw std::invalid_argument("async write exceeds source buffer budget");
    std::lock_guard<std::mutex> guard(mutex_);
    reap_locked();
    // KV 只跟踪完成和错误，准入由 FDMFS 控制；Attention 输入保留自己的预算。
    while (max_requests_ && !failure_ &&
           (pending_.size() >= max_requests_ || size > max_bytes_ - bytes_)) {
        wait_locked();
        reap_locked();
    }
    if (failure_) std::rethrow_exception(failure_);
    auto request = uring_submit_write(descriptor, data, size, offset, prefix_bytes, std::move(source_owner));
    try {
        pending_.push_back({request, size});
    } catch (...) {
        // 已提交后队列记账分配失败也必须等 DMA 结束，不能遗失这笔请求。
        auto failure = std::current_exception();
        try { request.result(); } catch (...) {}
        failure_ = failure;
        std::rethrow_exception(failure);
    }
    bytes_ += size;
}

void UringWriteQueue::reap()
{
    std::unique_lock<std::mutex> guard(mutex_, std::try_to_lock);
    if (!guard.owns_lock()) return;
    reap_locked();
    if (failure_) std::rethrow_exception(failure_);
}

void UringWriteQueue::drain()
{
    std::lock_guard<std::mutex> guard(mutex_);
    while (!pending_.empty()) {
        wait_locked();
        reap_locked();
    }
    if (failure_) std::rethrow_exception(failure_);
}

bool use_io_uring()
{
    const char *backend = std::getenv("CEMU_IO_BACKEND");
    if (!backend || std::strcmp(backend, "ioctl") == 0) return false;
    if (std::strcmp(backend, "uring") != 0)
        throw std::invalid_argument("CEMU_IO_BACKEND must be ioctl or uring");
    if (!io_uring_available())
        throw std::runtime_error("io_uring backend unavailable: rebuild with liburing >= 2.2 and NVMe uring headers");
    return true;
}

bool io_uring_available()
{
#ifdef CEMU_HAVE_URING
    return true;
#else
    return false;
#endif
}

void uring_flush_trace() noexcept
{
#ifdef CEMU_HAVE_URING
    try { UringTraceSink::get().checkpoint(); }
    catch (...) { std::fputs("CEMU io_uring trace checkpoint failed\n", stderr); }
#endif
}

#ifdef CEMU_HAVE_URING
namespace {

enum class Operation { Execute, Read, Write, Copy };

using Completion = NvmeCompletion;

struct Request {
    UringTrace trace;
    Operation operation;
    int original_descriptor;
    int descriptor = -1;
    int source = -1;
    void *data = nullptr;
    std::shared_ptr<std::vector<std::uint8_t>> owned_data;
    WriteBufferOwner owned_write;
    std::shared_ptr<void> source_owner;
    std::size_t size;
    std::uint64_t offset = 0;
    std::uint64_t source_offset = 0;
    nvme_uring_cmd command = {};
    bool force_async = false;
    bool submitted = false;
    std::promise<Completion> promise;

    void trace_finish(int status, bool error)
    {
        bool owned = bool(owned_write) || bool(source_owner);
        // CQ 已观察到（或提交前失败），此时释放源内存安全；然后才发布 Future。
        owned_write.reset();
        source_owner.reset();
        trace.stamp(trace.released);
        const char *name = operation == Operation::Execute ? "execute" :
            operation == Operation::Read ? "read" : operation == Operation::Write ? "write" : "copy";
        trace.record(name, original_descriptor, size, offset, status, error, owned);
    }

    void finish(Completion completion)
    {
        trace_finish(completion.status, false);
        std::lock_guard<std::mutex> guard(completion_mutex);
        promise.set_value(completion);
        completion_ready.notify_all();
    }

    void fail(std::exception_ptr error)
    {
        trace_finish(-EIO, true);
        std::lock_guard<std::mutex> guard(completion_mutex);
        promise.set_exception(error);
        completion_ready.notify_all();
    }

    Request(Operation operation, int descriptor, std::size_t size)
        : operation(operation), original_descriptor(descriptor), size(size)
    {
        if (size > INT_MAX) throw std::invalid_argument("io_uring transfer exceeds INT_MAX");
        this->descriptor = fcntl(descriptor, F_DUPFD_CLOEXEC, 0);
        if (this->descriptor < 0) throw std::system_error(errno, std::generic_category(), "dup io_uring fd");
    }

    ~Request()
    {
        if (descriptor >= 0) close(descriptor);
        if (source >= 0) close(source);
    }
};

class UringTransport {
public:
    UringTransport()
    {
        int status = io_uring_queue_init(kUringDepth, &ring_, IORING_SETUP_SQE128 | IORING_SETUP_CQE32);
        if (status < 0) throw std::system_error(-status, std::generic_category(), "io_uring_queue_init");
        wake_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (wake_ < 0) {
            int error = errno;
            io_uring_queue_exit(&ring_);
            throw std::system_error(error, std::generic_category(), "io_uring eventfd");
        }
        try {
            completion_worker_ = std::thread([this] { reap_completions(); });
        } catch (...) {
            close(wake_);
            io_uring_queue_exit(&ring_);
            throw;
        }
    }

    ~UringTransport()
    {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            stopping_ = true;
        }
        notify();
        completion_worker_.join();
        close(wake_);
    }

    std::future<Completion> submit(const std::shared_ptr<Request> &request)
    {
        request->trace.stamp(request->trace.ready);
        auto result = request->promise.get_future();
        std::unique_lock<std::mutex> guard(mutex_);
        space_.wait(guard, [this] { return failure_ || stopping_ || active_.size() < kUringDepth; });
        if (failure_) std::rethrow_exception(failure_);
        if (stopping_) throw std::runtime_error("io_uring transport is closing");
        request->trace.stamp(request->trace.queued);
        active_.emplace(request.get(), request);
        try {
            // 调用线程直接填 SQ 并提交；没有额外的待提交队列，也不等待 CQE。
            auto *entry = io_uring_get_sqe(&ring_);
            if (!entry) throw std::runtime_error("io_uring SQ exhausted despite active credit");
            prepare(entry, request.get());
            request->trace.stamp(request->trace.submit_begin);
            int status;
            do { status = io_uring_submit(&ring_); } while (status == -EINTR);
            if (status < 0) throw std::system_error(-status, std::generic_category(), "io_uring_submit");
            request->submitted = status > 0;
            if (status != 1) throw std::runtime_error("io_uring did not submit exactly one request");
            request->trace.stamp(request->trace.submit_end);
        } catch (...) {
            // SQE 已准备后不能直接释放源内存；停止新提交，由完成线程收尾 ring。
            failure_ = std::current_exception();
            guard.unlock();
            space_.notify_all();
            notify();
            result.get();
            throw;
        }
        return result;
    }

    Completion execute(const std::shared_ptr<Request> &request)
    {
        Completion completion = submit(request).get();
        if (completion.status < 0)
            throw std::system_error(-completion.status, std::generic_category(), "io_uring completion");
        return completion;
    }

private:
    void notify()
    {
        std::uint64_t signal = 1;
        while (write(wake_, &signal, sizeof(signal)) < 0 && errno == EINTR) {}
    }

    void prepare(io_uring_sqe *entry, Request *request)
    {
        std::memset(entry, 0, 128);
        switch (request->operation) {
        case Operation::Execute:
            entry->opcode = IORING_OP_URING_CMD;
            entry->cmd_op = NVME_URING_CMD_IO;
            entry->fd = request->descriptor;
            std::memcpy(entry->cmd, &request->command, sizeof(request->command));
            break;
        case Operation::Read:
            io_uring_prep_read(entry, request->descriptor, request->data, request->size, request->offset);
            break;
        case Operation::Write:
            io_uring_prep_write(entry, request->descriptor, request->data, request->size, request->offset);
            // 异步文件写直接交给 io-wq，避免先走一次必然失败的 NOWAIT 路径。
            if (request->force_async) entry->flags |= IOSQE_ASYNC;
            break;
        case Operation::Copy:
            io_uring_prep_rw(55, entry, request->descriptor, nullptr, request->size, request->offset);
            entry->splice_fd_in = request->source;
            entry->splice_off_in = request->source_offset;
            break;
        }
        io_uring_sqe_set_data(entry, request);
        request->trace.stamp(request->trace.sqe);
    }

    void reap_completions() noexcept
    {
        try {
            while (true) {
                bool completed = false;
                {
                    std::lock_guard<std::mutex> guard(mutex_);
                    if (failure_) std::rethrow_exception(failure_);
                    io_uring_cqe *event = nullptr;
                    int status;
                    while ((status = io_uring_peek_cqe(&ring_, &event)) == 0) {
                        auto *key = static_cast<Request *>(io_uring_cqe_get_data(event));
                        auto found = active_.find(key);
                        if (found == active_.end()) throw std::runtime_error("unknown io_uring completion");
                        Completion result{event->res, event->big_cqe[0]};
                        auto request = found->second;
                        request->trace.stamp(request->trace.cqe);
                        request->submitted = false;
                        io_uring_cqe_seen(&ring_, event);
                        request->finish(result);
                        active_.erase(found);
                        completed = true;
                    }
                    if (status != -EAGAIN && status != -EINTR)
                        throw std::system_error(-status, std::generic_category(), "io_uring_peek_cqe");
                    if (stopping_ && active_.empty()) break;
                }
                space_.notify_all();
                if (completed) continue;
                pollfd descriptors[2] = {{wake_, POLLIN, 0}, {ring_.ring_fd, POLLIN, 0}};
                int ready;
                do { ready = poll(descriptors, 2, -1); } while (ready < 0 && errno == EINTR);
                if (ready < 0) throw std::system_error(errno, std::generic_category(), "io_uring poll");
                if (descriptors[0].revents & POLLIN) {
                    std::uint64_t signal;
                    while (read(wake_, &signal, sizeof(signal)) < 0 && errno == EINTR) {}
                }
                if (descriptors[1].revents & (POLLERR | POLLHUP | POLLNVAL))
                    throw std::runtime_error("io_uring completion fd failed");
            }
            io_uring_queue_exit(&ring_);
        } catch (...) {
            auto failure = std::current_exception();
            {
                std::lock_guard<std::mutex> guard(mutex_);
                failure_ = failure;
            }
            space_.notify_all();
            while (std::any_of(active_.begin(), active_.end(), [](const auto &entry) {
                return entry.second->submitted;
            })) {
                io_uring_cqe *event = nullptr;
                if (io_uring_wait_cqe(&ring_, &event) < 0) {
                    usleep(1000);
                    continue;
                }
                auto found = active_.find(static_cast<Request *>(io_uring_cqe_get_data(event)));
                if (found != active_.end()) found->second->submitted = false;
                io_uring_cqe_seen(&ring_, event);
            }
            io_uring_queue_exit(&ring_);
            for (auto &entry : active_) entry.second->fail(failure);
            active_.clear();
        }
    }

    io_uring ring_ = {};
    int wake_ = -1;
    std::mutex mutex_;
    std::condition_variable space_;
    std::unordered_map<Request *, std::shared_ptr<Request>> active_;
    std::exception_ptr failure_;
    bool stopping_ = false;
    std::thread completion_worker_;
};

UringTransport &transport()
{
    static UringTransport instance;
    return instance;
}

}

UringNvmeRequest uring_submit_nvme(int descriptor, const nvme_passthru_cmd &command,
                                  std::vector<std::uint8_t> payload)
{
    if ((command.nsid != 3 && command.metadata) || command.metadata_len)
        throw std::invalid_argument("NVMe separate metadata is not supported by this transport");
    if (command.data_len != payload.size()) throw std::invalid_argument("NVMe payload length mismatch");
    auto request = std::make_shared<Request>(Operation::Execute, descriptor, payload.size());
    request->owned_data = std::make_shared<std::vector<std::uint8_t>>(std::move(payload));
    std::memcpy(&request->command, &command, offsetof(nvme_passthru_cmd, result));
    request->data = request->owned_data->empty() ? nullptr : request->owned_data->data();
    request->command.addr = reinterpret_cast<std::uint64_t>(request->data);
    return UringNvmeRequest(transport().submit(request).share(), request->owned_data);
}

int uring_execute(int descriptor, nvme_passthru_cmd &command)
{
    if ((command.nsid != 3 && command.metadata) || command.metadata_len)
        throw std::invalid_argument("NVMe separate metadata is not supported by this transport");
    if (command.data_len && !command.addr) throw std::invalid_argument("missing NVMe payload");
    auto request = std::make_shared<Request>(Operation::Execute, descriptor, command.data_len);
    static_assert(offsetof(nvme_uring_cmd, timeout_ms) == offsetof(nvme_passthru_cmd, timeout_ms));
    static_assert(sizeof(nvme_uring_cmd) == 72);
    std::memcpy(&request->command, &command, offsetof(nvme_passthru_cmd, result));
    request->data = reinterpret_cast<void *>(command.addr);
    request->command.addr = reinterpret_cast<std::uint64_t>(request->data);
    auto completion = transport().execute(request);
    command.result = static_cast<std::uint32_t>(completion.result);
    return completion.status;
}

ssize_t uring_read(int descriptor, void *data, std::size_t size, std::uint64_t offset)
{
    auto request = std::make_shared<Request>(Operation::Read, descriptor, size);
    request->data = data;
    request->offset = offset;
    auto completion = transport().execute(request);
    if (static_cast<std::size_t>(completion.status) > size) throw std::runtime_error("oversized read completion");
    return completion.status;
}

ssize_t uring_write(int descriptor, const void *data, std::size_t size, std::uint64_t offset)
{
    auto request = std::make_shared<Request>(Operation::Write, descriptor, size);
    request->data = const_cast<void *>(data);
    request->offset = offset;
    return transport().execute(request).status;
}

UringWriteRequest uring_submit_write(int descriptor, const void *data, std::size_t size,
                                    std::uint64_t offset, std::size_t prefix_bytes,
                                    std::shared_ptr<void> source_owner)
{
    if (!data || !size || size > INT_MAX || offset > INT64_MAX - size)
        throw std::invalid_argument("invalid async file write range");
    auto request = std::make_shared<Request>(Operation::Write, descriptor, size);
    if (source_owner) {
        request->data = const_cast<void *>(data);
        request->source_owner = std::move(source_owner);
    } else {
        OwnedWriteBuffer buffer(data, size, size, prefix_bytes);
        request->data = buffer.data();
        request->owned_write = buffer.release_owner();
    }
    request->trace.classify(request->data, size);
    request->offset = offset;
    request->force_async = true;
    // 请求对象同时持有对齐数据和 dup 后的 fd，调用者返回／关闭不会悬空。
    return UringWriteRequest(transport().submit(request).share(), size);
}

ssize_t uring_copy(int source, int destination, std::size_t size,
                   std::uint64_t source_offset, std::uint64_t destination_offset)
{
    auto request = std::make_shared<Request>(Operation::Copy, destination, size);
    request->source = fcntl(source, F_DUPFD_CLOEXEC, 0);
    if (request->source < 0) throw std::system_error(errno, std::generic_category(), "dup copy source");
    request->offset = destination_offset;
    request->source_offset = source_offset;
    return transport().execute(request).status;
}

#else
UringWriteRequest uring_submit_write(int, const void *, std::size_t, std::uint64_t, std::size_t,
                                     std::shared_ptr<void>)
{
    throw std::runtime_error("io_uring backend was not compiled");
}

UringNvmeRequest uring_submit_nvme(int, const nvme_passthru_cmd &, std::vector<std::uint8_t>)
{
    throw std::runtime_error("io_uring backend was not compiled");
}

int uring_execute(int, nvme_passthru_cmd &)
{
    throw std::runtime_error("io_uring backend was not compiled");
}
ssize_t uring_read(int, void *, std::size_t, std::uint64_t)
{
    throw std::runtime_error("io_uring backend was not compiled");
}
ssize_t uring_write(int, const void *, std::size_t, std::uint64_t)
{
    throw std::runtime_error("io_uring backend was not compiled");
}
ssize_t uring_copy(int, int, std::size_t, std::uint64_t, std::uint64_t)
{
    throw std::runtime_error("io_uring backend was not compiled");
}
#endif

}

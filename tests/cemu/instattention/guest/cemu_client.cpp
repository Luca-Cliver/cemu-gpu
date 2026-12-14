#include "cemu_client.h"
#include "io_transport.h"
#include "owned_write_buffer.h"
#include "kv_packet_pool.h"

#include "../../cemu_ioctl.h"
#include "../../util.h"
#include "../../../../hw/femu/fdm_kv_buffer_abi.h"
#include "../../../../hw/femu/fdm_kv_fragment.h"
#include "../../../../hw/femu/fdm_attention_io_abi.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <linux/nvme_ioctl.h>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace cemu::instattention {

struct AsyncAttentionWrites {
    UringWriteQueue queue;
    std::uint64_t generation = 1;
    unsigned submitted = 0;
    bool failed = false;
    explicit AsyncAttentionWrites(std::size_t bytes) : queue(2, bytes) {}
};

struct KvWrites {
    FDMKV_BindParams_t base;
    std::size_t write_limit;
    UringWriteQueue queue;
    std::mutex mutex;
    std::vector<std::uint64_t> submitted;
    bool sealed = false;
    bool asynchronous = true;
    bool failed = false;

    KvWrites(const FDMKV_BindParams_t &params, std::size_t bytes, bool async)
        : base(params), write_limit(bytes),
          submitted(static_cast<std::size_t>(base.geometry.batches) * base.geometry.layers *
                    base.geometry.heads, 0), asynchronous(async) {}

    void submit(int fd, const void *data, std::size_t size, std::uint64_t offset,
                std::shared_ptr<void> owner = {})
    {
        std::lock_guard<std::mutex> guard(mutex);
        FDMKV_AppendHeader_t packet;
        if (size < 512 || size % 512 || size > write_limit)
            throw std::invalid_argument("invalid KV packet size");
        std::memcpy(&packet, data, sizeof(packet));
        const auto &geometry = base.geometry;
        const bool mapped = packet.version == CEMU_FDM_KV_PACKET_ROWS_VERSION;
        std::uint32_t rows[CEMU_FDM_KV_DECODE_MAX_ROWS][2];
        if (mapped) {
            if (packet.operation != FDM_KV_OP_APPEND || packet.token_count != 1 ||
                !packet.batch_count || packet.batch_count > CEMU_FDM_KV_DECODE_MAX_ROWS)
                throw std::invalid_argument("invalid Decode row table");
            std::memcpy(rows, static_cast<const char *>(data) + sizeof(packet),
                        packet.batch_count * sizeof(rows[0]));
            if (rows[0][0] != packet.batch || rows[0][1] != packet.token_first)
                throw std::invalid_argument("invalid first Decode row");
        }
        if (sealed || failed || packet.magic != CEMU_FDM_KV_PACKET_MAGIC ||
            (!mapped && packet.version != CEMU_FDM_KV_LAYER_PACKET_VERSION) || packet.header_bytes != 512 ||
            packet.session_id != base.session_id || packet.generation != base.generation ||
            packet.wire_bytes != size || !packet.request_id)
            throw std::invalid_argument("invalid KV packet identity");
        const bool drain = packet.operation == FDM_KV_OP_DRAIN;
        if (drain) {
            if (size != 512 || packet.payload_bytes || packet.batch || packet.layer ||
                packet.head_first || packet.head_count || packet.token_first ||
                packet.token_count || packet.batch_count)
                throw std::invalid_argument("invalid KV drain");
        } else {
            if (packet.operation != FDM_KV_OP_APPEND || !packet.batch_count ||
                packet.batch >= geometry.batches || packet.batch_count > geometry.batches - (mapped ? 0 : packet.batch) ||
                packet.layer >= geometry.layers || !packet.head_count || packet.head_first >= geometry.heads ||
                packet.head_count > geometry.heads - packet.head_first || !packet.token_count ||
                packet.token_first >= geometry.max_tokens || packet.token_count > geometry.max_tokens - packet.token_first ||
                packet.payload_bytes > size - 512 || size - 512 - packet.payload_bytes >= 512 ||
                packet.payload_bytes != static_cast<std::uint64_t>(packet.batch_count) * packet.head_count *
                    packet.token_count * 2 * geometry.head_dim * geometry.element_bytes)
                throw std::invalid_argument("invalid KV coordinates/payload");
            // 限制提交前沿，不限制设备到达顺序：补洞包必须先进入提交序列。
            for (std::uint32_t row = 0; row < packet.batch_count; ++row) {
                auto batch = mapped ? rows[row][0] : packet.batch + row;
                auto token = mapped ? rows[row][1] : packet.token_first;
                if (mapped) {
                    if (batch >= geometry.batches || token >= geometry.max_tokens)
                        throw std::invalid_argument("Decode row outside geometry");
                    for (std::uint32_t prev = 0; prev < row; ++prev)
                        if (batch == rows[prev][0]) throw std::invalid_argument("duplicate Decode slot");
                }
                for (std::uint32_t head = packet.head_first; head < packet.head_first + packet.head_count; ++head)
                    if (submitted[(static_cast<std::size_t>(batch) * geometry.layers + packet.layer) * geometry.heads + head] != token)
                        throw std::invalid_argument("KV write must extend each stream's submitted prefix");
            }
        }
        FDMKV_FragmentHeader control;
        if (drain) {
            control = {};
            control.magic = CEMU_FDM_KV_FRAGMENT_MAGIC;
            control.version = CEMU_FDM_KV_FRAGMENT_VERSION;
            control.header_bytes = 512;
            control.operation = FDM_KV_OP_DRAIN;
            control.session_id = base.session_id;
            control.generation = base.generation;
            data = &control;
        }
        try {
            // 关闭入口再等 CQ；控制写仍走标准文件 I/O，直到设备最终 sealed 才返回。
            if (drain) {
                sealed = true;
                queue.drain();
            }
            if (asynchronous) {
                queue.submit(fd, data, size, offset, 512, std::move(owner));
            } else {
                std::optional<OwnedWriteBuffer> copy;
                if (!owner) {
                    copy.emplace(data, size, size, 512);
                    data = copy->data();
                }
                ssize_t result;
                do {
                    result = ::pwrite(fd, data, size, static_cast<off_t>(offset));
                } while (result < 0 && errno == EINTR);
                if (result < 0)
                    throw std::system_error(errno, std::generic_category(), "fragment pwrite");
                if (static_cast<std::size_t>(result) != size)
                    throw std::runtime_error("short fragment pwrite; session cannot be retried");
            }
            if (drain) queue.drain();
        } catch (...) {
            failed = true;
            throw;
        }
        if (drain) {
            return;
        } else {
            for (std::uint32_t row = 0; row < packet.batch_count; ++row) {
                auto batch = mapped ? rows[row][0] : packet.batch + row;
                for (std::uint32_t head = packet.head_first; head < packet.head_first + packet.head_count; ++head)
                    submitted[(static_cast<std::size_t>(batch) * geometry.layers + packet.layer) * geometry.heads + head] += packet.token_count;
            }
        }
    }
};

namespace {

constexpr std::size_t kIoAlignment = 4096;
constexpr std::size_t kBlockAlignment = 512;

class ProfileClock {
public:
    explicit ProfileClock(IoProfile *profile) : profile_(profile)
    {
        if (profile_) {
            *profile_ = {};
            previous_ = std::chrono::steady_clock::now();
        }
    }

    void mark(std::uint64_t IoProfile::*field)
    {
        if (profile_) {
            const int saved_errno = errno;
            const auto now = std::chrono::steady_clock::now();
            profile_->*field = std::chrono::duration_cast<std::chrono::nanoseconds>(now - previous_).count();
            previous_ = now;
            errno = saved_errno;
        }
    }

private:
    IoProfile *profile_;
    std::chrono::steady_clock::time_point previous_;
};

[[noreturn]] void throw_system_error(const std::string &operation)
{
    const int error = errno;
    throw std::runtime_error(operation + ": " + std::strerror(error));
}

std::size_t round_up(std::size_t value, std::size_t alignment)
{
    if (value == 0) {
        return 0;
    }
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("aligned size overflow");
    }
    return (value + alignment - 1) / alignment * alignment;
}

class AlignedBuffer {
public:
    explicit AlignedBuffer(std::size_t size) : size_(size)
    {
        if (size_ == 0) {
            return;
        }
        const int result = posix_memalign(&data_, kIoAlignment, size_);
        if (result != 0) {
            throw std::runtime_error("posix_memalign: " +
                                     std::string(std::strerror(result)));
        }
        std::memset(data_, 0, size_);
    }

    ~AlignedBuffer()
    {
        std::free(data_);
    }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;

    void *data() noexcept
    {
        return data_;
    }

    const void *data() const noexcept
    {
        return data_;
    }

private:
    void *data_ = nullptr;
    std::size_t size_ = 0;
};

void pwrite_all(int fd, const void *data, std::size_t size, off_t offset)
{
    const auto *cursor = static_cast<const std::uint8_t *>(data);
    std::size_t written = 0;
    while (written < size) {
        const ssize_t result = use_io_uring()
            ? uring_write(fd, cursor + written, size - written, offset + written)
            : pwrite(fd, cursor + written, size - written, offset + static_cast<off_t>(written));
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw_system_error("pwrite FDM range");
        }
        if (result == 0) {
            throw std::runtime_error("pwrite FDM range returned zero");
        }
        written += static_cast<std::size_t>(result);
    }
}

void pread_all(int fd, void *data, std::size_t size, off_t offset)
{
    auto *cursor = static_cast<std::uint8_t *>(data);
    std::size_t read_size = 0;
    while (read_size < size) {
        const ssize_t result = use_io_uring()
            ? uring_read(fd, cursor + read_size, size - read_size, offset + read_size)
            : pread(fd, cursor + read_size, size - read_size, offset + static_cast<off_t>(read_size));
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw_system_error("pread FDM range");
        }
        if (result == 0) {
            throw std::runtime_error("unexpected end of FDM range");
        }
        read_size += static_cast<std::size_t>(result);
    }
}

void close_fd(int &fd) noexcept
{
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

} // namespace

CemuClient::CemuClient(std::string control_path, std::string namespace_path)
{
    use_io_uring();
    control_fd_ = ::open(control_path.c_str(), O_RDWR);
    if (control_fd_ < 0) {
        throw_system_error("open " + control_path);
    }

    namespace_fd_ = ::open(namespace_path.c_str(), O_RDWR);
    if (namespace_fd_ < 0) {
        const int error = errno;
        close_fd(control_fd_);
        errno = error;
        throw_system_error("open " + namespace_path);
    }
}

CemuClient::~CemuClient()
{
    close();
}

CemuClient::CemuClient(CemuClient &&other) noexcept
    : control_fd_(std::exchange(other.control_fd_, -1)),
      namespace_fd_(std::exchange(other.namespace_fd_, -1)),
      program_name_(std::move(other.program_name_)),
      program_type_(std::exchange(other.program_type_, -1)),
      program_target_(std::exchange(other.program_target_, -1)),
      program_id_(std::exchange(other.program_id_, 0)),
      memory_range_set_id_(std::exchange(other.memory_range_set_id_, 0)),
      program_loaded_(std::exchange(other.program_loaded_, false)),
      program_active_(std::exchange(other.program_active_, false)),
      memory_ranges_created_(std::exchange(other.memory_ranges_created_, false)),
      memory_ranges_pinned_(std::exchange(other.memory_ranges_pinned_, false)),
      memory_ranges_(std::move(other.memory_ranges_)),
      memory_fds_(std::move(other.memory_fds_)),
      kv_writes_(std::move(other.kv_writes_)),
      async_attention_(std::move(other.async_attention_))
{
    other.memory_fds_.clear();
}

CemuClient &CemuClient::operator=(CemuClient &&other) noexcept
{
    if (this == &other) {
        return *this;
    }

    close();
    control_fd_ = std::exchange(other.control_fd_, -1);
    namespace_fd_ = std::exchange(other.namespace_fd_, -1);
    program_name_ = std::move(other.program_name_);
    program_type_ = std::exchange(other.program_type_, -1);
    program_target_ = std::exchange(other.program_target_, -1);
    program_id_ = std::exchange(other.program_id_, 0);
    memory_range_set_id_ = std::exchange(other.memory_range_set_id_, 0);
    program_loaded_ = std::exchange(other.program_loaded_, false);
    program_active_ = std::exchange(other.program_active_, false);
    memory_ranges_created_ = std::exchange(other.memory_ranges_created_, false);
    memory_ranges_pinned_ = std::exchange(other.memory_ranges_pinned_, false);
    memory_ranges_ = std::move(other.memory_ranges_);
    memory_fds_ = std::move(other.memory_fds_);
    kv_writes_ = std::move(other.kv_writes_);
    async_attention_ = std::move(other.async_attention_);
    other.memory_fds_.clear();
    return *this;
}

std::uint16_t CemuClient::load_program(const std::string &program_name,
                                       const std::string &shared_library_path,
                                       const std::string &function_name,
                                       ProgramTarget target,
                                       std::uint32_t runtime,
                                       std::uint16_t runtime_scale_tenths,
                                       bool indirect,
                                       bool replace_existing)
{
    ensure_open();
    if (program_loaded_) {
        throw std::logic_error("a CEMU program is already loaded");
    }
    if (program_name.empty() || shared_library_path.empty() || function_name.empty()) {
        throw std::invalid_argument("program name, shared-library path and function name are required");
    }

    program_name_ = program_name;
    ioctl_download download = {};
    download.name = program_name_.c_str();
    if (target == ProgramTarget::CudaDevicePointer) {
        prep_cuda_lib(shared_library_path.c_str(), function_name.c_str(), &download);
    } else {
        prep_shared_library(shared_library_path.c_str(), function_name.c_str(), &download);
    }
    std::unique_ptr<void, decltype(&std::free)> payload(download.addr, &std::free);
    download.runtime = static_cast<std::int32_t>(runtime);
    download.runtime_scale = static_cast<std::int32_t>(runtime_scale_tenths);
    download.indirect = indirect ? 1 : 0;

    int result = ioctl(control_fd_, IOCTL_CEMU_DOWNLOAD, &download);
    if (result <= 0 && errno == EEXIST && replace_existing) {
        ioctl(control_fd_, IOCTL_CEMU_DEACTIVATE, &download);
        if (ioctl(control_fd_, IOCTL_CEMU_UNLOAD, &download) != 0) {
            throw_system_error("unload existing CEMU program");
        }
        download.pind = 0;
        result = ioctl(control_fd_, IOCTL_CEMU_DOWNLOAD, &download);
    }
    if (result <= 0) {
        throw_system_error("download CEMU program " + program_name_);
    }

    program_type_ = download.ptype;
    program_target_ = download.target;
    program_id_ = static_cast<std::uint16_t>(download.pind);
    program_loaded_ = true;
    return program_id_;
}

void CemuClient::activate_program()
{
    ensure_program_loaded();
    if (program_active_) {
        return;
    }

    ioctl_download download = {};
    download.name = program_name_.c_str();
    download.ptype = program_type_;
    download.target = program_target_;
    download.pind = program_id_;
    if (ioctl(control_fd_, IOCTL_CEMU_ACTIVATE, &download) != 0) {
        throw_system_error("activate CEMU program " + program_name_);
    }
    program_active_ = true;
}

std::uint16_t CemuClient::create_memory_ranges(const std::vector<MemoryRange> &ranges, bool pinned)
{
    ensure_open();
    if (memory_ranges_created_) {
        throw std::logic_error("a CEMU memory range set is already created");
    }
    if (ranges.empty() || ranges.size() >= 128) {
        throw std::invalid_argument("memory range count must be between 1 and 127");
    }

    std::vector<int> fds;
    fds.reserve(ranges.size());
    try {
        for (const MemoryRange &range : ranges) {
            if (range.path.empty() || range.size == 0) {
                throw std::invalid_argument("memory range path and size are required");
            }
            if (range.offset % kBlockAlignment != 0 ||
                range.size % kBlockAlignment != 0) {
                throw std::invalid_argument("memory range offset and size must be 512-byte aligned");
            }
            if (range.offset > std::numeric_limits<std::uint64_t>::max() - range.size ||
                range.offset + range.size > static_cast<std::uint64_t>(LLONG_MAX)) {
                throw std::overflow_error("memory range size overflow");
            }

            const int fd = ::open(range.path.c_str(), O_RDWR | O_CREAT, 0666);
            if (fd < 0) {
                throw_system_error("open " + range.path);
            }
            fds.push_back(fd);

            struct stat file_stat = {};
            if (fstat(fd, &file_stat) != 0) {
                throw_system_error("fstat " + range.path);
            }

            const std::uint64_t required_size = range.offset + range.size;
            if (file_stat.st_size == 0) {
                const std::size_t allocation_size = round_up(
                    static_cast<std::size_t>(required_size), kIoAlignment);
                const int result = posix_fallocate(fd, 0, static_cast<off_t>(allocation_size));
                if (result != 0) {
                    throw std::runtime_error("posix_fallocate " + range.path + ": " +
                                             std::string(std::strerror(result)));
                }
            } else if (static_cast<std::uint64_t>(file_stat.st_size) < required_size) {
                throw std::runtime_error(range.path + " is smaller than the requested memory range");
            }
        }

        std::vector<long long> offsets;
        std::vector<long long> sizes;
        offsets.reserve(ranges.size());
        sizes.reserve(ranges.size());
        for (const MemoryRange &range : ranges) {
            offsets.push_back(static_cast<long long>(range.offset));
            sizes.push_back(static_cast<long long>(range.size));
        }

        ioctl_create_mrs request = {};
        request.nr_fd = static_cast<int>(fds.size());
        request.fd = fds.data();
        request.off = offsets.data();
        request.size = sizes.data();
        if (ioctl(control_fd_, pinned ? IOCTL_CEMU_CREATE_MRS_PINNED : IOCTL_CEMU_CREATE_MRS, &request) != 0) {
            throw_system_error("create CEMU memory range set");
        }

        memory_ranges_ = ranges;
        memory_fds_ = std::move(fds);
        memory_range_set_id_ = request.rsid;
        memory_ranges_created_ = true;
        memory_ranges_pinned_ = pinned;
        return memory_range_set_id_;
    } catch (...) {
        for (int fd : fds) {
            ::close(fd);
        }
        throw;
    }
}

void CemuClient::release_memory_ranges()
{
    ensure_open();
    if (!memory_ranges_created_) {
        return;
    }
    std::exception_ptr completion_error;
    try { drain_writes(); } catch (...) { completion_error = std::current_exception(); }
    int status;
    if (memory_ranges_pinned_) {
        ioctl_create_mrs request = {};
        request.rsid = memory_range_set_id_;
        status = ioctl(control_fd_, IOCTL_CEMU_DELETE_MRS, &request);
    } else {
        const int namespace_id = ioctl(namespace_fd_, NVME_IOCTL_ID);
        if (namespace_id < 0) {
            throw_system_error("query CEMU compute namespace ID");
        }
        nvme_passthru_cmd command = {};
        command.opcode = 0x21;
        command.nsid = static_cast<std::uint32_t>(namespace_id);
        command.cdw10 = 1 | (static_cast<std::uint32_t>(memory_range_set_id_) << 16);
        status = ioctl(namespace_fd_, NVME_IOCTL_ADMIN_CMD, &command);
    }
    if (status < 0) {
        throw_system_error("delete CEMU memory range set");
    }
    if (status != 0) {
        throw std::runtime_error("delete CEMU memory range set: status " + std::to_string(status));
    }
    memory_ranges_created_ = false;
    memory_ranges_pinned_ = false;
    memory_range_set_id_ = 0;
    for (int &fd : memory_fds_) {
        close_fd(fd);
    }
    memory_fds_.clear();
    memory_ranges_.clear();
    kv_writes_.reset();
    async_attention_.reset();
    if (completion_error) std::rethrow_exception(completion_error);
}

void CemuClient::enable_async_attention()
{
    ensure_memory_ranges_created();
    if (!use_io_uring() || !memory_ranges_pinned_ || memory_ranges_.size() != 11 ||
        async_attention_ || kv_writes_ || memory_ranges_[0].size <= 512 || memory_ranges_[4].size <= 512)
        throw std::invalid_argument("async Attention requires uring and an exclusive pinned 11-MR slot");
    auto pending = std::make_unique<AsyncAttentionWrites>(memory_ranges_[0].size + memory_ranges_[4].size);
    int nsid = ioctl(namespace_fd_, NVME_IOCTL_ID);
    if (nsid < 0) throw_system_error("query Attention namespace");
    nvme_passthru_cmd command = {};
    command.opcode = 0x21;
    command.nsid = nsid;
    command.cdw10 = CEMU_ATTENTION_INPUT_SELECTOR | (static_cast<std::uint32_t>(memory_range_set_id_) << 16);
    int status = ioctl(namespace_fd_, NVME_IOCTL_ADMIN_CMD, &command);
    if (status < 0) throw_system_error("bind asynchronous Attention inputs");
    if (status) throw std::runtime_error("bind asynchronous Attention inputs: NVMe status " + std::to_string(status));
    async_attention_ = std::move(pending);
}

void CemuClient::bind_fdm_kv_buffer(const void *metadata, std::size_t metadata_size,
                                   std::size_t write_bytes, std::uint32_t max_inflight)
{
    ensure_open();
    ensure_memory_ranges_created();
    ensure_program_active();
    if (program_target_ != static_cast<int>(ProgramTarget::Host)) {
        throw std::invalid_argument("FDM KV aggregation requires a Host program");
    }
    if (!metadata || metadata_size != sizeof(FDMKV_BindFragmentParams_t))
        throw std::invalid_argument("expected fragment binding descriptor");
    FDMKV_BindFragmentParams_t wire;
    std::memcpy(&wire, metadata, sizeof(wire));
    if (wire.slots.base.version != CEMU_FDM_KV_BIND_FRAGMENT_VERSION)
        throw std::invalid_argument("unsupported KV binding version");
    const auto &base = wire.slots.base;
    const auto &geometry = base.geometry;
    bool asynchronous = wire.completion_policy == FDM_KV_COMPLETE_CONSUMED;
    std::uint64_t vector_bytes = static_cast<std::uint64_t>(geometry.head_dim) * geometry.element_bytes;
    if (!memory_ranges_pinned_ || kv_writes_ || async_attention_ ||
        memory_ranges_.size() < 2 || memory_ranges_.size() > CEMU_FDM_KV_MAX_DATA_MRS + 1 ||
        wire.slots.transfer_protocol != CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL ||
        !wire.slots.input_slots || wire.slots.input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS ||
        (!asynchronous && wire.completion_policy != FDM_KV_COMPLETE_RECEIVED) ||
        (wire.bank_write_bytes && (wire.bank_write_bytes != write_bytes ||
                                   wire.slots.input_slots != 2)) || wire.reserved ||
        wire.max_pending_commands < wire.slots.input_slots || wire.max_pending_commands > 65536 ||
        !wire.window_tokens || wire.window_tokens != geometry.max_tokens ||
        base.input_bytes < 4608 || base.input_bytes > 0x7ffff000 || base.input_bytes % 512 ||
        base.input_bytes * wire.slots.input_slots > memory_ranges_[1].size ||
        write_bytes <= 512 || write_bytes > 0x7ffff000 || write_bytes % 512 ||
        write_bytes > memory_ranges_[1].size || !max_inflight || max_inflight > 4096 ||
        !geometry.batches || !geometry.layers || !geometry.heads || !vector_bytes ||
        vector_bytes > 4096 || 4096 % vector_bytes ||
        static_cast<std::uint64_t>(geometry.batches) * geometry.layers > (1U << 24) / geometry.heads)
        throw std::invalid_argument("invalid fragment binding/ownership budget");
    if (asynchronous && !use_io_uring())
        throw std::invalid_argument("asynchronous fragments require CEMU_IO_BACKEND=uring");
    auto pending = std::make_unique<KvWrites>(base, write_bytes, asynchronous);
    ioctl_fdm_kv_bind_fragment request = {};
    static_assert(sizeof(request) == 32);
    request.rsid = memory_range_set_id_;
    request.pind = program_id_;
    request.bytes = metadata_size;
    request.addr = reinterpret_cast<std::uintptr_t>(metadata);
    request.write_bytes = write_bytes;
    request.max_inflight = max_inflight;
    if (ioctl(control_fd_, IOCTL_CEMU_BIND_FDM_KV_FRAGMENT, &request) != 0)
        throw_system_error("register fragment FDM KV input");
    kv_writes_ = std::move(pending);
}

void CemuClient::write_kv_packet(const void *header, std::size_t header_bytes,
                                 PackedKv packet, IoProfile *profile)
{
    ProfileClock timer(profile);
    if (!packet.owner || !kv_writes_ || header_bytes < sizeof(FDMKV_AppendHeader_t) || header_bytes > 512)
        throw std::invalid_argument("invalid prepared KV append");
    validate_range_access(1, packet.wire_bytes, 0);
    FDMKV_AppendHeader_t metadata;
    std::memcpy(&metadata, header, sizeof(metadata));
    const size_t row_bytes = metadata.version == CEMU_FDM_KV_PACKET_ROWS_VERSION ?
        static_cast<size_t>(metadata.batch_count) * 8 : 0;
    if (header_bytes != sizeof(metadata) + row_bytes ||
        metadata.operation != FDM_KV_OP_APPEND || metadata.payload_bytes != packet.payload_bytes)
        throw std::invalid_argument("prepared KV payload disagrees with header");
    auto *data = packet.data();
    std::memcpy(data, header, header_bytes);
    std::memset(data + header_bytes, 0, 512 - header_bytes);
    if (profile) profile->bytes = packet.wire_bytes;
    timer.mark(&IoProfile::prepare_ns);
    kv_writes_->submit(memory_fds_[1], data, packet.wire_bytes, memory_ranges_[1].offset,
                       std::move(packet.owner));
    timer.mark(&IoProfile::wait_ns);
}

void CemuClient::write_range(std::size_t range_index,
                             const void *data,
                             std::size_t size,
                             std::uint64_t range_offset,
                             IoProfile *profile)
{
    ProfileClock timer(profile);
    validate_range_access(range_index, size, range_offset);
    if (size == 0) {
        return;
    }
    if (data == nullptr) {
        throw std::invalid_argument("write_range data is null");
    }

    const std::size_t io_size = round_up(size, kBlockAlignment);
    if (range_offset + io_size > memory_ranges_[range_index].size) {
        throw std::out_of_range("aligned write exceeds the memory range");
    }

    if (async_attention_ && (range_index == 0 || range_index == 4)) {
        auto &state = *async_attention_;
        unsigned bit = range_index == 0 ? 1 : 2;
        if (state.failed || state.submitted & bit || range_offset || size > memory_ranges_[range_index].size - 512)
            throw std::invalid_argument("Attention input generation already submitted or invalid range");
        const std::size_t wire_bytes = memory_ranges_[range_index].size;
        FdmAttentionInputHeader header = {CEMU_ATTENTION_INPUT_MAGIC, 1, state.generation, size,
                                         static_cast<std::uint32_t>(range_index), 0};
        static_assert(sizeof(header) == 32);
        auto packet = make_attention_write_buffer(&header, sizeof(header), data, size, wire_bytes);
        const void *source = packet.get();
        if (profile) profile->bytes = wire_bytes;
        timer.mark(&IoProfile::prepare_ns);
        try {
            state.queue.submit(memory_fds_[range_index], source, wire_bytes,
                               memory_ranges_[range_index].offset, 0, std::move(packet));
            state.submitted |= bit;
        } catch (...) { state.failed = true; throw; }
        timer.mark(&IoProfile::wait_ns);
        return;
    }
    if (kv_writes_ && range_index == 1) {
        if (range_offset || size != io_size)
            throw std::invalid_argument("async KV writes require a complete aligned packet at offset zero");
        if (profile) profile->bytes = size;
        timer.mark(&IoProfile::prepare_ns);
        kv_writes_->submit(memory_fds_[range_index], data, size, memory_ranges_[range_index].offset);
        timer.mark(&IoProfile::wait_ns);
        return;
    }
    OwnedWriteBuffer buffer(data, size, io_size);
    const std::uint64_t file_offset = memory_ranges_[range_index].offset + range_offset;
    if (profile) profile->bytes = io_size;
    timer.mark(&IoProfile::prepare_ns);
    pwrite_all(memory_fds_[range_index], buffer.data(), io_size,
               static_cast<off_t>(file_offset));
    timer.mark(&IoProfile::wait_ns);
}

std::vector<std::uint8_t> CemuClient::read_range(std::size_t range_index,
                                                 std::size_t size,
                                                 std::uint64_t range_offset,
                                                 IoProfile *profile) const
{
    ProfileClock timer(profile);
    validate_range_access(range_index, size, range_offset);
    if (size == 0) {
        return {};
    }

    const std::size_t io_size = round_up(size, kBlockAlignment);
    if (range_offset + io_size > memory_ranges_[range_index].size) {
        throw std::out_of_range("aligned read exceeds the memory range");
    }

    AlignedBuffer buffer(io_size);
    const std::uint64_t file_offset = memory_ranges_[range_index].offset + range_offset;
    if (profile) profile->bytes = io_size;
    timer.mark(&IoProfile::prepare_ns);
    pread_all(memory_fds_[range_index], buffer.data(), io_size,
              static_cast<off_t>(file_offset));
    timer.mark(&IoProfile::wait_ns);

    std::vector<std::uint8_t> result(size);
    std::memcpy(result.data(), buffer.data(), size);
    timer.mark(&IoProfile::finish_ns);
    return result;
}

void CemuClient::read_range_into(std::size_t range_index, void *data,
                                 std::size_t size, std::uint64_t range_offset,
                                 IoProfile *profile) const
{
    ProfileClock timer(profile);
    validate_range_access(range_index, size, range_offset);
    if (size == 0) return;
    if (data == nullptr) throw std::invalid_argument("read_range_into data is null");
    const std::size_t io_size = round_up(size, kBlockAlignment);
    if (range_offset + io_size > memory_ranges_[range_index].size) {
        throw std::out_of_range("aligned read exceeds the memory range");
    }
    const auto offset = static_cast<off_t>(memory_ranges_[range_index].offset + range_offset);
    if (profile) profile->bytes = io_size;
    // An aligned, sector-sized caller buffer can receive FDM I/O directly.
    // Otherwise retain the old alignment/padding contract without overrunning it.
    if (size == io_size && reinterpret_cast<std::uintptr_t>(data) % kIoAlignment == 0) {
        timer.mark(&IoProfile::prepare_ns);
        pread_all(memory_fds_[range_index], data, size, offset);
        timer.mark(&IoProfile::wait_ns);
    } else {
        AlignedBuffer buffer(io_size);
        timer.mark(&IoProfile::prepare_ns);
        pread_all(memory_fds_[range_index], buffer.data(), io_size, offset);
        timer.mark(&IoProfile::wait_ns);
        std::memcpy(data, buffer.data(), size);
        timer.mark(&IoProfile::finish_ns);
    }
}

std::uint32_t CemuClient::execute(const ExecuteOptions &options,
                                  const void *metadata,
                                  std::size_t metadata_size,
                                  IoProfile *profile)
{
    ProfileClock timer(profile);
    ensure_program_active();
    ensure_memory_ranges_created();
    if (metadata_size > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("CEMU execute metadata is too large");
    }
    if (metadata_size != 0 && metadata == nullptr) {
        throw std::invalid_argument("CEMU execute metadata is null");
    }

    AlignedBuffer metadata_buffer(metadata_size);
    if (metadata_size != 0) {
        std::memcpy(metadata_buffer.data(), metadata, metadata_size);
    }

    nvme_passthru_cmd command = {};
    if (async_attention_ && (async_attention_->failed || async_attention_->submitted != 3 || options.cparam2))
        throw std::logic_error("async Attention EXEC requires this generation's Q and mean submissions");
    prep_nvme_passthru_program_execute(
        &command,
        options.cparam1,
        async_attention_ ? async_attention_->generation : options.cparam2,
        program_id_,
        memory_range_set_id_,
        0,
        options.group,
        options.chunk_nlb,
        options.runtime,
        metadata_size == 0 ? nullptr : metadata_buffer.data(),
        static_cast<std::uint32_t>(metadata_size));

    if (profile) profile->bytes = metadata_size;
    timer.mark(&IoProfile::prepare_ns);
    int status;
    try {
        status = use_io_uring() ? uring_execute(namespace_fd_, command) : ioctl(namespace_fd_, NVME_IOCTL_IO_CMD, &command);
        // 不在 EXEC 前等待 Q/mean；设备在各自使用点等待。完成后回收源缓冲。
        if (async_attention_) {
            async_attention_->queue.drain();
            async_attention_->failed = status != 0 || async_attention_->generation == UINT64_MAX;
            async_attention_->generation++;
            async_attention_->submitted = 0;
        }
    } catch (...) {
        if (async_attention_) async_attention_->failed = true;
        throw;
    }
    timer.mark(&IoProfile::wait_ns);
    if (status < 0) {
        throw_system_error("execute CEMU program " + program_name_);
    }
    if (status != 0) {
        throw std::runtime_error(
            "execute CEMU program " + program_name_ +
            ": NVMe status " + std::to_string(status));
    }
    return command.result;
}

void CemuClient::poll_writes()
{
    if (kv_writes_) kv_writes_->queue.reap();
    if (async_attention_) async_attention_->queue.reap();
}

void CemuClient::execute_attention_group(std::uint64_t opcode,
    const std::vector<CemuClient *> &clients, std::vector<std::vector<std::uint8_t>> payloads)
{
    std::set<CemuClient *> unique(clients.begin(), clients.end());
    if (!use_io_uring() || (clients.size() != 2 && clients.size() != 4) ||
        clients.size() != payloads.size() || unique.size() != clients.size() || unique.count(nullptr))
        throw std::invalid_argument("expected two or four distinct io_uring Attention clients");
    std::vector<UringNvmeRequest> requests;
    requests.reserve(clients.size());
    std::exception_ptr failure;
    try {
        for (std::size_t index = 0; index < clients.size(); ++index) {
            auto *client = clients[index];
            client->ensure_program_active();
            client->ensure_memory_ranges_created();
            const auto &state = client->async_attention_;
            if (!state || state->failed || state->submitted != 3 || state->generation == UINT64_MAX ||
                payloads[index].empty() || payloads[index].size() > UINT32_MAX)
                throw std::logic_error("group EXEC requires a valid generation, Q, mean and metadata");
        }
        for (auto *client : clients) client->drain_writes();
        for (std::size_t index = 0; index < clients.size(); ++index) {
            auto *client = clients[index];
            auto &payload = payloads[index];
            nvme_passthru_cmd command{};
            prep_nvme_passthru_program_execute(&command, opcode, client->async_attention_->generation,
                client->program_id_, client->memory_range_set_id_, 0, 0, 0, 0, payload.data(),
                static_cast<std::uint32_t>(payload.size()));
            requests.push_back(uring_submit_nvme(client->namespace_fd_, command, std::move(payload)));
        }
    } catch (...) {
        failure = std::current_exception();
    }
    for (const auto &request : requests) {
        try {
            auto status = request.result().status;
            if (status) throw std::runtime_error("group EXEC: NVMe status " + std::to_string(status));
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    for (auto *client : clients) {
        if (auto &state = client->async_attention_) {
            if (failure) {
                state->failed = true;
                try { state->queue.drain(); } catch (...) {}
            } else {
                ++state->generation;
                state->submitted = 0;
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
}

void CemuClient::drain_writes()
{
    if (kv_writes_) kv_writes_->queue.drain();
    if (async_attention_) async_attention_->queue.drain();
}

void CemuClient::close() noexcept
{
    try { drain_writes(); } catch (...) {}
    // vLLM worker 可能用 _exit 结束；正常关闭会话时显式落盘完成记录。
    uring_flush_trace();
    kv_writes_.reset();
    async_attention_.reset();
    if (control_fd_ >= 0 && memory_ranges_created_) {
        ioctl_create_mrs request = {};
        request.rsid = memory_range_set_id_;
        ioctl(control_fd_, IOCTL_CEMU_DELETE_MRS, &request);
    }
    memory_ranges_created_ = false;
    memory_ranges_pinned_ = false;
    memory_range_set_id_ = 0;

    for (int &fd : memory_fds_) {
        close_fd(fd);
    }
    memory_fds_.clear();
    memory_ranges_.clear();

    if (control_fd_ >= 0 && program_loaded_) {
        ioctl_download download = {};
        download.name = program_name_.c_str();
        download.ptype = program_type_;
        download.target = program_target_;
        download.pind = program_id_;
        if (program_active_) {
            ioctl(control_fd_, IOCTL_CEMU_DEACTIVATE, &download);
        }
        ioctl(control_fd_, IOCTL_CEMU_UNLOAD, &download);
    }
    program_active_ = false;
    program_loaded_ = false;
    program_id_ = 0;
    program_type_ = -1;
    program_target_ = -1;
    program_name_.clear();

    close_fd(namespace_fd_);
    close_fd(control_fd_);
}

std::uint16_t CemuClient::program_id() const noexcept
{
    return program_id_;
}

std::uint16_t CemuClient::memory_range_set_id() const noexcept
{
    return memory_range_set_id_;
}

std::size_t CemuClient::memory_range_count() const noexcept
{
    return memory_ranges_.size();
}

void CemuClient::ensure_open() const
{
    if (control_fd_ < 0 || namespace_fd_ < 0) {
        throw std::logic_error("CEMU client is closed");
    }
}

void CemuClient::ensure_program_loaded() const
{
    ensure_open();
    if (!program_loaded_) {
        throw std::logic_error("no CEMU program is loaded");
    }
}

void CemuClient::ensure_program_active() const
{
    ensure_program_loaded();
    if (!program_active_) {
        throw std::logic_error("the CEMU program is not active");
    }
}

void CemuClient::ensure_memory_ranges_created() const
{
    ensure_open();
    if (!memory_ranges_created_) {
        throw std::logic_error("no CEMU memory range set is created");
    }
}

void CemuClient::validate_range_access(std::size_t range_index,
                                       std::size_t size,
                                       std::uint64_t range_offset) const
{
    ensure_memory_ranges_created();
    if (range_index >= memory_ranges_.size()) {
        throw std::out_of_range("invalid CEMU memory range index");
    }
    if (range_offset % kBlockAlignment != 0) {
        throw std::invalid_argument("memory range access offset must be 512-byte aligned");
    }
    if (range_offset > memory_ranges_[range_index].size ||
        size > memory_ranges_[range_index].size - range_offset) {
        throw std::out_of_range("memory range access exceeds the configured range");
    }
}

} // namespace cemu::instattention

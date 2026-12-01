#include "io_transport.h"
#include "cemu_client.h"
#include "kv_packet_pool.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

using namespace cemu::instattention;

#ifdef CEMU_TEST_DIRECT_URING
#include <liburing.h>
extern "C" int __real_io_uring_submit(io_uring *ring);
static thread_local unsigned submit_calls;
static thread_local unsigned last_sqe_flags;
static thread_local std::uint64_t last_sqe_address;
static std::atomic<bool> pause_submit{false}, submit_entered{false}, release_submit{false};
static std::atomic<int> injected_submit_result{1};

extern "C" int __wrap_io_uring_submit(io_uring *ring)
{
    ++submit_calls;
    unsigned index = (ring->sq.sqe_tail - 1) & *ring->sq.kring_mask;
    if (ring->flags & IORING_SETUP_SQE128) index <<= 1;
    last_sqe_flags = ring->sq.sqes[index].flags;
    last_sqe_address = ring->sq.sqes[index].addr;
    if (pause_submit.exchange(false)) {
        submit_entered = true;
        while (!release_submit.load()) std::this_thread::yield();
    }
    int injected = injected_submit_result.exchange(1);
    return injected == 1 ? __real_io_uring_submit(ring) : injected;
}

static void test_direct_submission(int descriptor)
{
    pause_submit = true;
    auto caller = std::async(std::launch::async, [descriptor] {
        std::array<unsigned char, 4096> source{};
        unsigned before = submit_calls;
        auto request = uring_submit_write(descriptor, source.data(), source.size(), 0);
        request.result();
        return std::make_pair(request, submit_calls - before);
    });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!submit_entered && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    bool entered = submit_entered;
    bool blocked = caller.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
    release_submit = true;
    auto submitted = caller.get();
    if (!entered || !blocked || submitted.second != 1)
        throw std::runtime_error("write returned before caller-thread io_uring submission");
    if (submitted.first.result() != 4096)
        throw std::runtime_error("direct write did not complete");

    std::array<unsigned char, 4096> source{};
    injected_submit_result = -EINTR;
    unsigned before = submit_calls;
    auto retried = uring_submit_write(descriptor, source.data(), source.size(), 0);
    if (submit_calls - before != 2 || retried.result() != source.size())
        throw std::runtime_error("interrupted submission was not retried in caller");
    std::cout << "PASS: caller submits before return; EINTR retry without dispatcher queue\n";
}

static void test_async_write_dispatch(int descriptor)
{
    std::array<unsigned char, 4096> source{};
    auto request = uring_submit_write(descriptor, source.data(), source.size(), 0);
    if (!(last_sqe_flags & IOSQE_ASYNC) || request.result() != source.size())
        throw std::runtime_error("async file write was not dispatched directly to io-wq");
    if (uring_write(descriptor, source.data(), source.size(), 0) != 4096 ||
        (last_sqe_flags & IOSQE_ASYNC))
        throw std::runtime_error("synchronous file write dispatch changed");
    if (uring_read(descriptor, source.data(), source.size(), 0) != 4096 ||
        (last_sqe_flags & IOSQE_ASYNC))
        throw std::runtime_error("file read dispatch changed");
    std::cout << "PASS: async writes set IOSQE_ASYNC; synchronous writes and reads unchanged\n";
}

static void test_payload_aligned_write(int descriptor)
{
    std::vector<unsigned char> packet(512 + 20480, 0x43);
    std::fill(packet.begin(), packet.begin() + 512, 0x17);
    auto request = uring_submit_write(descriptor, packet.data(), packet.size(), 0, 512);
    if ((last_sqe_address + 512) % 4096)
        throw std::runtime_error("KV payload is not page aligned");
    packet.assign(packet.size(), 0xee);
    if (request.result() != packet.size())
        throw std::runtime_error("short payload-aligned write");
    if (pread(descriptor, packet.data(), packet.size(), 0) != static_cast<ssize_t>(packet.size()))
        throw std::runtime_error("cannot read payload-aligned write");
    for (std::size_t offset = 0; offset < packet.size(); offset++)
        if (packet[offset] != (offset < 512 ? 0x17 : 0x43))
            throw std::runtime_error("payload-aligned source lifetime mismatch");
    KvPacketPool pool(1);
    auto packed = pool.pack(packet.data(), packet.data(), 1, 2, 128);
    auto *address = packed.data();
    std::memset(address, 0, 512);
    UringWriteQueue queue(1, packed.wire_bytes);
    queue.submit(descriptor, address, packed.wire_bytes, 0, 512, std::move(packed.owner));
    if (last_sqe_address != reinterpret_cast<std::uintptr_t>(address))
        throw std::runtime_error("prepared payload copied before SQ submission");
    queue.drain();
    auto next = pool.pack(packet.data(), packet.data(), 1, 2, 128);
    if (next.data() != address) throw std::runtime_error("completed buffer not recycled");
}

static void test_submission_failure(int descriptor, int result)
{
    std::array<unsigned char, 4096> source{};
    auto previous = uring_submit_write(descriptor, source.data(), source.size(), 0);
    injected_submit_result = result;
    bool rejected = false;
    try { uring_submit_write(descriptor, source.data(), source.size(), 4096); }
    catch (const std::exception &) { rejected = true; }
    if (!rejected) throw std::runtime_error("submission failure returned success");
    try { previous.result(); } catch (const std::exception &) {}
    if (!previous.done()) throw std::runtime_error("submitted request lost during transport failure");
    rejected = false;
    try { uring_submit_write(descriptor, source.data(), source.size(), 8192); }
    catch (const std::exception &) { rejected = true; }
    if (!rejected) throw std::runtime_error("failed ring accepted another request");
    std::cout << "PASS: submit failure drains active requests and rejects later submissions\n";
}
#endif

static void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

static void test_pending_write_lifetime()
{
    int descriptors[2];
    require(pipe2(descriptors, O_CLOEXEC | O_NONBLOCK) == 0, "cannot create delayed write pipe");
    try {
        std::array<unsigned char, 4096> filler{};
        std::size_t filled = 0;
        ssize_t bytes;
        while ((bytes = write(descriptors[1], filler.data(), filler.size())) > 0)
            filled += static_cast<std::size_t>(bytes);
        require(errno == EAGAIN && filled >= filler.size(), "cannot fill delayed write pipe");
        require(fcntl(descriptors[1], F_SETFL, 0) == 0, "cannot set blocking pipe writer");
        std::promise<void> submitted;
        auto submission = submitted.get_future();
        constexpr unsigned packets = 3;
        auto reader = std::async(std::launch::async, [&] {
            bool returned = submission.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            std::size_t received = 0;
            while (received < filled + packets * filler.size()) {
                pollfd input{descriptors[0], POLLIN, 0};
                require(poll(&input, 1, 5000) == 1, "timed out waiting for queued pipe payload");
                auto count = read(descriptors[0], filler.data(), filler.size());
                require(count > 0, "missing queued pipe payload");
                for (ssize_t index = 0; index < count; ++index)
                    require(filler[index] == (received + index < filled ? 0 : 0x73),
                            "source buffer freed before delayed CQE");
                received += count;
            }
            return returned;
        });
        UringWriteQueue writes;
        for (unsigned packet = 0; packet < packets; ++packet) {
            std::array<unsigned char, 4096> source;
            source.fill(0x73);
            writes.submit(descriptors[1], source.data(), source.size(), 0);
            source.fill(0xff);
        }
        submitted.set_value();
        close(descriptors[1]);
        descriptors[1] = -1;
        require(reader.get(), "third submit waited for an earlier write CQE");
        writes.drain();
    } catch (...) {
        close(descriptors[0]);
        if (descriptors[1] >= 0) close(descriptors[1]);
        throw;
    }
    close(descriptors[0]);
    std::cout << "PASS: submit returns with IO pending; source/fd survive until delayed CQE\n";
}

static void test_request_handles()
{
    auto data = std::make_shared<std::vector<std::uint8_t>>(4096, 17);
    std::promise<NvmeCompletion> pending, completed, failed;
    UringNvmeRequest first(pending.get_future().share(), data);
    UringNvmeRequest second(completed.get_future().share(), data);
    UringNvmeRequest third(failed.get_future().share(), data);
    require(!first.done(), "pending request reported ready");
    completed.set_value({12, 5});
    require(uring_wait_any({first, second}) == 1, "wait-any blocked behind pending request");
    require(second.result().status == 12 && second.result().result == 5,
            "positive NVMe status or repeated result lost");
    require(second.data().front() == 17, "request payload lifetime lost");
    failed.set_value({-EIO, 0});
    bool rejected = false;
    try { third.result(); }
    catch (const std::system_error &error) { rejected = error.code().value() == EIO; }
    require(rejected && third.done(), "failed CQE did not finish request");
    rejected = false;
    try { uring_wait_any({}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "empty wait-any accepted");

    for (int status : {4096, 0, 512, -EIO}) {
        std::promise<NvmeCompletion> completion;
        UringWriteRequest request(completion.get_future().share(), 4096);
        require(!request.done(), "pending file write reported ready");
        completion.set_value({status, 0});
        require(request.done(), "file CQE did not finish request");
        rejected = false;
        try { require(request.result() == 4096, "file write result mismatch"); }
        catch (const std::exception &) { rejected = true; }
        require(rejected == (status != 4096), "short/error file CQE accepted");
    }
    for (auto limits : {std::pair<std::size_t, std::size_t>{0, 4096}, {2, 0}}) {
        rejected = false;
        try { UringWriteQueue writes(limits.first, limits.second); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "unbounded file write queue accepted");
    }
}

static void test_owned_file_writes(int descriptor)
{
    std::vector<UringWriteRequest> requests;
    int duplicate = dup(descriptor);
    require(duplicate >= 0, "cannot duplicate async file fd");
    try {
        for (unsigned int index = 0; index < 16; ++index) {
            std::array<unsigned char, 4096> source;
            source.fill(static_cast<unsigned char>(index + 1));
            requests.push_back(uring_submit_write(duplicate, source.data(), source.size(), index * 4096));
            source.fill(0xff);
        }
    } catch (...) {
        close(duplicate);
        throw;
    }
    close(duplicate);
    for (auto &request : requests)
        require(request.result() == 4096, "owned write completion lost");
    std::array<unsigned char, 4096> output;
    for (unsigned int index = 0; index < 16; ++index) {
        require(pread(descriptor, output.data(), output.size(), index * 4096) == 4096,
                "cannot read owned write");
        for (auto value : output)
            require(value == index + 1, "async write retained caller stack or closed fd");
    }
    {
        UringWriteQueue writes(2, 8192);
        for (unsigned int index = 0; index < 64; ++index) {
            output.fill(static_cast<unsigned char>(index));
            writes.submit(descriptor, output.data(), output.size(), index * 4096);
            output.fill(0xff);
        }
        writes.reap();
        writes.drain();
    }
    for (unsigned int index = 0; index < 64; ++index) {
        require(pread(descriptor, output.data(), output.size(), index * 4096) == 4096,
                "cannot read bounded write queue");
        for (auto value : output)
            require(value == index, "bounded write queue data/lifetime mismatch");
    }
    UringWriteQueue writes(1, 4096);
    bool rejected = false;
    try { writes.submit(descriptor, output.data(), 8192, 0); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "source byte budget was ignored");
    int full = open("/dev/full", O_WRONLY | O_CLOEXEC);
    require(full >= 0, "cannot open /dev/full for failed async write test");
    UringWriteQueue failed(2, 8192);
    try {
        failed.submit(full, output.data(), output.size(), 0);
    } catch (...) {
        close(full);
        throw;
    }
    close(full);
    rejected = false;
    try { failed.drain(); }
    catch (const std::system_error &error) { rejected = error.code().value() == ENOSPC; }
    require(rejected, "failed file CQE was hidden by drain");
    rejected = false;
    try { failed.submit(descriptor, output.data(), output.size(), 0); }
    catch (const std::system_error &error) { rejected = error.code().value() == ENOSPC; }
    require(rejected, "failed queue accepted a later packet");
    {
        UringWriteQueue closing(2, 8192);
        output.fill(0x35);
        closing.submit(descriptor, output.data(), output.size(), 0);
        output.fill(0xaa);
    }
    require(pread(descriptor, output.data(), output.size(), 0) == 4096,
            "cannot read after async queue destruction");
    for (auto value : output)
        require(value == 0x35, "queue destruction did not drain pending DMA");
    std::cout << "PASS: owned async file buffers, fd lifetime, bounded request/byte credits and drain\n";
}

static void test_cemu(const char *program)
{
    int descriptor = open("/dev/ng0n1", O_RDWR | O_CLOEXEC);
    require(descriptor >= 0, "missing native namespace /dev/ng0n1");
    try {
        std::array<unsigned char, 4096> data{};
        nvme_passthru_cmd command{};
        command.opcode = 0xc2;
        command.nsid = 1;
        command.cdw10 = 1;
        command.addr = reinterpret_cast<std::uint64_t>(data.data());
        command.data_len = data.size();
        require(ioctl(descriptor, NVME_IOCTL_IO_CMD, &command) == 0, "native INFO ioctl failed");
        auto expected = data;
        for (int iteration = 0; iteration < 128; ++iteration) {
            data.fill(0);
            require(uring_execute(descriptor, command) == 0, "native INFO uring failed");
            require(data == expected, "native INFO payload differs between transports");
        }
        require(data[0] == 'N' && data[1] == 'K' && data[2] == 'V' && data[3] == '1',
                "not a native KV namespace");
        for (int window = 0; window < 16; ++window) {
            std::vector<UringNvmeRequest> requests;
            for (int slot = 0; slot < 8; ++slot)
                requests.push_back(uring_submit_nvme(descriptor, command,
                                                     std::vector<std::uint8_t>(data.size())));
            while (!requests.empty()) {
                auto ready = uring_wait_any(requests);
                require(requests[ready].result().status == 0, "async native INFO failed");
                require(requests[ready].data() == std::vector<std::uint8_t>(expected.begin(), expected.end()),
                        "async native INFO completion/payload mismatch");
                requests.erase(requests.begin() + ready);
            }
        }
        command.cdw10 = 0;
        int expected_status = ioctl(descriptor, NVME_IOCTL_IO_CMD, &command);
        require(expected_status > 0 && uring_execute(descriptor, command) == expected_status,
                "positive NVMe status lost");
        close(descriptor);
    } catch (...) {
        close(descriptor);
        throw;
    }

    char directory[] = "/mnt/fdm0/uring-client-XXXXXX";
    require(mkdtemp(directory) != nullptr, "cannot create FDM test directory");
    std::string input_path = std::string(directory) + "/input";
    std::string output_path = std::string(directory) + "/output";
    try {
        for (const char *backend : {"ioctl", "uring"}) {
            setenv("CEMU_IO_BACKEND", backend, 1);
            CemuClient client;
            client.load_program(std::string("uring_test_") + backend, program, "vadd");
            client.activate_program();
            client.create_memory_ranges({{input_path, 0, 8192}, {output_path, 0, 4096}});
            std::array<int, 2048> input{};
            for (int index = 0; index < 1024; ++index) {
                input[index * 2] = index;
                input[index * 2 + 1] = index * 2;
            }
            client.write_range(0, input.data(), sizeof(input));
            ExecuteOptions options;
            options.cparam1 = 1024;
            options.runtime = 100000;
            std::array<unsigned char, 32> metadata{};
            require(client.execute(options, metadata.data(), metadata.size()) == 1024,
                    "Execute result lost");
            auto output = client.read_range(1, 4096);
            for (int index = 0; index < 1024; ++index) {
                int actual;
                std::memcpy(&actual, output.data() + index * sizeof(int), sizeof(int));
                require(actual == index * 3, "FDM/Execute result mismatch");
            }
        }
    } catch (...) {
        unlink(input_path.c_str());
        unlink(output_path.c_str());
        rmdir(directory);
        throw;
    }
    unlink(input_path.c_str());
    unlink(output_path.c_str());
    rmdir(directory);
    std::cout << "PASS: native INFO/status and ioctl-vs-uring FDM/MRS/Execute with metadata and runtime\n";
}

int main(int argc, char **argv)
{
    bool handles_only = argc == 2 && std::strcmp(argv[1], "--handles") == 0;
    bool submit_failure = argc == 2 && std::strcmp(argv[1], "--submit-failure") == 0;
    bool submit_zero = argc == 2 && std::strcmp(argv[1], "--submit-zero") == 0;
    if (!handles_only && !submit_failure && !submit_zero && argc != 1 &&
        (argc != 3 || std::strcmp(argv[1], "--cemu") != 0)) {
        std::cerr << "usage: test_io_transport [--handles | --submit-failure | --submit-zero | --cemu HOST_VADD_LIBRARY]\n";
        return 1;
    }
    test_request_handles();
    if (handles_only) {
        std::cout << "PASS: NVMe/file completion handles, short/error CQEs and queue limits\n";
        return 0;
    }
    if (!io_uring_available()) {
        std::cout << "SKIP: io_uring transport not compiled\n";
        return 77;
    }
    char path[] = "/tmp/cemu-uring-test-XXXXXX";
    int descriptor = mkstemp(path);
    if (descriptor < 0) return 1;
    unlink(path);
    try {
        std::array<unsigned char, 4096> probe{};
        try {
            uring_read(descriptor, probe.data(), probe.size(), 0);
        } catch (const std::system_error &error) {
            if (std::string(error.what()).find("io_uring_queue_init") == std::string::npos) throw;
            if (error.code().value() != EPERM && error.code().value() != EINVAL &&
                error.code().value() != ENOSYS) throw;
            close(descriptor);
            std::cout << "SKIP: kernel/sandbox does not support SQE128/CQE32: " << error.what() << '\n';
            return 77;
        }
#ifdef CEMU_TEST_DIRECT_URING
        if (submit_failure || submit_zero) {
            test_submission_failure(descriptor, submit_zero ? 0 : -EIO);
            close(descriptor);
            return 0;
        }
        test_direct_submission(descriptor);
        test_async_write_dispatch(descriptor);
        test_payload_aligned_write(descriptor);
#endif
        test_pending_write_lifetime();
        test_owned_file_writes(descriptor);
        std::vector<std::future<void>> tasks;
        for (unsigned int worker = 0; worker < 128; ++worker) {
            tasks.push_back(std::async(std::launch::async, [descriptor, worker] {
                std::array<unsigned char, 4096> input, output;
                input.fill(static_cast<unsigned char>(worker));
                for (int iteration = 0; iteration < 4; ++iteration) {
                    require(uring_write(descriptor, input.data(), input.size(), worker * 4096) == 4096,
                            "short write");
                    require(uring_read(descriptor, output.data(), output.size(), worker * 4096) == 4096,
                            "short read");
                    require(input == output, "completion routed to wrong buffer");
                }
            }));
        }
        for (auto &task : tasks) task.get();
        require(uring_read(descriptor, probe.data(), probe.size(), 127 * 4096 + 4000) == 96,
                "short read result lost");
        require(uring_read(descriptor, probe.data(), probe.size(), 128 * 4096) == 0,
                "EOF result lost");
        nvme_passthru_cmd command{};
        command.nsid = 3;
        command.opcode = 1;
        command.metadata = probe.size();
        command.data_len = probe.size();
        command.addr = reinterpret_cast<std::uint64_t>(probe.data());
        bool rejected = false;
        try { uring_execute(descriptor, command); }
        catch (const std::system_error &) { rejected = true; }
        require(rejected, "NVMe command accepted on regular file");
        std::vector<UringNvmeRequest> requests;
        int duplicate = dup(descriptor);
        require(duplicate >= 0, "cannot duplicate test fd");
        try {
            for (int slot = 0; slot < 8; ++slot)
                requests.push_back(uring_submit_nvme(duplicate, command,
                                                     std::vector<std::uint8_t>(probe.size())));
        } catch (...) {
            close(duplicate);
            throw;
        }
        close(duplicate);
        while (!requests.empty()) {
            auto ready = uring_wait_any(requests);
            rejected = false;
            try { requests[ready].result(); }
            catch (const std::system_error &) { rejected = true; }
            require(rejected, "async NVMe command accepted on regular file");
            requests.erase(requests.begin() + ready);
        }
        require(uring_read(descriptor, probe.data(), probe.size(), 0) == 4096,
                "one failed CQE poisoned dispatcher");
        close(descriptor);
        std::cout << "PASS: shared ring, 128 callers, async handles, wait-any, data, short reads, EOF and failed CQE isolation\n";
        descriptor = -1;
        if (argc == 3) test_cemu(argv[2]);
    } catch (const std::exception &error) {
        if (descriptor >= 0) close(descriptor);
        std::cerr << error.what() << '\n';
        return 1;
    }
}

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>

#define MFLASHKV_BUILD_DLL
#include "mflashkv_c.h"
#include "mflashkv/win_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t kPageBytes = mflashkv::kBlockBytes; // 4096
constexpr uint32_t kMaxCoalesceBlocks = 32;            // 128 KiB max coalesced NVMe transfer

std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s)
        return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0)
        return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    if (!w.empty() && w.back() == L'\0')
        w.pop_back();
    return w;
}

struct IoOpSlot {
    OVERLAPPED ov{};
    uint32_t expected_bytes = 0;
    uint32_t first_req = 0;
    uint32_t num_blocks = 0;
};

struct AsyncWriteJob {
    std::vector<uint64_t> block_ids;
    uint8_t* aligned_buf = nullptr;
    size_t buf_bytes = 0;
    ~AsyncWriteJob() {
        if (aligned_buf)
            _aligned_free(aligned_buf);
    }
    AsyncWriteJob() = default;
    AsyncWriteJob(const AsyncWriteJob&) = delete;
    AsyncWriteJob& operator=(const AsyncWriteJob&) = delete;
    AsyncWriteJob(AsyncWriteJob&& o) noexcept
        : block_ids(std::move(o.block_ids)), aligned_buf(o.aligned_buf), buf_bytes(o.buf_bytes) {
        o.aligned_buf = nullptr;
        o.buf_bytes = 0;
    }
    AsyncWriteJob& operator=(AsyncWriteJob&& o) noexcept {
        if (this != &o) {
            if (aligned_buf)
                _aligned_free(aligned_buf);
            block_ids = std::move(o.block_ids);
            aligned_buf = o.aligned_buf;
            buf_bytes = o.buf_bytes;
            o.aligned_buf = nullptr;
            o.buf_bytes = 0;
        }
        return *this;
    }
};

} // namespace

struct MFlashKvFile {
    // Separate read-only and write handles/IOCPs so decode reads never block behind background writes
    // on a shared mutex (read/write consistency is enforced by drain_if_conflicting on inflight_blocks).
    HANDLE r_handle = INVALID_HANDLE_VALUE;
    HANDLE r_iocp = nullptr;
    bool r_skip_on_success = false;
    HANDLE w_handle = INVALID_HANDLE_VALUE;
    HANDLE w_iocp = nullptr;
    bool w_skip_on_success = false;

    uint64_t num_blocks = 0;
    uint32_t queue_depth = 256;
    bool writable = false;
    bool no_buffering = true;

    std::atomic<uint64_t> read_blocks{0};
    std::atomic<uint64_t> write_blocks{0};
    std::atomic<uint64_t> read_ops{0};
    std::atomic<uint64_t> write_ops{0};
    std::atomic<uint64_t> read_ns{0};
    std::atomic<uint64_t> write_ns{0};
    std::atomic<uint64_t> async_write_blocks{0};
    std::atomic<uint64_t> errors{0};

    struct Run {
        uint64_t start_block;
        uint32_t first_idx;
        uint32_t len;
    };
    struct SortItem {
        uint64_t block_id;
        uint32_t orig_idx;
    };
    struct IoChannel {
        std::mutex mu;
        std::vector<IoOpSlot> slots;
        std::vector<OVERLAPPED_ENTRY> entries;
        std::vector<SortItem> order;
        std::vector<uint64_t> unique_blocks;
        std::vector<uint32_t> unique_pos;
        std::vector<Run> runs;
        std::vector<uint32_t> free_slots;
        uint8_t* dma_bounce = nullptr;
        size_t dma_bounce_bytes = 0;

        uint8_t* ensure_bounce(size_t need) {
            if (dma_bounce_bytes < need) {
                if (dma_bounce)
                    _aligned_free(dma_bounce);
                dma_bounce = static_cast<uint8_t*>(_aligned_malloc(need, kPageBytes));
                dma_bounce_bytes = dma_bounce ? need : 0;
            }
            return dma_bounce;
        }

        ~IoChannel() {
            if (dma_bounce)
                _aligned_free(dma_bounce);
        }
    };

    IoChannel r_ch;
    IoChannel w_ch;

    // Background async write worker (keeps decode path completely non-blocking on KV flushes).
    std::mutex async_mu;
    std::condition_variable async_cv;
    std::condition_variable drain_cv;
    std::deque<AsyncWriteJob> async_q;
    std::unordered_set<uint64_t> inflight_blocks;
    std::atomic<uint64_t> pending_jobs{0};
    bool stop_worker = false;
    std::thread worker;

    int run_overlapped_locked(IoChannel& ch,
                              HANDLE h,
                              HANDLE iocp,
                              bool skip_on_success,
                              bool is_write,
                              const uint64_t* block_ids,
                              uint8_t* caller_buf,
                              uint32_t count) {
        if (count == 0)
            return 0;
        if (is_write && !writable)
            return -EACCES;
        if (h == INVALID_HANDLE_VALUE || !iocp)
            return -EIO;

        const auto t0 = Clock::now();
        const uint32_t max_inflight = std::max<uint32_t>(1, std::min<uint32_t>(queue_depth, 1024));
        if (ch.slots.size() < max_inflight)
            ch.slots.resize(max_inflight);
        if (ch.entries.size() < 64)
            ch.entries.resize(64);

        // Sort by block_id so out-of-order requests across MTP verify tokens coalesce into contiguous NVMe transfers.
        ch.order.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t b = block_ids[i];
            if (b >= num_blocks) {
                errors.fetch_add(1, std::memory_order_relaxed);
                return -ERANGE;
            }
            ch.order[i] = {b, i};
        }
        bool already_sorted = true;
        for (uint32_t i = 1; i < count; ++i) {
            if (ch.order[i].block_id < ch.order[i - 1].block_id) {
                already_sorted = false;
                break;
            }
        }
        if (!already_sorted) {
            std::sort(ch.order.begin(), ch.order.end(), [](const SortItem& a, const SortItem& b) {
                return a.block_id < b.block_id || (a.block_id == b.block_id && a.orig_idx < b.orig_idx);
            });
        }

        // Deduplicate block_ids into unique_blocks (on write, last orig_idx wins; on read, scatter to all orig_idx).
        ch.unique_blocks.clear();
        ch.unique_pos.resize(count);
        uint32_t uniq = 0;
        if (is_write) {
            for (uint32_t i = 0; i < count; ++i) {
                if (i + 1 < count && ch.order[i + 1].block_id == ch.order[i].block_id) {
                    continue; // newer entry for same block appears later with higher orig_idx
                }
                ch.unique_blocks.push_back(ch.order[i].block_id);
                ch.unique_pos[uniq++] = ch.order[i].orig_idx;
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                if (i == 0 || ch.order[i].block_id != ch.order[i - 1].block_id) {
                    ch.unique_blocks.push_back(ch.order[i].block_id);
                    ++uniq;
                }
                ch.unique_pos[i] = uniq - 1;
            }
        }

        const size_t total_bytes = size_t(uniq) * kPageBytes;
        uint8_t* aligned_buf = ch.ensure_bounce(total_bytes);
        if (!aligned_buf)
            return -ENOMEM;
        if (is_write) {
            if (already_sorted && uniq == count) {
                std::memcpy(aligned_buf, caller_buf, total_bytes);
            } else {
                for (uint32_t u = 0; u < uniq; ++u) {
                    std::memcpy(aligned_buf + size_t(u) * kPageBytes,
                                caller_buf + size_t(ch.unique_pos[u]) * kPageBytes,
                                kPageBytes);
                }
            }
        }

        // Coalesce consecutive unique blocks into runs up to kMaxCoalesceBlocks (128 KiB).
        ch.runs.clear();
        for (uint32_t i = 0; i < uniq;) {
            uint64_t b0 = ch.unique_blocks[i];
            uint32_t len = 1;
            while (i + len < uniq && len < kMaxCoalesceBlocks &&
                   ch.unique_blocks[i + len] == b0 + len && (b0 + len) < num_blocks) {
                ++len;
            }
            ch.runs.push_back({b0, i, len});
            i += len;
        }

        uint32_t next_run = 0;
        uint32_t inflight = 0;
        ch.free_slots.clear();
        for (uint32_t s = 0; s < max_inflight; ++s)
            ch.free_slots.push_back(max_inflight - 1 - s);

        int first_err = 0;
        uint64_t syscalls = 0;

        auto reap = [&](uint32_t min_reap) -> int {
            uint32_t reaped = 0;
            while (reaped < min_reap && inflight > 0) {
                ULONG removed = 0;
                BOOL ok = GetQueuedCompletionStatusEx(
                    iocp, ch.entries.data(), static_cast<ULONG>(ch.entries.size()), &removed, 30000, FALSE);
                if (!ok) {
                    DWORD gle = GetLastError();
                    std::fprintf(stderr, "MFlashKV IOCP GetQueuedCompletionStatusEx failed: gle=%lu inflight=%u\n",
                                 static_cast<unsigned long>(gle), inflight);
                    errors.fetch_add(1, std::memory_order_relaxed);
                    return -EIO;
                }
                for (ULONG k = 0; k < removed; ++k) {
                    IoOpSlot* psl = reinterpret_cast<IoOpSlot*>(ch.entries[k].lpOverlapped);
                    uint32_t sid = static_cast<uint32_t>(psl - ch.slots.data());
                    IoOpSlot& sl = ch.slots[sid];
                    DWORD xfer = ch.entries[k].dwNumberOfBytesTransferred;
                    if (xfer != sl.expected_bytes) {
                        if (!is_write && xfer < sl.expected_bytes) {
                            std::memset(aligned_buf + size_t(sl.first_req) * kPageBytes + xfer,
                                        0, sl.expected_bytes - xfer);
                        } else if (first_err == 0) {
                            first_err = -EIO;
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    ch.free_slots.push_back(sid);
                    --inflight;
                    ++reaped;
                }
            }
            return 0;
        };

        while (next_run < ch.runs.size() || inflight > 0) {
            while (next_run < ch.runs.size() && !ch.free_slots.empty()) {
                uint32_t sid = ch.free_slots.back();
                ch.free_slots.pop_back();
                const Run& r = ch.runs[next_run++];
                IoOpSlot& sl = ch.slots[sid];
                std::memset(&sl.ov, 0, sizeof(sl.ov));
                const uint64_t byte_off = r.start_block * uint64_t(kPageBytes);
                sl.ov.Offset = static_cast<DWORD>(byte_off & 0xFFFFFFFFULL);
                sl.ov.OffsetHigh = static_cast<DWORD>(byte_off >> 32);
                sl.expected_bytes = r.len * kPageBytes;
                sl.first_req = r.first_idx;
                sl.num_blocks = r.len;

                uint8_t* ptr = aligned_buf + size_t(r.first_idx) * kPageBytes;
                BOOL ok = is_write
                              ? WriteFile(h, ptr, sl.expected_bytes, nullptr, &sl.ov)
                              : ReadFile(h, ptr, sl.expected_bytes, nullptr, &sl.ov);
                ++syscalls;
                if (!ok) {
                    DWORD gle = GetLastError();
                    if (gle == ERROR_IO_PENDING) {
                        ++inflight;
                    } else if (!is_write && gle == ERROR_HANDLE_EOF) {
                        std::memset(ptr, 0, sl.expected_bytes);
                        ch.free_slots.push_back(sid);
                    } else {
                        std::fprintf(stderr, "MFlashKV %s failed: gle=%lu block=%llu len=%u\n",
                                     is_write ? "WriteFile" : "ReadFile",
                                     static_cast<unsigned long>(gle),
                                     static_cast<unsigned long long>(r.start_block), r.len);
                        ch.free_slots.push_back(sid);
                        if (first_err == 0)
                            first_err = -EIO;
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    if (skip_on_success) {
                        DWORD xfer = static_cast<DWORD>(sl.ov.InternalHigh);
                        if (!is_write && xfer < sl.expected_bytes) {
                            std::memset(ptr + xfer, 0, sl.expected_bytes - xfer);
                        }
                        ch.free_slots.push_back(sid);
                    } else {
                        ++inflight;
                    }
                }
            }
            if (inflight > 0) {
                uint32_t need = (next_run < ch.runs.size()) ? 1 : inflight;
                int rc = reap(need);
                if (rc != 0 && first_err == 0)
                    first_err = rc;
                if (rc != 0)
                    break;
            }
        }

        if (!is_write && first_err == 0) {
            if (already_sorted && uniq == count) {
                std::memcpy(caller_buf, aligned_buf, total_bytes);
            } else {
                for (uint32_t i = 0; i < count; ++i) {
                    std::memcpy(caller_buf + size_t(ch.order[i].orig_idx) * kPageBytes,
                                aligned_buf + size_t(ch.unique_pos[i]) * kPageBytes,
                                kPageBytes);
                }
            }
        }

        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
        if (is_write) {
            write_blocks.fetch_add(count, std::memory_order_relaxed);
            write_ops.fetch_add(syscalls, std::memory_order_relaxed);
            write_ns.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
        } else {
            read_blocks.fetch_add(count, std::memory_order_relaxed);
            read_ops.fetch_add(syscalls, std::memory_order_relaxed);
            read_ns.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
        }
        return first_err;
    }

    void worker_loop() {
        for (;;) {
            AsyncWriteJob job;
            {
                std::unique_lock<std::mutex> lk(async_mu);
                async_cv.wait(lk, [&] { return stop_worker || !async_q.empty(); });
                if (stop_worker && async_q.empty())
                    return;
                job = std::move(async_q.front());
                async_q.pop_front();
            }
            {
                std::lock_guard<std::mutex> io_lk(w_ch.mu);
                run_overlapped_locked(w_ch, w_handle, w_iocp, w_skip_on_success, true,
                                      job.block_ids.data(), job.aligned_buf,
                                      static_cast<uint32_t>(job.block_ids.size()));
            }
            {
                std::lock_guard<std::mutex> lk(async_mu);
                for (uint64_t b : job.block_ids)
                    inflight_blocks.erase(b);
                pending_jobs.fetch_sub(1, std::memory_order_release);
                if (async_q.empty() && pending_jobs.load(std::memory_order_acquire) == 0)
                    drain_cv.notify_all();
            }
        }
    }

    void drain_async() {
        if (pending_jobs.load(std::memory_order_acquire) == 0)
            return;
        std::unique_lock<std::mutex> lk(async_mu);
        drain_cv.wait(lk, [&] { return async_q.empty() && pending_jobs.load(std::memory_order_acquire) == 0; });
    }

    void drain_if_conflicting(const uint64_t* block_ids, uint32_t count) {
        if (pending_jobs.load(std::memory_order_acquire) == 0)
            return;
        std::unique_lock<std::mutex> lk(async_mu);
        bool conflict = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (inflight_blocks.find(block_ids[i]) != inflight_blocks.end()) {
                conflict = true;
                break;
            }
        }
        if (conflict) {
            drain_cv.wait(lk, [&] { return async_q.empty() && pending_jobs.load(std::memory_order_acquire) == 0; });
        }
    }

    ~MFlashKvFile() {
        {
            std::lock_guard<std::mutex> lk(async_mu);
            stop_worker = true;
        }
        async_cv.notify_all();
        if (worker.joinable())
            worker.join();
        if (r_iocp)
            CloseHandle(r_iocp);
        if (r_handle != INVALID_HANDLE_VALUE)
            CloseHandle(r_handle);
        if (w_iocp)
            CloseHandle(w_iocp);
        if (w_handle != INVALID_HANDLE_VALUE)
            CloseHandle(w_handle);
    }
};

// ---------------- C ABI (Zero CUDA calls — 100% legal inside cuLaunchHostFunc) ----------------

extern "C" {

MFLASHKV_API MFlashKvFile* mflashkv_file_open(const char* path_utf8,
                                              uint64_t num_blocks,
                                              int writable,
                                              int create_file,
                                              int no_buffering,
                                              uint32_t queue_depth) {
    if (!path_utf8 || !*path_utf8)
        return nullptr;
    std::wstring wpath = utf8_to_wide(path_utf8);
    if (wpath.empty())
        return nullptr;

    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (no_buffering)
        flags |= FILE_FLAG_NO_BUFFERING;

    HANDLE wh = INVALID_HANDLE_VALUE;
    if (writable) {
        DWORD w_access = GENERIC_READ | GENERIC_WRITE;
        DWORD w_share = FILE_SHARE_READ | FILE_SHARE_WRITE;
        DWORD w_disp = create_file ? OPEN_ALWAYS : OPEN_EXISTING;
        wh = CreateFileW(wpath.c_str(), w_access, w_share, nullptr, w_disp, flags, nullptr);
        if (wh == INVALID_HANDLE_VALUE)
            return nullptr;
    }

    if (create_file && writable) {
        // Mark NTFS sparse using a valid OVERLAPPED + event on the overlapped handle so a 10-11 GB
        // 1M-context KV backing file opens instantaneously and allocates 4 KiB clusters on demand!
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        OVERLAPPED ov{};
        ov.hEvent = ev;
        DWORD bytes_ret = 0;
        BOOL sp_ok = DeviceIoControl(wh, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes_ret, ev ? &ov : nullptr);
        if (!sp_ok && ev && GetLastError() == ERROR_IO_PENDING) {
            sp_ok = GetOverlappedResult(wh, &ov, &bytes_ret, TRUE);
        }
        DWORD sp_gle = sp_ok ? 0 : GetLastError();
        if (ev)
            CloseHandle(ev);
        if (!sp_ok) {
            std::fprintf(stderr, "MFlashKV FSCTL_SET_SPARSE failed: gle=%lu\n",
                         static_cast<unsigned long>(sp_gle));
            CloseHandle(wh);
            return nullptr;
        }
        if (num_blocks > 0) {
            LARGE_INTEGER target_size{};
            target_size.QuadPart = static_cast<LONGLONG>(num_blocks * uint64_t(kPageBytes));
            LARGE_INTEGER cur_size{};
            if (!GetFileSizeEx(wh, &cur_size) || cur_size.QuadPart < target_size.QuadPart) {
                if (!SetFilePointerEx(wh, target_size, nullptr, FILE_BEGIN) || !SetEndOfFile(wh)) {
                    CloseHandle(wh);
                    return nullptr;
                }
            }
        }
    }

    // Separate read-only handle so decode reads never contend with async writes on the same kernel file object/mutex.
    HANDLE rh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, flags, nullptr);
    if (rh == INVALID_HANDLE_VALUE) {
        if (wh != INVALID_HANDLE_VALUE)
            CloseHandle(wh);
        return nullptr;
    }

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(rh, &fsize) || fsize.QuadPart <= 0) {
        CloseHandle(rh);
        if (wh != INVALID_HANDLE_VALUE)
            CloseHandle(wh);
        return nullptr;
    }
    const uint64_t actual_blocks = static_cast<uint64_t>(fsize.QuadPart) / kPageBytes;
    if (actual_blocks == 0) {
        CloseHandle(rh);
        if (wh != INVALID_HANDLE_VALUE)
            CloseHandle(wh);
        return nullptr;
    }

    auto* f = new (std::nothrow) MFlashKvFile();
    if (!f) {
        CloseHandle(rh);
        if (wh != INVALID_HANDLE_VALUE)
            CloseHandle(wh);
        return nullptr;
    }
    f->r_handle = rh;
    f->w_handle = wh;
    f->num_blocks = (num_blocks > 0 && num_blocks < actual_blocks) ? num_blocks : actual_blocks;
    f->queue_depth = std::max<uint32_t>(2, std::min<uint32_t>(queue_depth ? queue_depth : 256, 2048));
    f->writable = writable != 0;
    f->no_buffering = no_buffering != 0;

    f->r_iocp = CreateIoCompletionPort(rh, nullptr, 0, 0);
    if (!f->r_iocp) {
        delete f;
        return nullptr;
    }
    f->r_skip_on_success = SetFileCompletionNotificationModes(
        rh, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE) != 0;

    if (f->writable) {
        f->w_iocp = CreateIoCompletionPort(wh, nullptr, 0, 0);
        if (!f->w_iocp) {
            delete f;
            return nullptr;
        }
        f->w_skip_on_success = SetFileCompletionNotificationModes(
            wh, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE) != 0;
        f->worker = std::thread([f] { f->worker_loop(); });
    }
    return f;
}

MFLASHKV_API void mflashkv_file_close(MFlashKvFile* file) {
    delete file;
}

MFLASHKV_API int mflashkv_file_read_blocks(MFlashKvFile* file,
                                           const uint64_t* block_ids,
                                           uint8_t* aligned_dst,
                                           uint32_t count) {
    if (!file || (!block_ids && count > 0) || (!aligned_dst && count > 0))
        return -EINVAL;
    file->drain_if_conflicting(block_ids, count);
    std::lock_guard<std::mutex> lk(file->r_ch.mu);
    return file->run_overlapped_locked(file->r_ch, file->r_handle, file->r_iocp,
                                       file->r_skip_on_success, false, block_ids, aligned_dst, count);
}

MFLASHKV_API int mflashkv_file_write_blocks(MFlashKvFile* file,
                                            const uint64_t* block_ids,
                                            const uint8_t* aligned_src,
                                            uint32_t count) {
    if (!file || (!block_ids && count > 0) || (!aligned_src && count > 0))
        return -EINVAL;
    file->drain_async();
    std::lock_guard<std::mutex> lk(file->w_ch.mu);
    return file->run_overlapped_locked(file->w_ch, file->w_handle, file->w_iocp,
                                       file->w_skip_on_success, true, block_ids,
                                       const_cast<uint8_t*>(aligned_src), count);
}

MFLASHKV_API int mflashkv_file_write_blocks_async(MFlashKvFile* file,
                                                  const uint64_t* block_ids,
                                                  const uint8_t* src,
                                                  uint32_t count) {
    if (!file || !file->writable || (!block_ids && count > 0) || (!src && count > 0))
        return -EINVAL;
    if (count == 0)
        return 0;

    AsyncWriteJob job;
    job.buf_bytes = size_t(count) * kPageBytes;
    job.aligned_buf = static_cast<uint8_t*>(_aligned_malloc(job.buf_bytes, kPageBytes));
    if (!job.aligned_buf)
        return -ENOMEM;
    std::memcpy(job.aligned_buf, src, job.buf_bytes);
    job.block_ids.assign(block_ids, block_ids + count);
    file->async_write_blocks.fetch_add(count, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(file->async_mu);
        for (uint32_t i = 0; i < count; ++i)
            file->inflight_blocks.insert(block_ids[i]);
        file->pending_jobs.fetch_add(1, std::memory_order_release);
        file->async_q.push_back(std::move(job));
    }
    file->async_cv.notify_one();
    return 0;
}

MFLASHKV_API int mflashkv_file_drain_writes(MFlashKvFile* file) {
    if (!file)
        return -EINVAL;
    file->drain_async();
    return 0;
}

MFLASHKV_API void mflashkv_file_stats(const MFlashKvFile* file, MFlashKvStats* out) {
    if (!file || !out)
        return;
    out->read_blocks = file->read_blocks.load(std::memory_order_relaxed);
    out->write_blocks = file->write_blocks.load(std::memory_order_relaxed);
    out->read_ops = file->read_ops.load(std::memory_order_relaxed);
    out->write_ops = file->write_ops.load(std::memory_order_relaxed);
    out->read_ns = file->read_ns.load(std::memory_order_relaxed);
    out->write_ns = file->write_ns.load(std::memory_order_relaxed);
    out->async_write_blocks = file->async_write_blocks.load(std::memory_order_relaxed);
    out->errors = file->errors.load(std::memory_order_relaxed);
}

} // extern "C"

// ---------------- Full mflashkv::win_cuda C++ CUDA Backend ----------------

namespace mflashkv::win_cuda {

namespace detail {
struct BufferResources {
    uint8_t* base = nullptr;
    uint64_t bytes = 0;
};

struct LinkResources {
    MFlashKvFile* file = nullptr;
    uint64_t link_id = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
    uint32_t queue_depth = 256;
    bool writable = false;
    DeviceLink* device_link = nullptr;
    IoContext* ctx = nullptr;
};
} // namespace detail

struct PendingBatch {
    IoBatch batch{};
    Operation op = Operation::Read;
};

struct IoContext {
    int gpu = 0;
    uint32_t staging_blocks = 2048;
    uint8_t* pinned_stage = nullptr;
    uint8_t* pinned_stage_dev = nullptr; // device alias when mapped
    uint64_t next_link_id = 1;
    std::mutex mu;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::unordered_map<cudaStream_t, std::vector<PendingBatch>> pending;
};

namespace {

// GPU kernel to gather or scatter 4 KiB pages between arbitrary GPU IoRequest addresses
// and a contiguous pinned/device staging buffer in one single launch!
__global__ void k_gather_pages(const mflashkv::IoRequest* items,
                               uint32_t offset,
                               uint32_t count,
                               uint8_t* stage) {
    uint32_t idx = blockIdx.x;
    if (idx >= count)
        return;
    const uint4* src = reinterpret_cast<const uint4*>(items[offset + idx].address);
    uint4* dst = reinterpret_cast<uint4*>(stage + size_t(idx) * mflashkv::kBlockBytes);
    // 4096 bytes = 256 x uint4 (16 bytes each) -> 256 threads copy one full 4 KiB page in 1 instruction!
    dst[threadIdx.x] = src[threadIdx.x];
}

__global__ void k_scatter_pages(const mflashkv::IoRequest* items,
                                uint32_t offset,
                                uint32_t count,
                                const uint8_t* stage,
                                mflashkv::IoStatus* results,
                                mflashkv::IoCode status_code) {
    uint32_t idx = blockIdx.x;
    if (idx >= count)
        return;
    const uint4* src = reinterpret_cast<const uint4*>(stage + size_t(idx) * mflashkv::kBlockBytes);
    uint4* dst = reinterpret_cast<uint4*>(items[offset + idx].address);
    dst[threadIdx.x] = src[threadIdx.x];
    if (threadIdx.x == 0 && results) {
        results[offset + idx] = {status_code, 0, 0, 0};
    }
}

__global__ void k_mark_status(mflashkv::IoStatus* results,
                              uint32_t offset,
                              uint32_t count,
                              mflashkv::IoCode code) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && results)
        results[offset + i] = {code, 0, 0, 0};
}

} // namespace

int create_context(const ContextOptions& opts, IoContext** out) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    if (cudaSetDevice(opts.gpu) != cudaSuccess)
        return -ENODEV;

    auto* ctx = new (std::nothrow) IoContext();
    if (!ctx)
        return -ENOMEM;
    ctx->gpu = opts.gpu;
    ctx->staging_blocks = std::max<uint32_t>(64, opts.staging_blocks ? opts.staging_blocks : 2048);

    const size_t stage_bytes = size_t(ctx->staging_blocks) * kPageBytes;
    cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&ctx->pinned_stage), stage_bytes,
                                   cudaHostAllocMapped | cudaHostAllocPortable);
    if (ce != cudaSuccess) {
        delete ctx;
        return -ENOMEM;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&ctx->pinned_stage_dev), ctx->pinned_stage, 0);
    if (ce != cudaSuccess) {
        cudaFreeHost(ctx->pinned_stage);
        delete ctx;
        return -EIO;
    }
    *out = ctx;
    return 0;
}

int close_context(IoContext** pctx) {
    if (!pctx || !*pctx)
        return 0;
    IoContext* ctx = *pctx;
    cudaSetDevice(ctx->gpu);
    cudaDeviceSynchronize();
    for (auto& l : ctx->links) {
        if (l) {
            if (l->file)
                mflashkv_file_close(l->file);
            if (l->device_link)
                cudaFree(l->device_link);
        }
    }
    if (ctx->pinned_stage)
        cudaFreeHost(ctx->pinned_stage);
    delete ctx;
    *pctx = nullptr;
    return 0;
}

int register_buffer(IoContext* ctx, void* gpu_address, size_t bytes, IoBuffer* out) {
    if (!ctx || !gpu_address || bytes < kPageBytes || !out)
        return -EINVAL;
    auto res = std::make_unique<detail::BufferResources>();
    res->base = static_cast<uint8_t*>(gpu_address);
    res->bytes = bytes;
    out->context = ctx;
    out->view = {res->base, res->bytes, 1};
    out->resources = res.get();
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->buffers.push_back(std::move(res));
    return 0;
}

int unregister_buffer(IoBuffer* buf) {
    if (!buf || !buf->context)
        return 0;
    std::lock_guard<std::mutex> lk(buf->context->mu);
    auto& v = buf->context->buffers;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& p) { return p.get() == buf->resources; }), v.end());
    buf->context = nullptr;
    buf->resources = nullptr;
    buf->view = {};
    return 0;
}

int open_link(IoContext* ctx, const LinkOptions& opts, IoLink* out) {
    if (!ctx || !opts.path || !out)
        return -EINVAL;
    cudaSetDevice(ctx->gpu);

    const uint64_t total_needed = opts.block_count ? (opts.first_block + opts.block_count) : 0;
    MFlashKvFile* file = mflashkv_file_open(opts.path, total_needed, opts.writable ? 1 : 0,
                                            opts.create ? 1 : 0, opts.no_buffering ? 1 : 0,
                                            opts.queue_depth);
    if (!file)
        return -EIO;
    if (opts.first_block >= file->num_blocks) {
        mflashkv_file_close(file);
        return -ERANGE;
    }
    const uint64_t avail = file->num_blocks - opts.first_block;
    const uint64_t count = (opts.block_count == 0) ? avail : std::min(opts.block_count, avail);

    auto res = std::make_unique<detail::LinkResources>();
    res->file = file;
    res->first_block = opts.first_block;
    res->block_count = count;
    res->queue_depth = file->queue_depth;
    res->writable = opts.writable;
    res->ctx = ctx;

    DeviceLink h_dev{};
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        res->link_id = ctx->next_link_id++;
    }
    h_dev.link_id = res->link_id;
    h_dev.first_block = res->first_block;
    h_dev.block_count = res->block_count;
    h_dev.queue_depth = res->queue_depth;
    h_dev.host_link = res.get();

    if (cudaMalloc(reinterpret_cast<void**>(&res->device_link), sizeof(DeviceLink)) != cudaSuccess) {
        mflashkv_file_close(file);
        return -ENOMEM;
    }
    if (cudaMemcpy(res->device_link, &h_dev, sizeof(DeviceLink), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(res->device_link);
        mflashkv_file_close(file);
        return -EIO;
    }

    out->context = ctx;
    out->link_id = res->link_id;
    out->device = res->device_link;
    out->resources = res.get();
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->links.push_back(std::move(res));
    }
    return 0;
}

int close_link(IoLink* link) {
    if (!link || !link->context || !link->resources)
        return 0;
    IoContext* ctx = link->context;
    detail::LinkResources* r = link->resources;
    if (r->file) {
        mflashkv_file_close(r->file);
        r->file = nullptr;
    }
    if (r->device_link) {
        cudaFree(r->device_link);
        r->device_link = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        auto& v = ctx->links;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& p) { return p.get() == r; }), v.end());
    }
    link->context = nullptr;
    link->device = nullptr;
    link->resources = nullptr;
    return 0;
}

int query_stats(const IoLink* link, LinkStatistics* out) {
    if (!link || !link->resources || !link->resources->file || !out)
        return -EINVAL;
    MFlashKvStats st{};
    mflashkv_file_stats(link->resources->file, &st);
    out->read_blocks = st.read_blocks;
    out->write_blocks = st.write_blocks;
    out->read_syscalls = st.read_ops;
    out->write_syscalls = st.write_ops;
    out->read_ns = st.read_ns;
    out->write_ns = st.write_ns;
    out->failures = st.errors;
    return 0;
}

int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream, Operation op) {
    if (num_batches == 0)
        return 0;
    if (!d_batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;

    std::vector<IoBatch> h_batches(num_batches);
    if (cudaMemcpyAsync(h_batches.data(), d_batches, sizeof(IoBatch) * num_batches,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return -EIO;
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return -EIO;

    for (uint32_t bi = 0; bi < num_batches; ++bi) {
        const IoBatch& b = h_batches[bi];
        if (!b.link || !b.requests.count)
            return -EINVAL;
        DeviceLink h_dl{};
        if (cudaMemcpy(&h_dl, b.link, sizeof(DeviceLink), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -EIO;
        detail::LinkResources* lr = h_dl.host_link;
        if (!lr || !lr->ctx || !lr->file)
            return -EINVAL;
        std::lock_guard<std::mutex> lk(lr->ctx->mu);
        lr->ctx->pending[stream].push_back({b, op});
    }
    return 0;
}

int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream) {
    if (num_batches == 0)
        return 0;
    if (!d_batches)
        return -EINVAL;

    IoBatch first{};
    if (cudaMemcpy(&first, d_batches, sizeof(IoBatch), cudaMemcpyDeviceToHost) != cudaSuccess)
        return -EIO;
    DeviceLink h_dl{};
    if (cudaMemcpy(&h_dl, first.link, sizeof(DeviceLink), cudaMemcpyDeviceToHost) != cudaSuccess)
        return -EIO;
    IoContext* ctx = h_dl.host_link ? h_dl.host_link->ctx : nullptr;
    if (!ctx)
        return -EINVAL;

    std::vector<PendingBatch> work;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        auto it = ctx->pending.find(stream);
        if (it == ctx->pending.end())
            return 0;
        work = std::move(it->second);
        ctx->pending.erase(it);
    }

    for (const PendingBatch& pb : work) {
        const IoBatch& b = pb.batch;
        DeviceLink dl{};
        if (cudaMemcpy(&dl, b.link, sizeof(DeviceLink), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -EIO;
        detail::LinkResources* lr = dl.host_link;

        uint32_t count = 0;
        if (cudaMemcpyAsync(&count, b.requests.count, sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return -EIO;
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            return -EIO;
        if (count == 0)
            continue;
        if (count > b.requests.capacity) {
            if (b.results) {
                k_mark_status<<<(b.requests.capacity + 255) / 256, 256, 0, stream>>>(
                    b.results, 0, b.requests.capacity, IoCode::NotCompleted);
            }
            continue;
        }

        std::vector<IoRequest> h_items(count);
        if (cudaMemcpy(h_items.data(), b.requests.items, sizeof(IoRequest) * count,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return -EIO;

        std::vector<uint64_t> block_ids(count);
        for (uint32_t i = 0; i < count; ++i)
            block_ids[i] = lr->first_block + h_items[i].block_id;

        const uint32_t wave_cap = ctx->staging_blocks;
        for (uint32_t off = 0; off < count; off += wave_cap) {
            const uint32_t n = std::min(wave_cap, count - off);
            if (pb.op == Operation::Read) {
                int rc = mflashkv_file_read_blocks(lr->file, block_ids.data() + off,
                                                   ctx->pinned_stage, n);
                IoCode code = (rc == 0) ? IoCode::Success : IoCode::NvmeError;
                k_scatter_pages<<<n, 256, 0, stream>>>(
                    b.requests.items, off, n, ctx->pinned_stage_dev, b.results, code);
            } else {
                k_gather_pages<<<n, 256, 0, stream>>>(
                    b.requests.items, off, n, ctx->pinned_stage_dev);
                if (cudaStreamSynchronize(stream) != cudaSuccess)
                    return -EIO;
                int rc = mflashkv_file_write_blocks(lr->file, block_ids.data() + off,
                                                    ctx->pinned_stage, n);
                IoCode code = (rc == 0) ? IoCode::Success : IoCode::NvmeError;
                if (b.results) {
                    k_mark_status<<<(n + 255) / 256, 256, 0, stream>>>(b.results, off, n, code);
                }
            }
        }
    }
    return 0;
}

} // namespace mflashkv::win_cuda

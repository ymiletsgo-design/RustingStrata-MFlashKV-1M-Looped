#pragma once
#include "batch.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace mflashkv::win_cuda {

struct IoContext;
namespace detail {
struct BufferResources;
struct LinkResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    uint32_t staging_blocks = 2048; // 4 KiB pinned DMA staging slots (8 MiB default)
    uint32_t io_threads = 0;        // 0 = auto (IOCP completion workers)
    uint64_t timeout_ns = 10000000000ULL;
};

struct LinkOptions {
    const char* path = nullptr;     // UTF-8 path to backing file on NVMe SSD
    uint64_t first_block = 0;       // starting 4 KiB block inside the file
    uint64_t block_count = 0;       // 0 = rest of existing file; >0 = size when create=true
    uint32_t queue_depth = 256;     // max concurrent 4 KiB NVMe ops per wave (2..2048)
    bool writable = false;
    bool create = false;            // create/resize backing file to (first_block + block_count)*4096
    bool no_buffering = true;       // FILE_FLAG_NO_BUFFERING: bypass Windows RAM page cache
};

struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};

struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

struct LinkStatistics {
    uint64_t read_blocks = 0;
    uint64_t write_blocks = 0;
    uint64_t read_syscalls = 0;
    uint64_t write_syscalls = 0;
    uint64_t batches = 0;
    uint64_t failures = 0;
    uint64_t read_ns = 0;
    uint64_t write_ns = 0;
};

struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
    uint32_t queue_depth = 256;
    uint32_t fault = 0;
    detail::LinkResources* host_link = nullptr;
};

struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};

// Host management API mirroring mflashkv::cuda (returns 0 or -errno).
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
[[nodiscard]] int close_context(IoContext**);

[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);

[[nodiscard]] int open_link(IoContext*, const LinkOptions&, IoLink*);
[[nodiscard]] int close_link(IoLink*);
[[nodiscard]] int query_stats(const IoLink*, LinkStatistics*);

// Stream-ordered 4 KiB batch I/O API matching mflashkv::cuda::submit_batches / finish_batches.
// Accepts device-side IoBatch descriptors (device-side items, count, and results).
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream);

} // namespace mflashkv::win_cuda

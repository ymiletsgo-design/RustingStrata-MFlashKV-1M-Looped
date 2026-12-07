#pragma once
#include <stdint.h>

#ifdef _WIN32
#  ifdef MFLASHKV_BUILD_DLL
#    define MFLASHKV_API __declspec(dllexport)
#  else
#    define MFLASHKV_API __declspec(dllimport)
#  endif
#else
#  define MFLASHKV_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MFlashKvFile MFlashKvFile;

typedef struct MFlashKvStats {
    uint64_t read_blocks;
    uint64_t write_blocks;
    uint64_t read_ops;
    uint64_t write_ops;
    uint64_t read_ns;
    uint64_t write_ns;
    uint64_t async_write_blocks;
    uint64_t errors;
} MFlashKvStats;

// Open or create a 4 KiB-sector-aligned NVMe backing file using Win32 OVERLAPPED + NO_BUFFERING + IOCP.
// Safe to call from host setup; all subsequent read/write_host calls perform ZERO CUDA API calls
// and are 100% legal inside cuLaunchHostFunc (CUDA Graph callbacks).
MFLASHKV_API MFlashKvFile* mflashkv_file_open(const char* path_utf8,
                                              uint64_t num_blocks,
                                              int writable,
                                              int create_file,
                                              int no_buffering,
                                              uint32_t queue_depth);

MFLASHKV_API void mflashkv_file_close(MFlashKvFile* file);

// Read `count` 4 KiB blocks (given by `block_ids[0..count]`) in parallel over Win32 OVERLAPPED IOCP
// into 4 KiB-aligned host buffer `aligned_dst` (stride = 4096 bytes per block).
// Automatically coalesces contiguous block runs (up to 128 KiB per NVMe command) and drains any
// conflicting in-flight async writes first. Returns 0 on success, negative errno on failure.
MFLASHKV_API int mflashkv_file_read_blocks(MFlashKvFile* file,
                                           const uint64_t* block_ids,
                                           uint8_t* aligned_dst,
                                           uint32_t count);

// Synchronous overlapped write of `count` 4 KiB blocks from 4 KiB-aligned `aligned_src` to NVMe SSD.
// Automatically coalesces contiguous runs. Returns 0 on success, negative errno on failure.
MFLASHKV_API int mflashkv_file_write_blocks(MFlashKvFile* file,
                                            const uint64_t* block_ids,
                                            const uint8_t* aligned_src,
                                            uint32_t count);

// Asynchronous write of `count` 4 KiB blocks (copies payload into internal 4 KiB-aligned ring and
// completes on background IOCP writer thread while GPU runs next layers). Zero stall on decode!
MFLASHKV_API int mflashkv_file_write_blocks_async(MFlashKvFile* file,
                                                  const uint64_t* block_ids,
                                                  const uint8_t* src,
                                                  uint32_t count);

// Wait for all pending asynchronous writes to finish.
MFLASHKV_API int mflashkv_file_drain_writes(MFlashKvFile* file);

// Query cumulative telemetry.
MFLASHKV_API void mflashkv_file_stats(const MFlashKvFile* file, MFlashKvStats* out);

#ifdef __cplusplus
}
#endif

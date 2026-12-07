# MFlashKV Windows + CUDA (`sm_89` / Consumer RTX) Backend

This backend ports MiniMax's MFlashKV 4 KiB block-I/O architecture to standard Windows 10/11 desktops with consumer NVIDIA RTX GPUs (tested on **RTX 4060 Ti 8 GB, `sm_89`** + **Kingston NV2 NVMe SSD**), without requiring Linux, `mflashkv_target.ko`, Hopper (`sm_90+`), DOCA GPUNetIO, or a RoCEv2 NIC.

## Architecture

- **NVMe Transport (`src/win_cuda/host.cu`)**:
  - Uses Win32 `CreateFileW` with `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS` plus a Win32 I/O Completion Port (`GetQueuedCompletionStatusEx`) for deep concurrent 4 KiB NVMe queues (queue depth up to 2048).
  - Bypasses the Windows filesystem page cache (`FILE_FLAG_NO_BUFFERING`) so cold KV blocks stored on SSD do not evict hot MoE model weights from system RAM.
  - Marks newly created backing files as NTFS sparse (`FSCTL_SET_SPARSE`) so a 1M-token (11 GiB) backing file opens instantaneously and only consumes disk clusters for committed tokens.
  - Automatically coalesces contiguous 4 KiB block runs up to 128 KiB per NVMe command and offloads KV flushes onto an asynchronous background IOCP writer thread with conflict-aware read draining.
- **CUDA Data Path**:
  - Allocates 4 KiB-aligned GPU-mapped pinned staging buffers (`cudaHostAlloc` with `cudaHostAllocMapped | cudaHostAllocPortable`, zero UVA assumption — fully compatible with Windows WDDM).
  - Exposes both the C++ `mflashkv::win_cuda::submit_batches` / `finish_batches` API (matching `include/mflashkv/batch.hpp`) and a zero-CUDA-call C ABI (`src/win_cuda/mflashkv_c.h`) safe to invoke directly from `cuLaunchHostFunc` inside CUDA Graphs.

## Build & Benchmark

```cmd
build_win_cuda.cmd
build\win_cuda\mflashkv_bench.exe bench_kv.bin 65536
```

Measured on RTX 4060 Ti 8 GB (`sm_89`) + Kingston SNV2S1000G NVMe SSD:
- Sequential VRAM -> NVMe write: **552 MB/s**
- Random 4 KiB SSD -> VRAM reads: **0.298 ms** for 16 blocks (**53.7k IOPS**), **0.745 ms** for 64 blocks (**85.9k IOPS**), **3.885 ms** for 512 blocks (**131.8k IOPS**), bit-exact verified.

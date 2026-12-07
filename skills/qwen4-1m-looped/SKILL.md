---
name: qwen4-1m-looped
description: >-
  Run and integrate Qwen4-35B-A3B (UD-IQ4_XS) at full 1,048,576 (1M) token
  context on an 8 GB NVIDIA GPU on Windows using MFlashKV NVMe IOCP KV offload
  plus the 24.4 MB Looped-Qwen4-35B-A3B v2.2 recurrence bridge (`L12..27` up to
  72 effective layers). Includes per-request `"loop_passes": 1 | 2 | 3` routing,
  MTP speculative decoding, and AVX-512 VNNI `--fast-cpu` MoE offloading.
license: MIT
---

# Qwen4-35B-A3B on 8 GB VRAM: 1M Context (`MFlashKV`) + Looped `T=3` (`72L`)

This skill describes how to build, run, and call this repository's combined stack on a single **8 GB CUDA GPU (Windows 11, sm_89+)** + **NVMe SSD**:

1. **MFlashKV Windows+CUDA Port (`mflashkv-wincuda/`):**
   - Win32 Overlapped + `FILE_FLAG_NO_BUFFERING` + `FSCTL_SET_SPARSE` NTFS sparse NVMe paging (`899 MB/s` sequential write, `127.8K IOPS` 512-block random 4 KiB read).
   - Lock-free mapped pinned mailbox (`mflashkv_post_req` -> `mflashkv-mb`) avoiding WDDM `cuLaunchHostFunc` overhead, compatible with CUDA Graphs.
   - Multi-wave online-softmax paged prefill (`attn_prefill_paged_256` with `ml_buf`), reading each SSD KV block at most once.
   - Compressed `int8 + f32` QSA indexer pool (`363 MB` total across all 11 QSA layers at `1,048,576` context — `3.9x` smaller than `f32`).
2. **Looped-Qwen4-35B-A3B v2.2 Pure-Recurrence Bridge (`src/loop_adapter.rs`):**
   - Loads `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best.safetensors`, `lora_rank = 0`, 100% frozen base weights).
   - `T=1` (40 layers) is bit-identical to stock; `T=2` (56L) and `T=3` (72L) loop `L12..27` with `FourStreamWorkspaceEntry` + 4 QSA boundary `GroupedCrossPassMixer`s (`L15, 19, 23, 27`), separated per-pass KV/DeltaNet caches, and `CpuWorker` mailbox schedule.
   - Supports per-request `"loop_passes": 1 | 2 | 3` in OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` payloads without restarting the server.

## Build From Source (Windows 11 + CUDA 12.x/13.x + MSVC)

```cmd
:: 1. Build native MFlashKV Windows+CUDA DLL
cd mflashkv-wincuda
call build_win_cuda.cmd

:: 2. Build RustingStrata
cd ..
cargo build --release
copy target\release\rustingstrata.exe rustingstrata-mflashkv.exe
copy mflashkv-wincuda\build\win_cuda\mflashkv_wincuda.dll .
```

## Model & Adapter Artifacts

- **Base GGUF:** `Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS` (or any `qwen4exp` GGUF).
- **Looped Adapter:** `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best.safetensors` + `ckpt_best.json`, MIT license).

## Recommended Launch Profiles (RTX 4060 Ti 8 GB + 6-core Zen 4)

### Profile 1: 1M Context + Looped `T=3` (72 Layers, Deep Reasoning)
```cmd
set STRATA_NVRTC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64\nvrtc64_130_0.dll
rustingstrata-mflashkv.exe serve ^
  --model weights\Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS-00001-of-00002.gguf ^
  --gpu --mflashkv ^
  --loop-adapter adapters\Looped-Qwen4-35B-A3B\ckpt_best.safetensors --loop-passes 3 ^
  --ctx 1048576 --kv q4 --threads 6 --chunk 512 --mtp 2 --fast-cpu --vram-margin 256 ^
  --cache-ram 0 --reasoning-effort xhigh --max-tokens 24576 ^
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 --addr 127.0.0.1:18241 --pretty --graph
```

### Profile 2: Turbo 1M (`T=1`, 40 Layers, Max Experts in VRAM)
Omit `--loop-adapter` to free ~500 MB of extra-pass state for `+348` additional hot GPU experts (`2,285-2,326` resident experts, `~42.7 tok/s` decode).

## API Usage for AI Agents

- **OpenAI Base URL:** `http://127.0.0.1:18241/v1`
- **Anthropic Endpoint:** `http://127.0.0.1:18241/v1/messages`
- **Model Name:** `Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS`
- **Per-Request Depth & Effort Routing:**
  - Deep planning / tool state / code repair (fewer `<think>` tokens): `"loop_passes": 3, "reasoning_effort": "xhigh"`
  - Fast long-context lookup / simple coding: `"loop_passes": 1, "reasoning_effort": "low"` (or `"off"`)
  - `reasoning_effort` values supported by `qwen4exp`: `"off"`, `"low"`, `"high"`, `"xhigh"`.

# MFlashKV 1M + Looped-Qwen4 v2.2 on Windows 8 GB VRAM

This branch (`mflashkv-looped-qwen4`) extends [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) with:

1. **Windows + CUDA (`sm_89+`) MFlashKV NVMe Offload ([`mflashkv-wincuda/`](../mflashkv-wincuda/docs/WINDOWS_CUDA.md)):**
   - Sparse 4 KiB NVMe backing via Win32 `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)`, `FSCTL_SET_SPARSE`, and IOCP (`NumberOfConcurrentThreads = 0`).
   - Only 16,384 hot tokens/layer stay in VRAM (`99 MB` at `--kv q4`), while the full `1,048,576`-token KV lives sparsely on NVMe (`1.56 GiB` physical disk used at 132K tokens, `11-19 GiB` logical ceiling).
   - All QSA indexer pools (`3,7,11,15,19,23,27,31,35,39` + MTP `40` + extra loop passes) are quantized to `int8 + f32` (`363 MB` total at 1M context, `3.9x` smaller than `f32`).
   - Multi-wave online-softmax paged prefill (`attn_prefill_paged_256` with `ml_buf`) guarantees every required SSD block is fetched at most once per prefill chunk.

2. **Looped-Qwen4-35B-A3B (`v2.2`, 24.4 MB Zero-LoRA Pure Recurrence):**
   - Runs [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`ckpt_best.safetensors` / `ckpt_best_alesha_v3.safetensors`) natively over `L12..27` (`T=2` -> 56L, `T=3` -> 72L).
   - Separate DeltaNet & QSA caches per extra pass, extended `CpuWorker` mailbox schedule across passes, CUDA-Graph key isolation per `loop_passes`, and optional `--loop-cd-omega` before Coda.
   - Live per-request `"loop_passes": 1 | 2 | 3` switching without server restart.

## Verified Benchmarks (RTX 4060 Ti 8 GB + Ryzen 5 7500F + Kingston NV2 1 TB)

| Configuration (`UD-IQ4_XS`, 1M ctx) | GPU Weights+State | Resident GPU Experts | Decode Speed | Notes |
|---|---:|---:|---:|---|
| Stock `160K` baseline (no MFlashKV) | `3,665 MB` (`900 MB` KV) | `1,824 / 10,496` | `~36 tok/s` | OOM at `>= 200K` |
| **1M MFlashKV Turbo (`T=1`, `mtp 2`, `--fast-cpu`)** | **`2,975–3,038 MB`** (`99 MB` KV) | **`2,285–2,326 / 10,496`** (`80%` hit) | **`40.8–42.7 tok/s`** | Exact 132,112-tok retrieval (`85319`), prefill `253 tok/s`, warm follow-up `1.97s` |
| **1M MFlashKV + Looped `T=3` (`72L`, `xhigh`, `mtp 2`)** | **`3,606 MB`** (`99 MB` KV) | **`1,937 / 10,496`** | **`25–29 tok/s`** | Exact 22K SSD eviction (`33178`); `-43.8%` `<think>` chars on reasoning test |

## Launchers & Scripts

- [`launchers/Qwen4-TUI.ps1`](../launchers/Qwen4-TUI.ps1) — interactive Windows Terminal / PowerShell TUI showing live server status, `Base URL`, `API Key`, `Model Name`, clipboard copy hotkeys, 1-key mode switching (`1M+Looped T=3`, `Turbo 1M T=1`, `Looped+CD`), and `--pretty --graph`.
- [`launchers/Start-Qwen4.cmd`](../launchers/Start-Qwen4.cmd) & [`launchers/Start-Qwen4-Fast1M.cmd`](../launchers/Start-Qwen4-Fast1M.cmd).
- [`benchmarks/verify_mflashkv_1m.py`](../benchmarks/verify_mflashkv_1m.py) & [`benchmarks/verify_combined_looped.py`](../benchmarks/verify_combined_looped.py).

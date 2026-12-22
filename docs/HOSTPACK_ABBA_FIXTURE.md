# Host-pack ABBA controller: fixture, not a native benchmark

A source-independent exercise for the two nested JSON formats written by the host-pack bench draft on RustingStrata PR #1: outer producer `strata.bench.v1`, inner `strata.bench.host-pack.v1`. No changes to either engine source file are required for these tests. This is newly implemented fixture code, not recovery of a former Windows runner.

**What passed:** four fresh OS child processes, A=stock / B=packed / B=packed / A=stock. Each child reads the exact same synthetic prompt and 32-byte weight table and independently computes its 17 token IDs and staged bytes. Both branches count the path they actually take (four chunks of up to five rows). The parent verifies those outputs against its own computation and fixed golden digests. The same read-only executable, immutable child source, fixed flags, environment, options and input are enforced; only the arm value changes. The same relative output name refers to four independently created, empty directories. PID is checked against the actual process just launched and cannot repeat within a block. This is a controlled subprocess check, not an attestation against privileged interference.

**What observation accepts:** expected actual runner/schema tags, explicit CUDA request/device, model reference, effective ctx/chunk/KV/MTP/tg/reps, zero drafts, one row at the requested prompt depth, finite positive single-sample rate fields, actual row count, exclusive stock/packed chunk counts, expected arm and parent-observed PID. For the fixture, it also compares child-observed runtime/env, argv, tokens, prompt, toy weights and staged bytes. The sample and block reject replay, altered settings, ambiguous JSON and partial/missing data. The fixed sample declares `--short 1` so its 17 rows are eligible for chunked prefill rather than the typical short-prompt path.

**What did not happen:** no RustingStrata engine, Windows, model shards, GPU, SSD offload, PCIe measurements, real logits or native performance. Fixed rate fields are schema sentinels. Every raw output uses a distinct top-level **synthetic envelope**, not the native engine schema; the synthetic block summary contains no throughput claim. It cannot certify 1M context or 50 tok/s. The four PIDs are only meaningful inside the single captured PID namespace. No old baseline is included.

## Reproduce the fixture

Run under an ordinary (non-root) user whose `/usr` is mounted read-only and has the exact pinned `/usr/bin/python3.13` binary (SHA-256 `889c603f0d17cb54060951bcf4c4f9b8c9ebd9e52b392c70209bbb9755d797d9`). The controller intentionally refuses substituting another binary, writable executable, child program or arbitrary flags. It uses no shell, additional packages, driver or network access. Runtime standard-library imports are local. Only the exact interpreter, its named mount path, and the newly chosen output directory are inspected by the controller; it does not enumerate system processes, the environment, model directories or DLLs. A stale/failed output directory is not reused.

```sh
python3 -B benchmarks/hostpack_abba_fixture.py --fixture-run NEW_EMPTY_PATH
python3 -B -m unittest discover -s tests -p test_hostpack_abba_fixture.py -v
```

The first command creates NEW_EMPTY_PATH itself. Do not remove the read-only/hash gate just to obtain a pass on another machine. This artifact intentionally has **no switch to launch Windows or a native engine**.

## Before any native A/B — not implemented or approved here

1. A separate target adapter needs an explicitly approved Windows executable from the reviewed branch, the original named input model shard set and a named prompt. Verify the approved executable/build provenance, both split-shard identities and the input-token fingerprint. Use the first shard only as the engine entry point after confirming the pair; no disk scans or unapproved replacement weights.
2. Hold immutable/replacement-denied Windows handles for the executable and all selected inputs across the block; prohibit shell, reparse-point substitution and arbitrary extra arguments. If effective DLL/driver, calibration, runtime settings or complete model identity cannot be attested **within those named inputs**, leave the test blocked. Use one fresh, vetted runtime/profile snapshot and one empty output directory per process. No arbitrary machine inventory or cache purge.
3. Hashing large GGUFs touches OS cache. Classify that conditioning explicitly, do not call a subsequently loaded model “disk cold,” and do not hash the shards on every timed trial. Capture fixed process/binary and token-identity evidence, run a small A/A noise control, verify stock/packed numerical parity (prompt logits or an agreed tolerance plus deterministic continuation IDs), then counterbalance repeated ABBA blocks. Reject a pair on input mismatch, route fallback, insufficient memory, unexpected effective flags or a malformed result.
4. This selector affects host **prefill** staging. Timing it is distinct from measuring sustained **decode** on SSD-backed 1M actually-filled context. That requires the independent native collector with physical placement/occupancy and agreed decode windows. An older Windows result is historical context, not a receipt for a new build.

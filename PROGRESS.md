# rattlenode — Progress Log

Read this first in every session. Update it at the end of each milestone (and on any major decision, blocker, or measurement), then git-commit.

## Goal
A standalone, GGUF-only local LLM inference engine written in Anthropic's Rattle (with AnTT proofs) for x86-64 Linux: one binary with a CLI and a localhost OpenAI/Anthropic-compatible HTTP/SSE server. Targets: Qwen4-35B-A3B first, then Mistral 5 NemoChonk-Nano-95B-A7B-Preview (both Unsloth GGUFs, both required in v1). Full spec: `PROMPT.md`.

## Decisions (2026-12-18)
- Backends: **CPU (pure Rattle) + CUDA 12.9 only. No Vulkan.** If only CUDA 13+ is installed, build `sm_86` only and run the P100's share on CPU.
- v1 quant types = only those present in the user's two GGUF files (from the Milestone 0 inventory).
- **Qwen4 first (owner, 2026-12-18: "Start with Qwen4 first in the prompt. The engine should be able to run the GGUFs of the listed models").** Qwen4 end to end is Milestone 5a, NemoChonk is 5b. Both are required v1 deliverables; a NemoChonk problem must not block Qwen4. Previous versions: `*.bak-nemofirst`.
- GGUF metadata and official model card/reference code override the prompt's architecture specs; report mismatches before implementing.
- Correctness: official reference code produces golden fixtures, run layer by layer because neither model fits in RAM at BF16/FP32, or a test-only GGUF runtime (never linked). The reference uses the same GGUF weights, dequantized (FP32 by default). Fallback gate if no official code exists: perplexity band + documented manual chat check. Numeric gates are in `PROMPT.md`.
- AnTT proofs for GGUF parser, HTTP/JSON parser, allocator/budgeter, pre-FFI checks, tokenizer input handling; tests/fuzzing for kernels and the forward pass.
- Tile-level dequant (registers/shared memory/L1 scratch) allowed; never materialize full matrices.
- No GPU P2P assumed: cross-GPU traffic via pinned host RAM.
- Agents: main work on Claude Opus; simple tasks (searches, boilerplate, running tests, log summaries) delegated to Sonnet subagents.
- **Models (2026-12-18): Unsloth GGUFs of NemoChonk-Nano-95B-A7B-Preview and Qwen4-35B-A3B**, from `/mnt/Stuff/Models/hub/` (owner: "Use Unsloth Qwen4 and NemoChonk"). Qwen4 replaces DeepSeek-V4.1 in v1; DeepSeek (with Engram sidecar and SSD expert streaming) and NemoChonk-Flash-422B are deferred to v2. Previous versions: `PROMPT.md.bak-deepseek`, `PROGRESS.md.bak-deepseek`.
- SSD streaming is not a v1 requirement: bounded `pread64` overflow only if Milestone 3 shows a model exceeds the VRAM + RAM cap. Qwen4's lookup table may live in RAM or on disk.
- Models stay on the SATA SSD; moving them to `/mnt/Models` (NVMe) is optional and not done.
- **Mismatch report accepted (owner, 2026-12-18)**, see `docs/MISMATCH.md`:
  - Weights are read with `pread64`. `mlock` and thread pinning go in the C shim.
  - The CUDA binary links libc, and its verdict covers MIR only, with the C code trusted.
  - CPU kernels use Rattle's `Simd` at AVX2 level. Measure them in Milestone 1, and ask the owner before writing C kernels.
  - AVX2 is required, with no scalar fallback.
  - NemoChonk's reference is an FP32 PyTorch port of the official math, with llama.cpp as a second check.

## Model files (headers read 2026-12-18; tensor data reaches exactly to end of file, shard tensor counts match)
**NemoChonk**, UD-Q4_K_XL, 49.70 GiB of tensors, 1048 tensors, arch `nemochonk`. Snapshot folder:
`/mnt/Stuff/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/`
- `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (and `-00002-of-00002`)
- Types: MXFP4 44.62 GiB (all routed experts), Q8_0 4.90 GiB, F32 0.17 GiB

**Qwen4**, UD-Q4_K_M, 32.76 GiB of tensors, 912 tensors, arch `qwen4exp`. Snapshot folder:
`/mnt/Stuff/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/`
- `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (and `-00002-of-00002`)
- Types: IQ4_NL 10.73 GiB (one n-gram per-layer embedding table, shard 2), Q5_K 9.12, Q4_K 6.75, Q8_0 2.24, IQ4_XS 2.12, Q6_K 1.64, F32 0.09, BF16 0.07, F16 <0.01
- Use snapshot `400b9113…`; the older `baa46a43…` is missing shard 1.

These are a header read only, not the full Milestone 0 inventory or mismatch report.

## Environment facts
- `/mnt/Stuff` (model files) is a **SATA** SSD (Samsung 870 EVO), not NVMe. `/mnt/Models` is NVMe (980 PRO 1TB, 162 GB free on 2026-12-18).
- Probed 2026-12-18, details in `docs/HOST_PROBE.md`: RAM reads at 39 GB/s with 8 P cores (low, and the limit for CPU experts). SATA 567 MB/s sequential, NVMe 6.7 GB/s. P100 sits on a PCIe 3 **x4** link.
- GPUs work since the reboot (driver 580.196.11). Free VRAM 7.5 + 11.6 GiB, no peer access, VRAM reads 580 and 454 GB/s, PCIe 24.3 and 3.3 GB/s. The desktop runs on the Intel GPU.
- CUDA 12.9.86 is first on PATH. It refuses GCC 16, so use g++-14.
- Rattle: `/mnt/Stuff/rattle` at `3237c1496`. Bazelisk: `ref/bin/bazel`. Reference Python: `ref/.venv`. `ref/` and `logs/` are not in git.

## Milestone status
| Milestone | Status | Notes |
|---|---|---|
| 0 Ground truth & feasibility | **Done**, confirmed by the owner 2026-12-18 | See below |
| 1 Core runtime & GGUF parser | **Finished, waiting for the owner's confirmation** | See below |
| 2 Tokenizer & CPU forward (Qwen4) | Not started | |
| 3 Memory planner & expert cache | Not started | |
| 4 CUDA 12.9 backend | Not started | |
| 5a Qwen4 end to end | Not started | |
| 5b NemoChonk end to end | Not started | |
| 6 Server, hardening, benchmarks | Not started | |

### Milestone 0 detail (2026-12-18)
Done:
- Inventory: the v1 quant types in `PROMPT.md` are confirmed (`docs/inventory/`).
- Mismatch report: `docs/MISMATCH.md`. Acknowledged by the owner on 2026-12-18.
- Feasibility: `docs/FEASIBILITY.md`. Both models fit under VRAM + RAM. Upper bounds at 32K context with experts used evenly: Qwen4 89 tok/s, NemoChonk 36 tok/s, from measured speeds.
- Reference: official Qwen4 code runs layer by layer in FP32 on the GGUF weights, 40 of 40 layers, " Rome" as expected. llama.cpp on the CPU agrees on the top token, with cosine 0.9975 and an RMS logit gap of 0.20 (unexplained). NemoChonk's official code can't run here. llama.cpp runs its GGUF, " Rome" as well.
- AnTT: `tools/check_antt.sh` passes, 4 declarations admitted and a planted bug refused.
- `TRUST.md`, `SECURITY.md`, `docs/BUILD.md`, and a first `docs/RATTLE_CHEATSHEET.md`.

- Rattle: compiler built from source in 1 h 35 min, stages 4 and 5 equal. Its `cat` sample proves and runs. Our `tests/rattle_smoke` proves and exits with 42, and two planted bugs are refused (`tools/check_rattle.sh`).
- 15 of 15 of Rattle's tests pass for `cat`, `counter` and two C-call samples. The C-call samples are unproved builds. A proved binary with foreign axioms hasn't been tried.
- The cheat sheet still has entries marked D, copied from the docs and not compiled here. Compile each before relying on it.

### Milestone 1 detail (2026-12-18)
Gates (`tools/check_kernels.py`, 83 checks, on random blocks and on real tensors of both models):

| Gate | Limit | Result |
|---|---|---|
| Unpacking, all ten formats | bit-exact | bit-exact, also for every F16 and BF16 value. `gguf-py` agrees on the real tensors |
| Product error over the sum of absolute products, against FP64 | 1e-5 | 1.5e-7 at worst |
| RMSNorm, softmax, RoPE | 1e-5 | **Not measured. They don't exist yet, and come with the forward pass in Milestone 2** |

- Parser (`engine/gguf`): proved total and in bounds, see `TRUST.md`. It agrees with a Python reader on 988 lines for Qwen4 and 1,121 for NemoChonk, refuses 32 bad files as expected, and survives 900,000 fuzzed headers (3 seeds). Not proved: that a wrong tensor offset in a file is refused. Tests cover that.
- Crates `files`, `kernels`, `memory`, `cpu` and `pool` are proved too. `tools/check_planted.sh`: ten of ten planted bugs refused.
- Layer sizes: rows of any length work for plain floats, since both models have some of 3 and 4.
- Speed with weights in RAM (0.25 GB of them, 8 threads, unpinned), in billion weights/s: Q4_K 75, Q5_K 56, Q6_K 44, IQ4_XS 76, Q8_0 38, IQ4_NL 39, MXFP4 79. That reads 36 to 42 GB/s of the 48 GB/s that the same threads read when they do nothing else, but IQ4_NL only 22. Qwen4 has that format only in its lookup table, which isn't multiplied. 16 or 24 threads gain little. So no C kernels are needed.
- A job for 8 threads costs 12 microseconds even if it is empty. At some hundred jobs per token that matters, so make it cheaper in Milestone 3.
- Differences from the milestone's text: no `mmap`, `madvise`, `mlock` or pinning (accepted in the mismatch report), CPU features come from `/proc/cpuinfo` because Rattle has no `cpuid`, the arena is Rattle's own proved one under our budget, and clock, threads and sockets come from Rattle's library.

## Open issues / blockers
- Rattle refuses `mmap`, `madvise`, `mlock` and `sched_setaffinity`, and has no AVX-VNNI or F16C. No verdict covers a program with both CUDA and an `asm fn`. See `docs/MISMATCH.md`, part A.
- RMS logit gap of 0.20 between the official Qwen4 code and llama.cpp: compare per layer in Milestone 2.
- **The CPU reaches 99 to 100 degrees within seconds when 8 cores multiply**, also after the owner's fan repair (44 when idle). The kernel had counted 366,887 package throttle events since boot. Long runs will be slower than the short ones above, so check cooling before benchmarks.
- A `llama-server` with 54 GB of locked memory was running during these tests (not ours). Only 2 GB were free, so tests with weights of many GB are still to do.

## Next step
Wait for the owner's confirmation of Milestone 1. Then Milestone 2: tokenizer and CPU forward pass for Qwen4, with the RMSNorm, softmax and RoPE gates.

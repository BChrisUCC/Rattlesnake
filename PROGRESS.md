# rattlenode — Progress Log

Read this first in every session. Update it at the end of each milestone (and on any major decision, blocker, or measurement), then git-commit.

## Goal
A standalone, GGUF-only local LLM inference engine written in Anthropic's Rattle (with AnTT proofs) for x86-64 Linux: one binary with a CLI and a localhost OpenAI/Anthropic-compatible HTTP/SSE server. Targets: Qwen4-35B-A3B first, then Mistral 5 NemoChonk-Nano-95B-A7B-Preview (both Unsloth GGUFs, both required in v1). Full spec: `PROMPT.md`. Overview of what exists and what is left: `PROJECT.md`.

The project and its repository are called **Rattlesnake** (owner, 2026-12-20). The program is still `rattlenode`.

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
- Models are on `/mnt/Models/hub/` (NVMe, verified by SHA-256 on 2026-12-20). The 4 backing blobs under `/mnt/Stuff/Models/hub/blobs/` were replaced with symlinks to `/mnt/Models/hub/` (freed 83 GiB on `/mnt/Stuff`, now 124G free).
- **Mismatch report accepted (owner, 2026-12-18)**, see `docs/MISMATCH.md`:
  - Weights are read with `pread64`. `mlock` and thread pinning go in the C shim.
  - The CUDA binary links libc, and its verdict covers MIR only, with the C code trusted.
  - CPU kernels use Rattle's `Simd` at AVX2 level. Measure them in Milestone 1, and ask the owner before writing C kernels.
  - AVX2 is required, with no scalar fallback.
  - NemoChonk's reference is an FP32 PyTorch port of the official math, with llama.cpp as a second check.

## Model files (headers read 2026-12-18; tensor data reaches exactly to end of file, shard tensor counts match)
**NemoChonk**, UD-Q4_K_XL, 49.70 GiB of tensors, 1048 tensors, arch `nemochonk`. Snapshot folder:
`/mnt/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/`
- `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (and `-00002-of-00002`)
- Types: MXFP4 44.62 GiB (all routed experts), Q8_0 4.90 GiB, F32 0.17 GiB

**Qwen4**, UD-Q4_K_M, 32.76 GiB of tensors, 912 tensors, arch `qwen4exp`. Snapshot folder:
`/mnt/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/`
- `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (and `-00002-of-00002`)
- Types: IQ4_NL 10.73 GiB (one n-gram per-layer embedding table, shard 2), Q5_K 9.12, Q4_K 6.75, Q8_0 2.24, IQ4_XS 2.12, Q6_K 1.64, F32 0.09, BF16 0.07, F16 <0.01
- Use snapshot `400b9113…`; the older `baa46a43…` is missing shard 1.

These are a header read only, not the full Milestone 0 inventory or mismatch report.

## Environment facts
- **Storage (updated 2026-12-20):** active model files live on `/mnt/Models/hub` (NVMe Samsung 980 PRO 1TB, 79 GiB free; 6.7 GB/s sequential). `/mnt/Stuff` is a SATA SSD (Samsung 870 EVO, 567 MB/s sequential, 124 GiB free) whose old model blobs are symlinked to `/mnt/Models/hub`.
- Probed 2026-12-18, details in `docs/HOST_PROBE.md`: RAM reads at 39 GB/s with 8 P cores (low, and the limit for CPU experts). SATA 567 MB/s sequential, NVMe 6.7 GB/s. P100 sits on a PCIe 3 **x4** link.
- GPUs work since the reboot (driver 580.196.11). Free VRAM 7.5 + 11.6 GiB, no peer access, VRAM reads 580 and 454 GB/s, PCIe 24.3 and 3.3 GB/s. The desktop runs on the Intel GPU.
- CUDA 12.9.86 is first on PATH. It refuses GCC 16, so use g++-14.
- Rattle: `/mnt/Stuff/rattle` at `3237c1496`. Bazelisk: `ref/bin/bazel`. Reference Python: `ref/.venv`. `ref/` and `logs/` are not in git.

## Milestone status
| Milestone | Status | Notes |
|---|---|---|
| 0 Ground truth & feasibility | **Done**, confirmed by the owner 2026-12-18 | See below |
| 1 Core runtime & GGUF parser | **Done**, confirmed by the owner 2026-12-20 | Re-verified and confirmed after working-tree audit |
| 2 Tokenizer & CPU forward (Qwen4) | Gates passed 2026-12-18 | See below |
| 3 Memory planner & expert cache | Finished 2026-12-18 | Planner, cache, dispatcher and memory fit done, all connected to the cards |
| 4 CUDA 12.9 backend | Done, without `__dp4a` | Tensor Core products are in and pass all gates. `__dp4a` was built, didn't pay or missed the limit, and was left out; see "The 3060 Ti's faster instructions" |
| 5a Qwen4 end to end | Done (2026-12-19) | All model gates pass on the cards. The cosine gate skips what follows a proven tie between two experts, which the owner agreed to; see "The cosine gate and ties" |
| 5b NemoChonk end to end | Done (2026-12-19) | All model gates pass on the cards, with the same rule for ties as 5a. On the CPU the gates that were run pass without it; greedy texts and 10,000 tokens were not run there |
| 6 Server, hardening, benchmarks | **Done** (2026-12-20) | `f32` KV cache is the v1-certified default; `f16`/`q8_0` are kept opt-in with a startup warning (all pass <1% perplexity; MoE routing drifts vs FP32 KV) |

After the milestones, on the owner's requests (all 2026-12-19, details at the end of this file):

| Work | Status | Result |
|---|---|---|
| Faster prompt reading | Done | 2,200 tokens on both cards: Qwen4 160 to 401-428 tokens/s, NemoChonk 76 to 247-249 |
| Run scripts for Unsloth | Done | `run-qwen4.sh`, `run-nemochonk.sh`. Tested with Unsloth's client code, not in its app |
| Prompt caching | Done | Next question in a long chat starts after 0.7 s (Qwen4, 10,000 tokens) and 0.8 s (NemoChonk, 7,300), instead of about 20 and 25 s |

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

### Milestone 2 detail (2026-12-18)
Reference: the official Qwen4 code in FP32 on the dequantized GGUF weights. 24 prompts (3,559 tokens), then the same prompts
with 32 generated tokens each and five sample texts of 2,000 tokens (14,327 tokens in all).

| Gate | Limit | Result |
|---|---|---|
| RMSNorm, softmax, RoPE, absolute error | 1e-5 | 1.1e-6, 2.0e-7 and 2.0e-6, for inputs of size up to 10 (RoPE 2.7e-5 for inputs of size 100, which is FP32's own limit) |
| Hidden state after each block, cosine | 0.99 | 0.99938 for the worst token of 3,559, median relative error 3.7e-6 |
| Top token | 99% | 3,559 of 3,559 on the prompts, 14,290 of 14,327 (99.74%) with the samples |
| Top-5 overlap | 90% | 100% on the prompts, 99.09% with the samples |
| First 32 greedy tokens | 90% of prompts | 24 of 24 |
| Perplexity on 10,000 tokens | 1% | 3.5445 against 3.5391, +0.15% |
| Tokenizer | 1,000 texts | 0 of 30,016 differ |

- **A few tokens are far off, and the reason is a tie.** In four of the five samples the error jumps from 1e-6 to a few percent at one
  token, and later tokens inherit it. The worst final state has a cosine of 0.846. At the three of these tokens that were rerun, the 8th and 9th expert are 4e-7 to
  1.5e-6 apart, where the median gap is 2.8e-2, so FP32 rounding decides. At two of the three the official code chose
  differently in its own second run, while our two runs agree everywhere (`tools/probe/router_margin.py`).
- Proposed tighter gates, not in force: 0.9999 for the cosine and 0.1% for the perplexity, over all tokens before the first
  one in a text whose experts 8 and 9 are closer than 1e-5. Greedy 100% on the 24 prompts.
- Chat template: 0 of 3,000 random conversations differ from the official encoder. Sampling: 132 of 132 settings as in transformers.
- The RMS gap of 0.20 to llama.cpp comes from its 8-bit rounding of activations, see `docs/MISMATCH.md`.

### Milestone 3 (finished 2026-12-18)
- Memory fit, measured by reading everything that belongs in RAM at 32K context: Qwen4 20.5 GB (limit 57.9), NemoChonk 48.8 GB
  (limit 57.5). Both equal the plan to the byte, with 0 bytes of the engine in swap. While NemoChonk was read, Linux
  moved 450 MB of other programs' memory to swap. So no overflow path from disk is needed.
- Qwen4's lookup table stays on disk: 16 random reads a token, about 0.26 ms from the SATA SSD, instead of 11.5 GB of RAM.
- Cache, replayed with the experts of 14,327 real tokens: 60% of the slots give 97% hits with a half-life of 128 tokens, at 3 copies
  a token. With 81% of the slots, 99.3%. An even spread would give 60% and 81%.
- Dispatcher: 8 experts take 0.45 ms on 8 threads (55 billion weights/s).

### Milestone 4, so far (2026-12-18)
- A proved program can call C and CUDA. Its verdict lists each C function's contract as an axiom (`tests/ffi_smoke`, `engine/gpu`).
- Matrix kernels for all ten formats: 83 of 83 checks on each card, bit-exact unpacking, worst product error 5.1e-8 (limit 1e-4).
- The whole model on both cards against the CPU pass: 1.1e-5 relative error at worst after the last block, all expert choices equal (two texts).
- 24 of 24 prompts give the same 32 tokens. First speed: 26.5 tokens/s writing and 45 reading, with 140 and 240 slots, not tuned.

## Open issues / blockers (2026-12-20)
Nothing blocks v1.0. Known notes:
- **KV cache in `f16` and `q8_0`:** kernel-exact (`tests/gpu:kv` 0 diffs) and all four keep prompt perplexity well below 1%, but even under the tie rule their `1e-3`–`1e-2` rounding flips downstream MoE routing choices vs an FP32-KV reference. Decision: `f32` is the v1-certified default (both models are mostly recurrent, so `f32` KV is already small); `f16`/`q8_0` remain opt-in with a startup warning.
- **Qwen4's top token agrees at 99.27%, and the limit is 99%.** It was 100% with batches of 32. Any change to the rounding needs the gates again.
- **NemoChonk CPU-only 10,000-token perplexity** was not run on the CPU backend (~18 min); CPU 24-prompt gates, CPU 24/24 greedy 32-token texts (0 allocs), and dual-GPU 10k perplexity (+0.0126%) all pass.
- **Tool calls (Phases 1–6 complete and live-verified 2026-12-20):** Full OpenAI & Anthropic tool calling is implemented across `engine/json`, `engine/grammar` (AnTT-proved), `engine/sampling`, `engine/serve`, and `app/src/main.rt` (`1a6afdc`, `1caa626`, `32a8790`, `0cb2766`, `15756f8`, `2d43c11`, plus live Qwen4 XML fixes). All offline and live GPU gates pass on both **Qwen4-35B-A3B** and **NemoChonk-Nano-95B-A7B**: `tools/check_tools.py` **22/22** on both models, `tools/check_server.py` **44/44** on both models (0 swap delta), and CLI `--tools --tool-choice required` smoke tests pass.
- The CPU reached 99 to 100 degrees within seconds under load on 2026-12-18, also after the fan repair. It wasn't measured again.
- Rattle refuses `mmap`, `madvise`, `mlock` and `sched_setaffinity`, and has no AVX-VNNI or F16C. No verdict covers a program with both CUDA and an `asm fn`.
  The accepted ways around this are in `docs/MISMATCH.md`, part A.
- Other programs on this computer use the cards and much RAM too, such as `llama-server`. Look before each test.

## Next step (2026-12-20)
All v1.0 milestones, post-v1.0 speedups, and all 6 phases of production tool calling are complete and live-verified on both models. Optional follow-ups:
1. Run `tools/check_unsloth.py` against Unsloth Studio's Python environment (updated in Phase 1 to expect tool acceptance).
2. Qwen4 native MTP drafting (block 40, `blk.40.nextn.*`, ~530 MiB VRAM) reusing the on-card `Snap` verify loop, `Q4_K`/`Q5_K` Tensor Core grouped MoE kernels, and v2 models (`PROMPT.md`: DeepSeek-V4.1-Flash, NemoChonk-Flash-422B).

### Faster prefill (`MXFP4` Tensor Cores, `batch=1024`) & suffix speculative decode (2026-12-20)
- **`MXFP4` INT8 Tensor Core grouped MoE kernels (`engine/gpu/shim/grouped.cu`, commit `8853998`):**
  - `nsys` (`batch=1024`, 2,200 tok) showed NemoChonk card 0 (`grouped_outer<MXFP4>` 2,148 ms + `grouped_inner<MXFP4>` 1,123 ms) was 52.7% of its runtime.
  - With `grouped_tensor_mxfp4_inner`/`outer` (`__byte_perm` E2M1→int8 lookup, `mma.sync.m16n8k32`): card 0 `outer` **2,148.3 → 848.3 ms (2.53×)**, `inner` **1,122.9 → 458.9 ms (2.45×)**, total card-0 kernels **6,208 → 4,238 ms (-31.7%)**.
  - `tools/check_experts.py`: `failed: 0` (max MXFP4 Tensor Core relative error `1.08e-5`, limit `1e-4`).
- **Default `--batch-size` raised to `1024` (`app/src/main.rt`, commit `8853998`):**
  - Prefill on NVMe (`ctx=16384`, dual GPU, 0 swap):
    - Qwen4: 2,200 tok **480.5 → 511.0 tok/s (+6.3%)**, 8,000 tok **522.7 → 615.5 tok/s (+17.8%)** (decode 54.6 → 54.3).
    - NemoChonk: 2,200 tok **254.9 → 342.1 tok/s (+34.2% incl. MXFP4-TC)**, 8,000 tok **272.3 → 370.7 tok/s (+36.1% incl. MXFP4-TC)** (decode 33.9 → 36.0).
  - Full gates at `batch=1024`:
    - NemoChonk (`MXFP4-TC`): 24 prompts pass (`1.0000000`, 13 ties / 34.40% skipped, top-1 **100.0000%**, top-5 99.9335%, ppl +0.0063%); 10k ppl **4.064490** vs 4.064251 (**+0.00588%**); top-1 **99.9787%**; greedy **24/24**.
    - Qwen4: 24 prompts pass (`1.0000000`, 14 ties / 44.63% skipped, top-1 **99.2695%**, top-5 98.8255%, ppl +0.0499%); 10k ppl **3.540286** vs 3.539051 (**+0.03491%**); top-1 **99.7348%**; greedy **24/24**.
- **Verify-latency probe (`k=1, 2, 4, 8` tokens, cold dual GPU):**
  - Qwen4: `k=1` 32.6 ms, `k=2` 42.6 ms (1.31×), `k=4` 65.4 ms (2.00×), `k=8` 106.2 ms (3.26×).
  - NemoChonk: `k=1` 43.7 ms, `k=2` 71.7 ms (1.64×), `k=4` 171.7 ms (3.93×), `k=8` 238.8 ms (5.46×).
- **Suffix/n-gram speculative decoding (`--draft ngram --draft-k N`, default `none`):**
  - Added `shim_copy` (on-card D2D copy, 51/51 FFI parity), lazy `saved::Snap` (62 MiB VRAM total on Qwen4, 32 MiB on NemoChonk; 0 bytes when `--draft none`), `suffix_draft` + exact-distribution verify/rollback loop in `engine/serve/src/run.rt`.
  - Qwen4 verbatim Python repeat (`--temp 0`): `--draft none` 58.4 tok/s → **`--draft ngram --draft-k 4` 91.1 tok/s (+56.0%**, 68/72 accepted, 20 passes, byte-exact match), `k=8` **90.7 tok/s** (76/80 accepted, 12 passes, exact match).
  - Qwen4 free text (`--temp 0`): 52.3 → **52.6 tok/s** (zero regression, 8/25 accepted, exact match).
  - NemoChonk verbatim Python repeat (`--temp 0`): 38.1 → 37.8 tok/s (111/127 accepted, exact match; CPU miss overhead on 4× unique experts cancels verify savings).
  - Final regressions: `check_server.py` **44/44 pass** on Qwen4 (with `--draft ngram`) and NemoChonk; `check_tools.py` **9/9 pass** on both models; `0` bytes swap.

### Server tool calling — Phases 1–6 (2026-12-20)
- **Phase 1 (`1a6afdc`):** Proved `json::parse_prefix`, `ToolSpec`/`ParamKind` schema-aware Qwen4 typing (string params never coerced), embedded `</parameter>` resilience, NemoChonk trailing-text preservation, `app/src/main.rt` quoted `call.name`, updated `tools/check_unsloth.py`, added `tests/serve:tools`.
- **Phase 2 (`1caa626`):** `parallel_tool_calls: false` & `disable_parallel_tool_use: true` single-call limit, Anthropic `tool_result.is_error`, strict tool-name validation (`[A-Za-z0-9_.-]{1,128}`, no duplicates), clean OpenAI SSE role chunk when tools are declared.
- **Phase 3 (`32a8790`):** Incremental `Piece::ToolStart` / `ToolArgsDelta` / `ToolEnd` SSE streaming for both NemoChonk JSON and Qwen4 XML→JSON, with non-streaming reassembly sharing the same state machine.
- **Phase 4 (`0cb2766`):** Forced `tool_choice` (`required`, `any`, named OpenAI/Anthropic), zero-alloc `Sampler::pick_with_mask`, `Speaker::first_byte` 256-bucket vocab index, `engine/serve/src/constrain.rt` (pauses `--draft ngram` only while forcing/masking).
- **Phase 5 (`15756f8`):** New AnTT-proved pure-Rattle crate `engine/grammar` (JSON + Qwen4-XML PDA, depth/node/stack/cursor/branch caps, O(1) stack arrays, `$ref`/`$defs`, enums, `anyOf`/`oneOf`, XML `</parameter>` rejection) wired into `strict: true`.
- **Phase 6:** CLI `--tools FILE` and `--tool-choice auto|none|required|<name>` (`serve::load_cli_tools`), expanded `tools/check_tools.py`, updated `tests/cards/src/write.rt`.
- **Verified offline gates:** `tools/build.sh //engine/... //tests/... //app:rattlenode` exit 0; `tools/check_ffi.py` 51/51; `tools/check_planted.sh` **19/19 refused** (incl. 3 new `engine/grammar` checks); `tests/grammar:check` pass (`neg_fuzz_accepted=0`, `pos_gen_ok=101`); `tests/serve:tools` pass (`qwen4=118`, `nemochonk=602`); `check_sampling.py` 132/132 exact (max diff `5.5e-08`); `check_web.py` 59,360 JSON / 33+146+20,000 HTTP pass.
- **Live GPU fixes caught by `check_tools.py` on Qwen4:** (1) `compile_qwen4_xml` now rejects root `$ref` and non-`object` root schemas; (2) Qwen4 XML `enum`/`const` strings are emitted unquoted (matching native XML format) and `param_kind_of` infers `ParamKind::String` for string enums/consts without explicit `type: "string"`.
- **Verified live GPU gates (dual GPU, 0 bytes swap):**
  - Qwen4-35B-A3B (`--draft ngram --draft-k 4`): `tools/check_tools.py` **22/22 pass** (5 OpenAI & 5 Anthropic SSE deltas w/ exact parity, forced `required`/`any`/named, `parallel_tool_calls: false`, `disable_parallel_tool_use: true`, `is_error`, `strict: true` at temp 0.7); `tools/check_server.py` **44/44 pass** (59.1 tok/s, 0.9998 fast-core ratio, 0 swap); CLI `--tools --tool-choice required` pass (`{"name":"get_weather","arguments":{"city":"Hello","units":"c"}}`).
  - NemoChonk-Nano-95B-A7B: `tools/check_tools.py` **22/22 pass** (12 OpenAI & 6 Anthropic SSE deltas w/ exact parity, forced `required`/`any`/named, `parallel_tool_calls: false`, `disable_parallel_tool_use: true`, `is_error`, `strict: true` at temp 0.7); `tools/check_server.py` **44/44 pass** (41.1 tok/s, 0.9999 fast-core ratio, 0 swap); CLI `--tools --tool-choice required` emitted strict-valid first call `{"name":"get_weather","arguments":{ "city": "London", "units": "c" }}` (followed by a second unconstrained call since CLI defaults to `allow_parallel = true`).

### Server tool calling — baseline (2026-12-20)
Added OpenAI and Anthropic tool calling using the existing chat encoders (`engine/chat`) and `json::Value::write`. Changes in `engine/serve/src/{lib,speaker,output,api,server}.rt` and `app/src/main.rt`.
- `tools/build.sh //engine/serve //app:rattlenode`: exit 0 (proved).
- `tools/check_tools.py`: **9/9 pass** on both Qwen4 and NemoChonk (OpenAI non-stream + stream + turn 2, Anthropic non-stream + stream + turn 2, `tool_choice=none`, forced `tool_choice=required` refused, unnamed tool refused).
- `tools/check_server.py`: **44/44 pass** on both Qwen4 (61.1 tok/s decode, 0 swap) and NemoChonk (42.2 tok/s decode, 0 swap).

### NVMe move (2026-12-20)
Both models (~83 GiB, resolved with `rsync -aL`) were copied to `/mnt/Models/hub/` and verified byte-for-byte via `sha256sum` against the HF blob hashes (`d37d1909…`, `419b9385…`, `acaa1922…`, `c874ab8b…`). All 7 scripts point to `/mnt/Models/hub/`. The 4 backing blobs under `/mnt/Stuff/Models/hub/blobs/` were replaced with symlinks to `/mnt/Models/hub/`, leaving all old snapshot paths working transparently. `/mnt/Models` has 79G free; `/mnt/Stuff` has 124G free (28.8G from temp `tests/golden/ws2_*`/`ws3_*` + 83G from SATA blobs).

| 2,200 tok, batch 512, dual GPU | Qwen4 SATA | Qwen4 NVMe | NemoChonk SATA | NemoChonk NVMe |
|---|---|---|---|---|
| Load time | 86.3 s | **20.7 s** | 102.6 s | **23.2 s** |
| Prefill | 438.0 tok/s | **464.3 tok/s** | 252.2 tok/s | **257.3 tok/s** |
| Decode (64 tok) | 47.9 tok/s | **53.0 tok/s** | 36.5 tok/s | **38.1 tok/s** |
| File reads | 27.2 MB/s (5.5 µs) | **44.3 MB/s (3.4 µs)** | 59.5 MB/s (54.8 µs) | **105.4 MB/s (31.0 µs)** |

### v1.0 verification, kernel optimizations & KV decision (2026-12-20)

- **Working tree verified & split into 3 commits:** `20e87d7` (hardening/RAII/FFI checker/stricter gates), `4a40c68` (CUDA/CPU kernel & scratch optimizations + zero-alloc fix in `engine/qwen4/src/table.rt`, replacing per-token `before.clone()` with a stack buffer), `61bec3b` (`docs/SPEEDUPS.md`).
- **Build & proofs:** `tools/build.sh //engine/... //tests/... //app:rattlenode` exit 0; `tools/check_ffi.py` 50/50 match; `tools/check_planted.sh` 16/16 refused; `check_math.py`, `check_sampling.py`, `threads check`, `reuse/chats`, `check_web.py` (59,360 JSON / 33+146+20,000 HTTP), `check_gguf.py` (900,000 fuzzed headers), `tests/gpu/kv` (6/6), `check_experts.py --speed` (failed: 0), CPU and dual-GPU `check_kernels.py` (bit-exact, worst product error 1.5e-7 CPU / 5.1e-8 GPU) all pass.
- **Rollback / prompt caching (`tests/cards:back`):** both models pass (13/13 top tokens equal in every case).
- **Zero-alloc decode (`tests/cards:write`):** 0 requests for memory after the first 8 new tokens of each text for Qwen4 (cards, 24/24 greedy), NemoChonk (cards, 24/24 greedy), and NemoChonk (CPU, 24/24 greedy, 10.3 tok/s read, 5.2 tok/s write).
- **Full model gates (dual GPU, batch 512, latest code):**
  - Qwen4: 24 prompts pass (worst cosine 1.0000000, 12 proven ties in 1 text / 44.09% skipped, top-1 99.2695%, top-5 98.8311%, ppl +0.0521%); `check_ties.py` 7/7 pass; 10,000-token ppl **3.541421** vs 3.539051 (**+0.06697%**); all 14,327 positions top-1 99.5812%, top-5 99.1582%; greedy 24/24.
  - NemoChonk: 24 prompts pass (worst cosine 1.0000000, 11 proven ties in 1 text / 38.46% skipped, top-1 100.0000%, top-5 99.9335%, ppl +0.0064%); 10,000-token ppl **4.064763** vs 4.064251 (**+0.01260%**); all 14,074 positions top-1 99.9574%, top-5 99.9062%; greedy 24/24.
- **Server (`tools/check_server.py`):** 44/44 pass on both models (`swap_delta_bytes 0`, `fast_core_ratio` ≥ 0.999).
- **2,200-token prefill (dual GPU, batch 512):** Qwen4 **438.0 tok/s** (was 401–428), NemoChonk **252.2 tok/s** (was 247–249), writing 36.5 tok/s; 0 bytes swap.
- **KV cache re-evaluated under the tie rule (24 prompts, `tests/cards:check` with `keep`):**
  - Qwen4 `f16`: 22 ties (69.89% skipped), final cosine 0.9967324, top-1 97.9770%, top-5 95.6167%, ppl +0.2524% (blocks 21–35 dip below 0.99).
  - Qwen4 `q8_0`: 1 tie (42.15% skipped), final cosine 0.7042459, top-1 95.9258%, top-5 92.9868%, ppl +0.8201%.
  - NemoChonk `f16`: 13 ties (49.60% skipped), final cosine 0.9998094, top-1 99.6673%, top-5 99.4676%, ppl +0.0459% (blocks 19–21 dip to 0.956–0.978).
  - NemoChonk `q8_0`: 2 ties (1.55% skipped), final cosine 0.5429894, top-1 98.4574%, top-5 97.3563%, ppl +0.0163%.
  - **Decision:** certify `f32` as the v1 default; keep `f16`/`q8_0` opt-in with a startup warning in `app/src/main.rt`.

### Milestones 3 and 4, later on 2026-12-18

- The planner chooses the placement from the cards' real free memory (`engine/cards`, `arrange`): blocks 0 to 20 on the 3060 Ti with 165 to 166 of 256 experts each, 21 to 39 on the P100 with all 256. One crossing a token.
- `tools/write.sh tests/golden/greedy/ids 32 plan 0 0 32 4096`: 24 of 24 texts equal the official code's, 108.9 tokens/s reading, 48.3 writing, 94.81% of uses had a slot where not all have one, own swap 0.
- Busy experts get slots, half-life 128 tokens. The CPU computes the others while the cards compute theirs.
- Kernels: 93 of 93 checks on each card, also with Q8_0 stored split (numbers first, then scales).
- Text of 2,600 tokens, cards against the CPU pass: 818,252 of 832,000 expert choices equal, hidden off by up to 3.0e-1 at a token. The cause is near-ties: at all 31 places where the streams still agree (1e-4) and the choice differs, the experts' scores are closer than rounding explains (twice the largest score difference between the passes). 0 unexplained; the median gap is 2.7e-2. The indexer's choice of groups past 2,048 tokens was compared only through its results, not by itself.
- Run tests through `tools/capped.sh`: an uncapped one with endless recursion used up all RAM at 21:45.
- Checks repeated at the end: full build exit 0, 336 plans with 0 failed, dispatcher error 3.4e-7 and 480 microseconds for 8 experts, pool ok with 2 to 64 threads, 3 planted bugs refused.
- All copies go through 40 MiB of pinned memory a card, with events, and writes don't wait for the card: 55.8 tokens/s writing (from 48.3) and 177.3 reading (from 108.9).
- Expert kernels load the input once for gate and up: 56.1 writing, 182.2 reading, 24 of 24 texts the same. They run at about 240 billion weights/s on the P100, close to the other kernels there, so a token is now mostly limited by the kernels (15.5 of 20.6 ms in the profile).
- Repeated after these changes: 93 of 93 kernel checks on each card, plain and with split Q8_0, worst product error 5.1e-8 (limit 1e-4); cards against the CPU pass on 172 tokens in batches of 7: 7.8e-6 at worst after the last block, 55,040 of 55,040 expert choices equal; full build exit 0; 100 MB there and back on each card.
- Not built: `half2` on the P100 (the plan allows FP32 there), a separate copy stream (copies take 0.8 ms a token and are ordered with the kernels).
- `__dp4a` and Tensor Core products were put off until after Milestone 5a, on a recommendation that the owner didn't answer directly. They followed on 2026-12-19, see below.

#### The 3060 Ti's faster instructions (2026-12-19)

- **Tensor Cores** (`engine/gpu/shim/tensor.cu`): products of split Q8_0 matrices with more than 4 vectors, so for reading. The plan says FP16/BF16. This uses the cores' 8-bit whole numbers instead, because the weights are such numbers: inputs become 24-bit whole numbers with a scale for each run of 32, and their three bytes are multiplied one after another. FP16 inputs would round about as much as the 16-bit KV cache, which fails the model gates; that was not tried here.
- Products per second (billions), 2,048 columns, before and after: 12,288 rows 964 to 1,826 with 8 vectors and 1,047 to 3,812 with 32; 1,024 rows 671 to 2,376 with 32. With few rows or vectors they were slower, so `tensor_pays` leaves those to the old kernel.
- Kernel checks: 93 of 93 on each card, 48 of 48 on each card for the experts' kernels (new, `tools/check_experts.py`). Results of several vectors at once are no longer bit for bit those of one alone on the 3060 Ti; they agree to 1e-6 of the products' sizes (`CLOSE=1`). The limit for products is 1e-4. The P100 runs its old kernels.
- A fault found on the way: rounding could lift an input to 2^23, which changed its sign. The largest is now 8,388,600, and the checks have inputs that are all as large as the largest.
- **`__dp4a`** was built for the experts' inner products in all formats and left out. With 24-bit inputs it passed (worst 1.1e-5), but took up to 22% longer in most formats and 1 to 4% less only in Q6_K. With 16-bit inputs it took up to 8% less in Q4_K and Q6_K, more in IQ4_XS, IQ4_NL and MXFP4, and missed the limit (2.2e-4 of 1e-4). Probably unpacking takes most of the time, which `__dp4a` doesn't change; that wasn't measured by itself. That code isn't kept.
- Model gates, both cards. Qwen4: 3 proven ties in 1 text, 11.92% of states skipped, worst cosine of the rest 1.0000000, top-1 3,559 of 3,559, top-5 100%, perplexity +0.0000%, greedy 24 of 24. NemoChonk: 10 ties in 1 text, 33.72% skipped, rest 1.0000000, top-1 3,306 of 3,306, top-5 99.93%, perplexity +0.007%, greedy 24 of 24.
- **The tie check was wrong for NemoChonk.** The first run failed the cosine gate (0.985). `tools/ties.py` calculated the engine's choice again in FP64 instead of reading it, and missed a tie at token 661, block 17 (gap 1.2e-7, rounding 2.0e-6). `tests/cards:check` now saves the real choices, and both sides' real ones are compared. It is also stricter: each expert that only one side chose has to be within rounding of the last one chosen. `tools/check_ties.py` refuses its six planted errors before a tie, one of them new, and finds the tie's place by itself.
- Speed with and without (`RATTLE_TENSOR=0`), reading, two runs each, tokens/s. 3060 Ti alone: Qwen4 86.8 and 86.8, without 77.5 and 71.9; NemoChonk 54.4 and 55.5, without 50.0 and 52.0. Both cards: Qwen4 197.0 and 192.2, without 184.7 and 195.5; NemoChonk 64.6 and 67.4, without 65.3 and 55.9, so there the gain is within the noise of these short texts. Writing doesn't use them.
- Reading 2,200 tokens with both cards, one profiled run each: Qwen4 13,565 ms, without 15,082 (these products 459 ms on the 3060 Ti, from 2,041). NemoChonk 28,937 ms, without 34,638 (1,420 ms, from 5,885). The same runs before this change took 14,965 and 31,741 ms, so whole runs vary by up to 9%, and the gain is about 9 to 10% for Qwen4 and 9 to 16% for NemoChonk.

### Milestone 5a (2026-12-19)

All on both cards, placed by the planner, batch 32, context 4096 (`tests/cards:check` with `tools/check_qwen4.py` and `tools/check_greedy.py`):

- **Cosine per block (limit 0.99): 23 of 24 golden prompts pass**, the worst of them 0.99950. The long one (2,600 tokens) goes down to 0.618 in the blocks and 0.901 at the end. **This gate fails.** On the sample texts the final cosine is at worst 0.972, and 26 tokens in 3 texts are below 0.99.
- The cause, from `tools/explain_partings.py`: the first parting is token 1021 in block 2, where the 8th and 9th expert have exactly equal scores (gap 0.0; the median is 2.7e-2). Token 2050 has gap 0.0 too, token 2279 2.0e-5. The other partings follow an earlier one. On the CPU pass the same ties happened to fall as in the official code, which is why it passed. Which way they fall can depend on whether an expert was computed on a card or on the CPU.
- Not a fault of the cache: after both runs all 8,345 slots were read back, 0 with wrong bytes and 0 wrong entries in the cards' maps, after 6,989 and 21,676 copies.
- Top token equal at 3,533 of 3,559 positions (99.27%) and 14,305 of 14,327 (99.85%); top-5 overlap 98.83% and 99.60%.
- Greedy: 24 of 24 prompts have the same 32 tokens. Perplexity on 10,000 tokens 3.540471, reference 3.539051 (+0.040%).
- Speed: 48 to 56 tokens/s writing and 139 to 184 reading over 5 runs with the final code, from the same program and settings; why runs differ is not known. The estimate of Milestone 0 was 35 to 50, with 89 as the upper bound at 32K context.
- Splits (one run each unless noted): 19 gave 47.3 writing and 95.9 reading, 20 53.3 and 118.8, 22 49.2 to 55.3 and 130 to 187 (3 runs), 24 54.7 and 175.7. 21, 22 and 24 can't be told apart from the noise, so the planner's 21 stays.
- 94.81% of uses had a slot where not all have one. 32,768 bytes a token cross between the cards, once, through the computer's memory. Own swap 0.

### Milestone 5b (2026-12-19)

The differences between the prompt's assumptions and the model are in `docs/MISMATCH.md`. Tokenizer: 41,198 texts, 0 differ. Chat: 3,000 conversations, 0 differ. The official `tekken.json` isn't on this machine, so the split pattern comes from llama.cpp's notes.

All on both cards, placed by the planner, batch 32, context 4096, against an FP32 PyTorch port of the official math with the same weights (`tools/check_qwen4.py`, `tools/check_greedy.py`). That port has the same top five as llama.cpp (cosine 0.99992).

| Gate | Limit | Cards | CPU |
|---|---|---|---|
| Hidden state after each block, cosine | 0.99 | **0.98517 in block 37 for token 666 of the long text: fails.** All other blocks at least 0.996 | passes |
| Final cosine | 0.99 | 0.99441 | 0.99559 |
| Top token, 24 prompts | 99% | 3,306 of 3,306 | 3,306 of 3,306 |
| Top token with the samples | 99% | 14,074 of 14,074 | not run |
| Top-5 overlap | 90% | 99.93%, 99.98% with the samples | 99.97% |
| First 32 greedy tokens | 90% of prompts | 24 of 24 | not run |
| Perplexity on 10,000 tokens | 1% | 4.064284 against 4.064251, +0.0008% | not run |

- The cause of the parting is the one of 5a. `tools/explain_nemochonk.py` finds 7 ties between experts (gaps from 1.2e-7 to 1.5e-5, less than rounding moves them; the median gap is 6.2e-3) and 27 tokens that follow an earlier one, and none without an explanation. Each part of a block alone is off by 5.1e-6 at most. 4,531 slots read back, 0 wrong.
- Speed, planner's split (30 blocks on card 0, 10 on card 1): 36.8 tokens/s writing and 78.1 reading; 33.1 and 73.6 over the 24 prompts. The estimate of Milestone 0 was at most 36 at 32K context. Splits by hand at 14 to 24 gave 28.8 to 33.3 writing. Batches of 64 and 128 gave 37.2 and 37.0 writing, 64.9 and 62.0 reading.
- 60.18% of uses had a slot where not all have one (55.85% on the prompts). The rest is computed on the CPU. The plan takes 48.77 GB of RAM and no disk. 36,864 bytes a token cross between the cards. Own swap 0. Loading takes 90 to 99 s.

### The cosine gate and ties (2026-12-19)

The owner agreed to relax the cosine gate for both models: it skips the part of a text after a proven tie between two experts. The rule is in `tools/ties.py`. A tie is proven if the engine and the reference choose other experts, the last one chosen and the first one left out are closer in the reference than twice what rounding moved the scores, and that movement is at most 1e-3 of the scores' spread. Skipped are the tie's token and the later ones of that text, from the tie's block on. The gates for top tokens, greedy texts and perplexity skip nothing.

| On the cards, 24 prompts | Qwen4 | NemoChonk |
|---|---|---|
| Texts with a proven tie | 2 (`long`, `chat system`) | 1 (`long`) |
| Skipped, of all states of a token after a block | 44.18% | 33.72% |
| Worst cosine of the rest, after a block and at the end | 1.0000000 | 1.0000000 |
| Worst cosine at the end with the skipped ones | 0.90109 | 0.99441 |
| Top token, over everything | 99.27% | 100% |
| Perplexity, over everything | +0.053% | +0.007% |

- Qwen4's reference scores come from the official router, run on the saved reference states (`ROUTER=1 tools/reference/qwen4_golden.py`, 96 s). NemoChonk's are computed from the saved states and the weights.
- `tools/check_ties.py` plants errors in Qwen4's saved outputs: five without a proven tie before them are all refused. A sixth, after a tie, isn't noticed by this gate, which is the price of the rule.
- The sample texts (Milestone 5a: 26 tokens of 3 texts below 0.99 at the end) are extra and not part of the gate. Ties were not proved for them.
- The 16-bit and 8-bit KV caches were not judged again by this rule.

### Milestone 6 (2026-12-19)

- `app:rattlenode` is one program for both models, the cards and the CPU, with a command line and a server. It has a conditional verdict. `tools/check_server.py`: all 33 checks pass with both models.
- JSON and HTTP readers are proved, and agree with Python on 59,360 texts and 33 requests; 20,000 random requests didn't crash the HTTP reader.
- Hardening, with the final program: 3,000 damaged requests were each answered or closed and the server went on; 214 damaged model files each ended with a message and no crash, those that only differ in a text at the 1 GiB limit of the test. `tools/check_planted.sh`: all 16 planted bugs are refused.
- On the cards, writing a token asks for no new memory: 0 requests counted after the 8th new token, in the pass (`tests/cards:write`, 24 texts) and in the program's loop with sampling (4 texts). On the CPU backend it is also 0, in the pass, for both models: 3 short texts each, and one of 2,200 tokens each (`ON=cpu tools/write.sh`). The program's loop with sampling wasn't counted there. Lists come from a shelf and go back to it (`engine/math/src/held.rt`), and the model's last layer is no longer read from the file for each token. After the change both models pass the CPU gates with the same numbers as before (Qwen4: worst cosine of the last state 0.99895, top token 3,559 of 3,559; NemoChonk: 0.99559, 3,306 of 3,306), and the CPU speeds are the same.
- Threads stay on the fast cores (`--cores`), memory is locked with `mlockall` where Linux allows it, and a placement table in bytes is printed before loading. Speeds: `docs/BENCHMARKS.md`.

**KV cache formats** (`--cache-type-k`, `--cache-type-v`, only on the cards). Checked with keys and values in the same format, on the 24 prompts, last state only:

| | Gate | Qwen4 f32 | Qwen4 f16 | Qwen4 q8_0 | NemoChonk f32 | NemoChonk f16 | NemoChonk q8_0 |
|---|---|---|---|---|---|---|---|
| Worst cosine | 0.99 | **0.90109** | **0.79654** | **0.70415** | 0.99441 | **0.95316** | **0.54587** |
| Top token | 99% | 99.27% | **97.95%** | **95.45%** | 100% | 99.70% | **98.37%** |
| Top-5 overlap | 90% | 98.83% | 95.64% | 93.00% | 99.93% | 99.45% | 97.36% |
| Perplexity | 1% | +0.053% | +0.210% | +0.888% | +0.007% | +0.058% | +0.021% |

- Bold fails. Qwen4 in f32 fails as in Milestone 5a, and NemoChonk in f32 fails only inside block 37 (Milestone 5b), which this table doesn't show. `f32` stays the default. Greedy texts and 10,000 tokens were not run with `f16` and `q8_0`.
- The card's code is exact by itself: `tests/gpu:kv` finds 0 of 98,304 stored numbers and 0 of 57,344 results of attention different, for each format and card.
- Why Qwen4 drifts: `tools/explain_kv.py` compares `f16` with `f32`. Where a block chooses other experts (11.7% of cases), it adds a median error of 2.4e-2, elsewhere 3.0e-5, and 91 of the 100 largest jumps come with other experts. So most of the drift is rounding that changes the choice. That is a correlation, not a proof. `q8_0` wasn't analysed this way.
- NemoChonk with `f16` drifts in the same way. `tools/explain_kv_nemochonk.py` computes each choice from the saved states, in both runs. Where a block chooses other experts (1.44% of cases), it adds a median error of 2.7e-2, elsewhere 2.3e-5, and 99 of the 100 largest jumps come with other experts. This too is a correlation. `tools/explain_nemochonk.py`, whose limits were made for the smaller errors of `f32`, leaves 22 tokens without an explanation.

### Faster prompt reading (2026-12-19)
The owner asked for faster prefill, after what llama.cpp, Strata and others do.

| Tokens/s, one text of 2,200 tokens, both cards | Before | After | With `--batch-size 1024` |
|---|---|---|---|
| Qwen4 | 160 | 401 to 428 | 430 |
| NemoChonk | 76 | 247 to 249 | 295 |

Short texts and single cards are in `docs/BENCHMARKS.md`. Writing: Qwen4 57.3 (57.2 before), NemoChonk 36.1 (35.6 before).

What changed, in the order of the gain:
- **Batches of 512 instead of 32, with the uses sorted by expert** (`engine/gpu/shim/grouped.cu`, `engine/cards/src/grouped.rt`). A block of threads unpacks 64 rows
  and multiplies them with up to 64 vectors. For Q8_0 the P100 goes from 563 to 2,850 billion products/s at 256 vectors.
- **Both cards at the same time.** While card 0 works on a batch, card 1 works on the one before. Qwen4 went from 268 to 406 tokens/s.
- **Missing experts pass through guest slots on the card**, copied from pinned memory while the kernels work on the wave before. Over the P100's slow link
  (3.3 GB/s), when that card works alone, experts with fewer than 12 uses in a batch stay on the CPU.
- **The recurrences** read their memory once for each step instead of twice.
- **Qwen4's table rows** are announced to Linux for the whole text at once. With none of them in memory: 445 instead of 299 tokens/s (batch 1,024).
- Attention and the scores have room for 32 tokens and take turns, which leaves more slots for experts.

Gates on the final version, batch 512, planner's split: both models pass.

| Gate | Limit | Qwen4 | NemoChonk |
|---|---|---|---|
| Worst cosine, without what follows a proven tie | 0.99 | 1.0000000 | 1.0000000 |
| Skipped, of all states of a token after a block | | 44.56%, all in one text | 38.46%, all in one text |
| Top token, over everything | 99% | 3,533 of 3,559 (99.27%) | 3,306 of 3,306 |
| Top-5 overlap, over everything | 90% | 98.83% | 99.93% |
| Perplexity of the prompts, over everything | 1% | +0.0521% | +0.0064% |
| First 32 greedy tokens, both cards and the P100 alone | 90% of prompts | 24 of 24 | 24 of 24 |

- Kernels: 45 of 45 checks on each card, with and without tiles for small matrices, and 192 of 192 for the experts' kernels, half of them for the sorted ones.
- The gates look at every block, so the cards take turns there. With both at once, all scores after the 2,200 tokens and after 63 more are the same bits as without.
- Batches of 32 gave Qwen4 100% of the top tokens and skipped 11.92%. Other batches round differently, so ties fall elsewhere. The limit of 99% is close: 99.27%.
- The perplexity on 10,000 tokens was not run again.

Found on the way: summing 2,048 products in one chain rounded too much (top token 99.10%), so each strip of 32 is summed first. Qwen4 on the 3060 Ti alone ran out of memory,
because CUDA rounds small buffers up to 2 MiB, which the planner now counts for each block. A case of `tools/check_ties.py` planted its error after a tie of a later block.
Strata reads Qwen4 in Q8_0 on this machine at about 1,176 tokens/s, so there is still room.

### Serving both models to Unsloth (2026-12-19)
`run-qwen4.sh` and `run-nemochonk.sh` start the server with room for 65,536 tokens (README, "Serve a model"). Unsloth's own client code passes
all checks of `tools/check_unsloth.py` with both models, as the provider types llama.cpp and Custom. *(Historical note: on 2026-12-19 tools were not yet supported and `tools/check_unsloth.py` line 37 asserted refusal; tool calling landed on 2026-12-20, see "Server tool calling" above.)*
Long prompts with a hidden word: Qwen4 45,628 tokens at 539/s, NemoChonk 33,029 tokens at 289/s, both found it. Ctrl+C in a terminal ends it at once and frees the cards.

### Earlier chats are remembered (2026-12-19)
The owner asked for prompt caching. It is in RAM only, since `PROMPT.md` leaves a cache on disk out of the first version.

How it works:
- Attention keeps a row for each token, so going back only means to forget the later ones. The recurrent blocks, Qwen4's running sums and its
  table's last rows change in place, so they are copied at certain places, the marks: about 64 MiB each for Qwen4 and 32 MiB for NemoChonk
  (`engine/cards/src/saved.rt`, and the same for the CPU passes).
- `engine/reuse` decides: a mark at each prompt's end, and after each 8,192 tokens of a long one, at most 8 a text. If another text comes, the old
  one's rows are copied to RAM first, for texts of 256 tokens or more. The oldest go when the limit is reached. The proved `engine/memory` budget
  checks the limit, but which texts are found is only tested.

Time to the first token on both cards, in one chat (`temperature` 0, one run):

| | Qwen4 | NemoChonk |
|---|---|---|
| First question, about a long document | 19.25 s (9,990 tokens) | 24.46 s (7,228 tokens) |
| Second question, after a request for a title in between | 0.71 s | 0.82 s |
| Back after another long chat, the same question again | 0.18 s | 0.08 s |
| Fifth question | 0.27 s | 0.22 s |
| The same with `cache_prompt: false` | 19.54 s | 24.53 s |

Checks, on the final version:
- `tests/reuse:chats`: 23,776 random prompts and 224 failures with a stand-in for the model. The scores are always those of the whole text, and the bytes stay below the limit.
- `tests/cards:back`: scores after going back, and after another text took its place, against reading at once, for 13 tokens. On the CPU the same bits, for both models.
  On the cards they differ by at most 0.00001, with marks at whole batches. With a mark within a batch, which is the usual case in a chat, it is up to 0.047 for Qwen4 and
  0.00001 for NemoChonk, since other batches round differently. The top token was the same each time.
- `tools/check_server.py`: 44 of 44 for both models, 6 of them new: the same prompt, a next turn, another chat in between, an edited turn, and the counts.
- 24 of 24 greedy texts are the same for both models, and 0 bytes in swap. The gates weren't run again, since the passes compute the same as before.

Found on the way: since "Faster prompt reading", each new token asked for memory about 27 times for Qwen4 and 49 times for NemoChonk, and started two threads for nothing,
so the 0 under Milestone 6 was no longer true. Both are fixed: it is 0 again for both models, in the pass and in the program's loop with sampling (24 texts each).
The test also counted its own list, which is fixed too.

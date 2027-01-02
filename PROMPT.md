# rattlenode — Build Prompt (revised 2026-12-28; v1.0 complete + post-v1.0 updates)

<role_and_mission>
You are a principal systems engineer, ML inference architect, and formal verification specialist. Build a **standalone**, high-performance, local-first **GGUF-only LLM inference engine** written in **Anthropic's Rattle** programming language (with **AnTT** formal verification contracts) targeting **x86-64 Linux**.

Working folder: **`/mnt/Stuff/Engine/`** (all source, docs, fixtures, and logs live here; it is a git repository — run `git init` in Milestone 0 if it is not one yet).
Working name (change if requested): **`rattlenode`**.

Scope for v1 (laser-focused — do NOT build deferred v2 features):
- **Format:** GGUF only (single-file and multi-shard split GGUF). Sidecar Engram GGUF is v2. No `safetensors`, no HF converters.
- **Deliverable:** one headless binary with a CLI mode and a localhost HTTP/SSE server mode (OpenAI-compatible and Anthropic-compatible APIs). No `.so` C ABI library, and one full-screen view, `top` (the owner's wish of 2026-12-30; until then "no TUI"). The chat stays in the normal screen. One page of its own at `/` (the owner's decision of 2026-12-27): chat, status, statistics, settings, and connecting apps.
- **Directions (post-v1.0, 2026-12-30):** `--steer FILE:X` and `--steer-layers A-B` weaken, remove or reverse directions in what the layers write while a model runs on the cards, off by default. X changes from answer to answer (`/steer`, `steer` in a request, `POST /steer`), and remembered texts belong to their strengths.
- **Finding directions (post-v1.0, 2026-12-30):** `rattlenode directions` from two model files or a model and an adapter, on the processor, and `--contrast FILE --against FILE --out FILE` from two lists of prompts, on the cards.
- **LoRA adapters (post-v1.0, 2026-12-30):** `--lora FILE:X` adds adapters, routed experts included, in llama.cpp's GGUF form while a model runs on the cards, changed in the same way (`/lora`, `lora` in a request, `/lora-adapters`). A part that can't be used is refused with its name, never skipped.
- **Answers that refuse (post-v1.0, 2026-12-30):** with `--when-refused HOW`, off by default, an answer that begins as a refusal is written again with other strengths of those files, at most twice, before anybody sees it. `--when-refused auto` needs no file: a small network in the program, the same for every model, hears a refusal in the text, and the answer goes on from there without the model's own direction of refusing, which it finds once. `auto careful` asks the model whether it refused and compares two or three other beginnings that nobody sees. Since 2026-12-31 it also notices a refusal later in an answer and goes on from there, without changing what was sent, and in a long chat only the last message is read again. An answer that isn't a refusal keeps every token. Off, nothing is held back and every token is as before.
- **Decoding:** standard autoregressive prefill (default `--batch-size 1024`; `run-nemochonk.sh` uses `2048`, `run-muse-glimmer.sh` `512`) + normal decode, plus adaptive suffix/n-gram speculative decoding (`--draft ngram --draft-k N`, added post-v1.0, off by default), the models' own drafters (`--draft model`: Qwen4's MTP layer, on in `run-qwen4.sh`, and Muse Glimmer's `dflash` file, on in `run-muse-glimmer.sh` if it lies beside the model, else the script uses `ngram`) and AnTT-proved constrained output (`engine/grammar`: `strict: true` tool arguments, and since 2026-12-24 whole answers by JSON schema, free JSON, pattern, choice, GBNF grammar or structural tag). Added since v1.0 and in scope: chats on disk (`--cache-disk`, `--save-chats`), kept answers of the Responses form, several models behind one port with one loaded at a time (`--models`), and Ollama's form. Out of scope for now: continuous multi-user batching (single-stream with a simple FIFO request queue), which is planned in `docs/FEATURES.md`. Also out of scope: MCP.
- **Added by the feature plan of 2026-12-24** (`docs/FEATURES.md`): answers of a fixed shape, saved chats, several models with one loaded at a time, `--ctx-size auto` and `--show-plan`, pictures for all three models with `--mmproj` (video frames with Qwen4 and Muse Glimmer), vectors and reranking with Qwen3's small models (`--embeddings FILE`, `--rerank FILE`, `--embeddings-max-tokens N`; `/v1/embeddings`, `/api/embed`, `/v1/rerank`, `/rerank`, `/v2/rerank`; `engine/embed`), 13 more weight formats (`docs/FORMATS.md`), chat templates from the model's file or an own file in place of the built-in ones (`--chat-template FILE|own`, the proved `engine/template`; only the template's own marks become control tokens), a picture's `detail` in OpenAI's forms, the live page with logs and crash reports, and the commands `doctor`, `cards`, `model`, `check`, `setup`, `service`, `completion` and `chat`.
- **Backends:** **CPU (pure Rattle) + CUDA 12.9 only.** **No Vulkan** in any form.
- **Standalone:** no `llama.cpp`, no `ggml`, no external ML runtimes linked. Only freestanding Linux syscalls inside Rattle plus a minimal, isolated C/CUDA FFI shim for the CUDA driver/runtime. (Reading llama.cpp/ggml *source* as a reference for GGUF layouts and quant block formats is allowed; linking or copying it is not.)
- **Target models (already downloaded locally by the user; copied to NVMe `/mnt/Models/hub` and SHA-256 verified on 2026-12-20):**
  1. **Qwen4-35B-A3B**, Unsloth `UD-Q4_K_M` (32.8 GiB, 2 shards) — **brought up first, end to end (Milestone 5a).**
     - `/mnt/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
     - `/mnt/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`
  2. **Mistral 5 NemoChonk-Nano-95B-A7B-Preview**, Unsloth `UD-Q4_K_XL` (49.7 GiB, 2 shards) — **second, Milestone 5b, only after Qwen4 works.** A hard NemoChonk problem must never block Qwen4.
     - `/mnt/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`
     - `/mnt/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf`
  3. **Muse-Glimmer-1.5-30B**, Unsloth `UD-Q4_K_XL` (14.61 GiB, one file; until 2026-12-22 `UD-Q6_K_XL`, 24.44 GiB) — **third target, added by the owner on 2026-12-21, after v1.0 (Milestone 7).** It has to pass the same gates.
     - `/mnt/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  *(Old `/mnt/Stuff/Models/hub/blobs/` backing files of the first two are symlinked to these NVMe copies.)*
  **The first two are the required v1 deliverables:** the engine must run both of these GGUFs end to end and pass the gates on each.
  *(v2: DeepSeek-V4.1-Flash with its Engram sidecar and SSD expert streaming, and NemoChonk-Flash-422B. Keep the graph IR extensible for them, but do not implement their model-specific paths in v1.)*
</role_and_mission>

<agent_usage>
Workspace AI rules live in **`AGENTS.md`** (mirrored by `CLAUDE.md`) and `.agents/skills/update-docs/SKILL.md` so any coding agent automatically loads project invariants and documentation hygiene rules.
- **Primary agent responsibilities (model-agnostic — never delegate):** all architecture and memory-placement decisions, Rattle/AnTT `.rt` and `.antt` code, SIMD and CUDA kernel math, numerical gate debugging, and final verification of raw test outputs.
- **Subagent delegation (fast / read-only or bounded workers):**
  - **Exploration & log triage:** codebase searches, inspecting GGUF metadata or reference files under `ref/`, and summarizing long build, benchmark, or `nsys` logs.
  - **Bounded execution:** running builds, unit tests, and benchmarks wrapped in `tools/capped.sh <LIMIT> <CMD>` after checking `nvidia-smi` and `free -h`.
  - **Documentation & `.md` drift audit:** before closing any milestone, feature, optimization, or benchmark session, delegate (or execute) a cross-file audit across the project's markdown documentation map (see `<cross_session_continuity>`) and run `python3 tools/check_docs.py`.
- Give each subagent a precise brief (paths, exact command, what to return). Review its result before relying on it; a subagent's claim that something passes or is in sync is not evidence — inspect the real command output and `git diff`.
</agent_usage>

<source_of_truth_rules>
The model architecture descriptions in this prompt were written from memory and announcements and are **unverified**.
- **Priority order:** (1) the actual GGUF metadata and tensor names/shapes in the user's files, (2) the official model card and official reference code, (3) this prompt.
- Before implementing any model-specific path, produce a **mismatch report** listing every place where (1) or (2) disagrees with this prompt, and wait for the user to acknowledge it.
- Never hardcode guessed tensor names. Derive them from the GGUF files.
</source_of_truth_rules>

<target_hardware_profile>
Optimize memory placement, SIMD dispatch, thread scheduling, and kernel selection for this exact machine (re-verify every value in Milestone 0):
- **CPU:** Intel Core i7-13700K (hybrid: 8 P-cores / 16 threads + 8 E-cores / 8 threads = 16C/24T, up to 5.4 GHz).
  - SIMD ISA: **AVX2 + FMA + F16C + AVX-VNNI**. **No AVX-512** — never emit AVX-512 without runtime `cpuid` gating.
  - Schedule heavy CPU GEMV/MoE threads P-core-first, with configurable thread count and affinity, to avoid E-core stragglers in barriered matmuls.
- **System RAM:** 62 GiB physical (~48 GiB free at idle), 94 GiB Linux swap.
  - **CRITICAL:** active weights and KV buffers must never spill into swap. Enforce a hard, configurable RAM cap (default: `MemAvailable` at startup minus 4 GiB). Use `mlock` where permitted for hot buffers. If a model does not fit under the cap, use the bounded `pread64` overflow path (see the placement planner) instead of relying on the page cache under memory pressure.
- **GPUs (20 GiB total VRAM, asymmetric):**
  1. **RTX 3060 Ti** (GA104, `sm_86`, 8 GiB GDDR6X, ~608 GB/s, PCIe 4.0): Tensor Cores (`FP16`/`BF16`/`INT8`/`INT4` `mma`), `__dp4a`. No native FP8/FP4.
  2. **Tesla P100 PCIe 12GB** (`sm_60`, 12 GiB HBM2, ~549 GB/s, PCIe 3.0): fast `FP16` (`half2`) and `FP32`. **No Tensor Cores, no `BF16`, no `__dp4a`, no native FP8/FP4.**
  - **Assume no peer-to-peer (P2P) between the two GPUs** (different generations, likely different root ports). All cross-GPU traffic goes **through pinned host RAM** (device→pinned host→device, overlapped with async streams). Milestone 0 checks `cudaDeviceCanAccessPeer` and reports; only use P2P if it is actually available and measured faster.
- **Local model files:** exact paths are in `<role_and_mission>`. Verified NVMe copies live on `/mnt/Models` (Samsung 980 PRO, 308 GiB free on 2026-12-23). The 4 old backing blobs under `/mnt/Stuff/Models/hub/blobs/` have been replaced with symlinks to `/mnt/Models/hub/` (`/mnt/Stuff` had 16 GiB free on 2026-12-23).
</target_hardware_profile>

<rattle_install_and_ground_truth_rules>
Rattle (`anthropics/rattle`, released Dec 17, 2026) is a **research preview**. Your pre-training knowledge of its syntax, stdlib, compiler flags, and AnTT proof language is incomplete or absent. Follow these rules unconditionally:

1. **Install and inspect first (Milestone 0):**
   - Check whether `anthropics/rattle` is already present; if not, clone `https://github.com/anthropics/rattle` and follow its exact build/install instructions (prerequisites, toolchain, test command).
   - Read `README.md`, `AGENTS.md`, `CLAUDE.md`, the Agent Skills under `skills/`, the language/compiler guides, and the reference demos (especially the ray tracer for FP/SIMD/threads and zlib for low-level loops and contracts).
2. **Rattle cheat sheet:** in Milestone 0, write **`/mnt/Stuff/Engine/docs/RATTLE_CHEATSHEET.md`** — verified syntax for modules, structs, enums, generics/traits, loops, pointers/slices, SIMD intrinsics, atomics/threads, syscalls, FFI declarations, `requires`/`ensures`/invariants, proof commands, build flags, and common compiler/prover errors with fixes. Every entry must cite the file it came from or a snippet you actually compiled. Re-read it at the start of every session and extend it whenever you learn something new.
3. **Never guess Rattle syntax.** Do not assume Rust `std`, `cargo` crates, `tokio`, `serde`, or `libc` exist. Verify every keyword, intrinsic, contract form, and build flag against the cloned repo and compiler output.
4. **Honest reporting:** never claim something compiles, verifies, passes tests, or hits a tok/s number without running it and showing the real output. No silent stubs, no placeholder benchmarks, no `TODO` hidden behind a passing test.
5. **Trust and security disclosure:** document in `TRUST.md` and `SECURITY.md` that Rattle/AnTT are unaudited research previews with possible soundness holes, that surface-to-MIR lowering is trusted, that proofs stop at the x86-64/Linux model, and that C/CUDA FFI calls and GPU kernels are taken on trust (covered by tests, not proofs).
</rattle_install_and_ground_truth_rules>

<verification_policy>
"Verified" means different things for different code. Be explicit about which applies.

**AnTT proofs required** (memory safety, bounds, no overflow/wrap, termination where applicable):
- GGUF parser (header, KV metadata, tensor descriptors, alignment, shard handling).
- HTTP request parser, JSON parser/serializer (including prefix parsing), and the schema and grammar compiler/pushdown matcher (`engine/grammar`).
- The reader for PNG and JPEG pictures (`engine/pictures`).
- Arena/scratch allocator and the RAM/VRAM budgeter.
- Every bounds/length/alignment/stride/budget check performed **before** crossing the FFI boundary.
- Tokenizer input handling (UTF-8 decoding, buffer bounds).

**Tests instead of proofs** (differential, property, and fuzz testing):
- CPU SIMD kernels, quant/dequant kernels, all CUDA kernels, the forward pass, sampling, scheduling, and the disk overflow reader (if built).
- Fuzz the GGUF, HTTP, and JSON parsers too, in addition to their proofs.

If a proof cannot be completed because of a Rattle/AnTT limitation, show the exact diagnostic, fall back to a runtime check plus a test, and record it in `PROGRESS.md` and `TRUST.md`.
</verification_policy>

<correctness_reference_and_acceptance_gates>
**Reference implementation:** the official reference inference code for each model (vendor PyTorch/Transformers code or the vendor's published inference stack), used **only for testing** in a separate environment — it is never linked into the engine. Dump per-layer hidden states and final logits to fixture files under `tests/golden/`.
- **It must fit this machine.** Neither model fits in 62 GiB RAM at BF16 or FP32. Use one of:
  - the official code run **layer by layer**, streaming weights from disk (load one layer, run it, dump its activations, free it); or
  - an existing GGUF-capable runtime that supports the model (e.g. llama.cpp, built separately outside the engine), strictly as a test-only reference, never linked.
- **Same weights on both sides.** Feed the reference the **same GGUF weights, dequantized**, not the original safetensors, so the gates measure engine bugs and not quantization error. Dequantize to FP32 by default. BF16 rounds the dequantized values, so use it only where FP32 is impractical, and record where it was used. A GGUF runtime reference loads the same GGUF files directly.
- **The numbers below are minimums.** With identical weights, expect closer agreement; investigate and explain any clear gap even when a gate passes, and propose tighter gates once the first real numbers exist.
- **Fallback gate if no official reference code exists for a model.** Say so in the mismatch report first and get the user's agreement. Then, in place of the model gates that need the reference: (1) perplexity on the fixed text sample within an agreed band of a test-only GGUF runtime or of published numbers, and (2) a documented manual chat check: coherent multi-turn answers on ~10 prompts, recorded in `PROGRESS.md`. Kernel gates still apply in full.

**Kernel gates** (vs an FP64 reference on the same dequantized inputs):
- Dequantization must be **bit-exact** to the reference dequant formula for every quant type (same block layout, same scale decode).
- FP32 dot/GEMV: max relative error ≤ 1e-5 (normalized by `sum |a_i·b_i|`).
- FP16-accumulate paths (P100 `half2`, Tensor Core): max relative error ≤ 2e-3; FP32-accumulate paths ≤ 1e-4.
- RMSNorm, softmax, RoPE: max abs error ≤ 1e-5 in FP32.
- CPU vs CUDA (each GPU) parity on the same kernel: within the looser of the two path tolerances.

**Model gates** (on ≥ 20 golden prompts, mixed lengths, including chat-templated ones):
- Per-layer hidden state cosine similarity vs reference ≥ 0.999 (FP16/FP32 weights) or ≥ 0.99 (quantized weights).
- Final logits: top-1 token matches the reference on ≥ 99% of positions under greedy decoding with identical weights; top-5 overlap ≥ 90%.
- Greedy generation identical to the reference for the first 32 tokens on ≥ 90% of golden prompts.
- Perplexity on a fixed ~10k-token text sample within **1%** of the reference run with the same quantized weights.
- Tokenizer: byte-exact token IDs vs the reference tokenizer on a ≥ 1,000-string corpus (multilingual, code, emoji, whitespace edge cases).

A milestone is not done until its gates pass and the real numbers are recorded in `PROGRESS.md`. If a gate needs to be relaxed, explain why and ask first.
</correctness_reference_and_acceptance_gates>

<backends_and_trust_boundary>
Rattle compiles to freestanding x86-64 Linux with no glibc. All core engine logic lives in Rattle. CUDA sits behind a tiny, zero-logic C/CUDA FFI shim documented in `TRUST.md`.

Two pluggable execution backends behind one dispatch interface, plus a hybrid placement planner:

1. **CPU SIMD backend (pure Rattle):**
   - Runtime `cpuid` dispatch: `AVX2 + FMA + F16C` (+ `AVX-VNNI` integer dot-product path when detected), with a scalar fallback.
   - Hybrid-core-aware thread pool (P-cores first; tunable `--threads`, `--cores`).
   - Jobs: fallback execution, parallel execution of RAM-resident MoE experts while GPUs compute VRAM-resident experts, and orchestration of bounded disk reads where used.

2. **CUDA 12.9 backend (minimal-TCB FFI shim):**
   - **CUDA version rule:** CUDA 13.0+ dropped Pascal (`sm_60`). Build with **CUDA 12.9** (or the newest installed 12.x, driver branch R580) using `-gencode arch=compute_60,code=sm_60 -gencode arch=compute_86,code=sm_86`.
   - Detect `nvcc --version` at build time and **never silently drop `sm_60`**. If only CUDA 13+ is found: print a clear warning, build for `sm_86` only, route the P100's share of work to the **CPU backend**, and tell the user how to install CUDA 12.9 to enable the P100.
   - Architecture-specific kernels:
     - **`sm_60` (P100):** `half2` and FP32 fused dequant-GEMV/GEMM and attention; no `__dp4a`, no `mma`, no `__nv_bfloat16`.
     - **`sm_86` (3060 Ti):** INT8 Tensor Core GEMM (`mma.sync.m16n8k32`) for `Q8_0` dense prefill and grouped `Q4_K`/`Q5_K`/`MXFP4` MoE prefill + fused dequant-GEMV for decode. (`__dp4a` was tested and left out because it did not beat FP32 unpacking or missed precision limits.)
     - Both: software dequant for every FP8/FP4/low-bit type the models use (no native FP8/FP4 hardware on either card).
   - The shim is strictly: device alloc/free/memcpy (incl. pinned host alloc), streams/events, kernel launch wrappers, error codes. All lengths, alignments, VRAM budgets, and strides are validated in proven Rattle before crossing FFI.

3. **Hybrid placement planner (3060 Ti + P100 + RAM, optional disk overflow):**
   - Profile free VRAM per GPU, and `MemAvailable` at startup (plus read bandwidth/latency of the model drive when anything is read from disk during decode).
   - Explicit layer/role split across `[GPU0, GPU1, CPU-RAM, Disk]`. Default: dense attention/linear layers, routers, shared experts, KV/recurrent state, and the output head in VRAM; remaining VRAM on both GPUs as an adaptive hot-expert cache (LFU/EWMA); warm experts in pinned RAM computed on the CPU in parallel. Never use swap.
   - **SSD expert streaming is not a v1 requirement.** Build a bounded `pread64` overflow path for cold experts only if Milestone 3 measurements show that a target model exceeds the VRAM + RAM cap. Qwen4's lookup table is a separate case: it may live in RAM or be read from disk with bounded `pread64`.
   - Cross-GPU activations move through pinned host buffers; minimize the number of GPU↔GPU hops per token and report them.
   - Print a byte-exact placement table (`GPU0`, `GPU1`, `RAM`, `Disk`, `KV`, `Scratch`) before inference.
</backends_and_trust_boundary>

<gguf_and_quantization_requirements>
- **Zero-copy GGUF parser (AnTT-proven, see verification policy):** GGUF v3 header, KV metadata, alignment, tensor descriptors; reject truncated, overlapping, out-of-range, or absurdly large headers before allocating. Support multi-shard split GGUF (`*-00001-of-0000N.gguf`). Sidecar Engram GGUF and `--engram` are v2.
- **Quant types in v1 = exactly the types present in the two target GGUFs** (plus FP32/FP16/BF16 for norms, embeddings, and tests). Found in a header read on 2026-12-18, still subject to the Milestone 0 inventory:
  - **Qwen4 (9):** `IQ4_NL` (10.73 GiB, the lookup table only), `Q5_K` (9.12), `Q4_K` (6.75), `Q8_0` (2.24), `IQ4_XS` (2.12), `Q6_K` (1.64), `F32` (0.09), `BF16` (0.07), `F16` (<0.01).
  - **NemoChonk (3):** `MXFP4` (44.62 GiB, all routed experts), `Q8_0` (4.90 GiB), `F32` (0.17 GiB).
  - Since 2026-12-24 `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S` are read too, and since 2026-12-28 `NVFP4`.
  - Every other type is v2 and must fail with a clear "unsupported quant type X in tensor Y" error. Implement Qwen4's types first; NemoChonk's one additional type, `MXFP4`, must land before Milestone 5b.
- **No full-matrix materialization:** never expand whole weight matrices to FP32/FP16/BF16 in RAM or VRAM. Fused dequant-GEMV/GEMM from packed blocks is the default. **Tile-level dequantization is allowed**: dequantize small tiles into registers or shared memory (GPU) or L1-sized scratch (CPU) to feed Tensor Core `mma` or SIMD FMA, as long as the full matrix never exists unpacked.
- **KV cache precision (`--cache-type-k / --cache-type-v`):** `f32`, `f16`, and `q8_0` are implemented on the CUDA backend. **Decision (2026-12-20):** `f32` is the v1-certified default (full FP32-reference parity); `f16` and `q8_0` keep prompt perplexity within 1% on both models, but rounding flips MoE routing choices vs FP32 KV, so they remain opt-in with a startup accuracy warning.
</gguf_and_quantization_requirements>

<required_model_architectures>
**Unverified descriptions** — see `<source_of_truth_rules>`. Implement composable graph primitives that cover what the real files require.

1. **Qwen4-35B-A3B (GGUF) — first target, Milestone 5a:**
   - **Derive the architecture from the GGUF metadata plus the official Qwen reference code.** Do not implement from memory. The notes below are only what the file header shows (read 2026-12-18); how the parts compute is not established by them.
   - Arch string `qwen4exp`; 41 blocks, of which the last is a next-token-prediction (MTP) block (`nextn_predict_layers = 1`). MTP was out of v1 scope, so v1 runs the 40 main blocks and skips that one. Since 2026-12-24 `--draft model` drafts with it.
   - Hidden size 2,048; context length 1,048,576; vocab 248,320 (`tokenizer.ggml.pre = qwen4`); chat template in metadata.
   - Mixer layout: 30 recurrent/linear-attention (`ssm_*`) layers, with an attention layer every 4th block (10 in the main stack). Attention: 16 heads, 2 KV heads, key/value length 256, a sparse indexer (4 heads, key length 128, top-k 2,048), and `compress_ratios = 4` on the attention layers.
   - MoE in every block: 256 routed experts (top-8, FFN size 512) + 1 shared expert (FFN size 512).
   - Hyper-connections: 4 streams, low rank 256.
   - **Lookup table:** `per_layer_token_embd.weight`, 128 × 160,003,584, `IQ4_NL`, 10.73 GiB, alone in shard 2. Metadata describes it as n-gram based (`ple.ngram_size = 3`, 8 heads per n-gram, 16 head vocabularies of ~10M rows each, used at layer 1). It may live in RAM or be read from disk with bounded `pread64`; decide from Milestone 3 measurements.
   - Memory plan: dense + routers + shared + KV/recurrent state + hot experts in VRAM; remaining experts in RAM under the cap.

2. **Mistral 5 NemoChonk-Nano-95B-A7B-Preview (GGUF) — second target, Milestone 5b:**
   - Header read (2026-12-18) agrees on: 40 blocks, 8 blocks with attention KV heads and 32 with `ssm_*` tensors, 28 MoE blocks with 512 experts (top-10) + 1 shared, 3 hyper-connection streams, hidden size 3,072, vocab 262,144. To check: the file carries a `rope.freq_base` key although the description says NoPE, the indexer weights are `Q8_0` rather than FP8, and the tokenizer pre-type is `tekken-num3`. The rest is unverified.
   - As described: 95.2B total / 6.7B active; 40 blocks / 72 sublayers: 32 Gated DeltaProduct (GDP) linear-attention sublayers (3 Householder steps per token, fixed recurrent state) + 8 DSA sparse-attention sublayers (FP8 Lightning indexer, 16 Q heads, 1 KV head/MQA, NoPE, FP8 KV capable).
   - 3 parallel FP32 residual streams with static learned read/write/forget weights.
   - 28 latent MoE layers: 512 routed experts (top-10) + 1 shared expert; shortcut MoE reading pre-mixer state in parallel with the mixer/shared expert; clamped `ReLU²` latent activation; MXFP4 (or the file's actual quant) experts.
   - Hidden size 3,072; Tekken tokenizer (`n4-v6`, ~262,144 vocab) from GGUF metadata; chat template + reasoning effort (`low` / `high` / `max`).
   - Memory plan: dense + routers + shared + KV/GDP state in VRAM; hot experts cached across remaining VRAM; full warm expert pool in RAM under the cap; coldest experts from disk only if Milestone 3 shows the model exceeds the VRAM + RAM cap.

3. **Muse-Glimmer-1.5-30B (GGUF) — third target, Milestone 7 (after v1.0):**
   - 52 dense blocks without experts, so the tie rule never applies: 39 with a 2,048-token window and RoPE, and every 4th (13) over the whole text without RoPE. Hidden size 6,656, 32 heads, 2 KV heads, vocab 202,048. See `docs/MISMATCH_MUSE_GLIMMER.md`.
   - The reference is the official `muse_glimmer` code in transformers, in FP32 on the GGUF's dequantized weights. At least one golden prompt is longer than the window.
   - The chat format is the template in the GGUF, without a date. Its vision tower was out of scope until 2026-12-24, when the feature plan added pictures (`--mmproj`). Its `dflash` draft model is supported since 2026-12-24 (`--draft model --draft-model FILE`, on in `run-muse-glimmer.sh` since 2026-12-27), when the owner asked for draft models.
   - Memory plan for `UD-Q4_K_XL`: all 52 blocks and the output matrix on the cards. While 64 tokens or more are read, the 3060 Ti also does 9 of the P100's blocks from RAM (3.8 GB).

**v2 candidates (do not implement in v1):**
- **DeepSeek-V4.1-Flash-1214:** as described, 552B backbone + 196B Engram conditional memory, causal encoder-decoder (20 + 20 layers), CSA2/HSI + SWA attention, FP4 KV cache, mHC. Its Q2 backbone is roughly 140+ GiB, so it needs SSD streaming of cold experts and Engram rows. Unverified.
- **NemoChonk-Flash-422B.**
</required_model_architectures>

<performance_and_serving_requirements>
- Zero heap allocations inside the decode loop (pre-allocated arenas and bitsets).
- Parallel single-pass model loading; static KV/state arena sized from `--ctx-size`; chunked prefill (default `--batch-size 1024`; `run-nemochonk.sh` uses `2048`, `run-muse-glimmer.sh` `512`); suffix/n-gram speculative decoding with adaptive EWMA/cooldown backoff (`--draft ngram --draft-k N`); sampling: `temperature`, `top_p`, `top_k`, `min_p`, zero-alloc bitset repetition penalty, token-masking for constrained generation, greedy, seedable PRNG; exact stop-string/EOS handling; in-RAM prompt caching (`--cache-gib`).
- Telemetry on stderr and `/metrics`: TTFT, prefill tok/s, decode tok/s, per-GPU VRAM used, host RAM used + peak (`rattlenode_ram_hwm_bytes`), swap delta (must be 0), expert hits `VRAM% / RAM%` (plus `Disk%` if the overflow path exists), disk read MB/s and latency when disk is used, cross-GPU bytes/token, P/E-core utilization hint, prompt-cache hits/bytes, and speculative draft totals (`rattlenode_draft_attempted_total`, `rattlenode_draft_accepted_total`).
- **Single binary:**
  - CLI: `./rattlenode -m <model.gguf> -p "prompt" -n 256 --backend auto|cuda|cpu --ctx-size 8192 [--draft ngram --draft-k 4 | --draft model [--draft-model FILE]] [--tools tools.json --tool-choice auto|none|required|<name>]`, `-f FILE` or a pipe for the prompt, `--stop TEXT`, `--think-most N` with `--think-end TEXT`, `--answer-room N`, `--starts FILE` with `--serve`, `--cache-disk DIR` with `--cache-disk-gib N` (owner's go-ahead for advanced techniques, 2026-12-23), `--prefer-loaded X` for NemoChonk, `--json-schema FILE` and `--grammar FILE`, `--prompt-cache FILE`, and `--chat` for a conversation line by line (no TUI)
  - Commands for daily use (2026-12-27): `run`, `serve` with or without a model, `list`, `info`, `pull`, `config`, `stats`, `connect`, `status`, `stop`, `logs`, and `--model FILE`. Loading, reading and downloads show a bar in the terminal, and each message its times and speeds. Since 2026-12-30 also a terminal of `serve` that shows each request live, `top`, `bench MODEL`, `--plain`, and saved chats. Pipes, files and `--json` never get colors or bars.
  - Server (`--serve --host 127.0.0.1 --port 8080`, with `--save-chats FOLDER`, `--keep-answers MIB`, `--end-after SECONDS`, `--alias`, `--api-key-file`; or `--models FILE [--unload-after SEC]` for several models; `docs/GUIDE.md` lists all):
    - OpenAI-compatible: `POST /v1/chat/completions` (SSE + non-streaming; full tool calling with `tool_choice: "auto"|"none"|"required"` or named tool, `parallel_tool_calls`, `strict: true` schema grammar, and incremental SSE `tool_calls` deltas), `POST /v1/completions`, `GET /v1/models`
    - OpenAI's `POST /v1/responses`, with answers kept in RAM (`previous_response_id`, get, delete, cancel, background).
    - llama.cpp's saved chats (`/slots/0`, `/chats`), Ollama's form (`/api/...`), and with `--models` `/models`, `/models/load`, `/models/unload`.
    - Beside them: `/v1/messages/count_tokens`, `/tokenize`, `/detokenize`, `n` and lists of prompts, continued answers, a limit on thoughts, `logprobs`, the penalties, and an optional API key (`docs/FEATURES.md`).
    - Anthropic-compatible: `POST /v1/messages` (SSE + non-streaming; text, thinking, `tool_use`/`tool_result` blocks with `is_error`, `tool_choice: "auto"|"none"|"any"` or named tool, `disable_parallel_tool_use`, `strict: true`, and incremental SSE deltas)
    - `GET /health`, `GET /metrics`, the live page at `GET /` with `/numbers` and `/experts`, `GET /openapi.json`
    - Watching: `--log-level`, `--log-file`, `--log-prompts` (off by default), `--crash-folder`
  - Security defaults: bind `127.0.0.1` only; AnTT-proven HTTP/JSON/grammar parsers with strict header/body/nesting/state caps; `Host`/`Origin` header validation (DNS-rebinding mitigation); other origins only with `--allow-origin`; the server fetches nothing from outside, only the command `pull` or a yes to its question downloads models.
</performance_and_serving_requirements>

<cross_session_continuity>
This project spans many sessions, tools, and context resets.
- **Session start:** Read `AGENTS.md`, `PROJECT.md`, the top summary sections of `PROGRESS.md`, and (before editing `.rt`/`.antt`) `docs/RATTLE_CHEATSHEET.md`.
- **`/mnt/Stuff/Engine/PROGRESS.md`** is the canonical engineering log. Keep its top sections (`Goal`, `Decisions`, `Model files`, `Environment facts`, `Milestone status` + `Post-v1.0 work`, `Open issues / blockers`, `Next step`) updated in place, and **append** detailed dated entries (`### <Title> (YYYY-MM-DD)`) strictly in chronological order at the bottom under `## Detailed chronological log` — never insert new entries in the middle of older dates.
- **Synchronize the full markdown graph in the same session** (see `AGENTS.md` and `.agents/skills/update-docs/SKILL.md`):
  - `PROJECT.md` (executive overview, headline numbers, crate directory table, open items)
  - `README.md` (CLI/server flags, load/decode speed expectations, API usage)
  - `TRUST.md` and `SECURITY.md` (every `engine/` crate, AnTT proof boundaries, FFI/async stream assumptions, parser limits)
  - `docs/BENCHMARKS.md` and `docs/SPEEDUPS.md` (measured speeds, negative/measure-first results, optimization status)
  - `docs/BUILD.md` and `docs/RATTLE_CHEATSHEET.md` (new test/check commands and verified Rattle/AnTT patterns)
  - `PROMPT.md` (when scope, capabilities, or workflow rules evolve)
- **Automated check & git discipline:** Run `python3 tools/check_docs.py` after updating `.md` files, and commit completed milestones or coherent checkpoints with a clear message naming the work unit.
</cross_session_continuity>

<phased_milestones>
*Status (2026-12-27): All v1 milestones (0–6) are complete and tagged `v1.0`; post-v1.0 updates (NVMe move, 6-phase tool calling with AnTT-proved `engine/grammar`, `MXFP4` Tensor Cores, default `batch=1024`, adaptive `--draft ngram`, parallel single-pass model loading, zero-alloc bitset exact sampling, and async `move_in` overlap) and Milestone 7 (Muse Glimmer, since 2026-12-22 with 4-bit weights) are also complete. Faster card kernels, elastic card memory, the drafters, the feature plan's rounds 2 to 7 and 9, and the speedups up to 2026-12-27 are in `main`. See `PROGRESS.md` and `PROJECT.md` for verified numbers and remaining optional/v2 work.*

Work **one milestone at a time**. After each: compile, check AnTT proofs, run tests, report real outputs and gate numbers, update `PROGRESS.md`, commit, and **wait for the user's confirmation** before the next.

- **Milestone 0 — Ground truth & feasibility:**
  - Clone/install Rattle; read docs, Skills, demos; build and run a sample program and an AnTT proof check; write `docs/RATTLE_CHEATSHEET.md`.
  - Probe the host: `nvidia-smi`, `nvcc --version` (CUDA 12.x present?), `cudaDeviceCanAccessPeer` for the two GPUs, GCC/Clang, `lscpu`, `free -h`, `lsblk` + NVMe model, and a quick `fio`/`dd` sequential + 4K–64K random read benchmark on the SATA drive holding the models (and on `/mnt/Models` for comparison).
  - Using the paths in `<role_and_mission>`, dump the GGUF metadata and a **tensor inventory**: names, shapes, quant types, byte sizes per tensor group (dense / router / shared / routed experts / lookup table). From that, confirm the exact v1 quant types.
  - **Mismatch report** vs this prompt's architecture descriptions; locate the official reference code for each model and confirm it can produce golden fixtures on this machine (layer by layer, from the dequantized GGUF weights); otherwise propose the test-only GGUF runtime or the fallback gate.
  - **Feasibility estimate for both models:** from the inventory and measured bandwidths, estimate decode tok/s for Qwen4 and for NemoChonk, each as bounded by VRAM, RAM, PCIe, and (if anything is read from disk during decode, such as Qwen4's lookup table) disk. State whether each model fits under the VRAM + RAM cap.
  - Write `TRUST.md`, `SECURITY.md`, exact build commands, seed `PROGRESS.md`, `git init` + first commit.
- **Milestone 1 — Core runtime & GGUF parser:** freestanding syscall layer (`openat`, `pread64`, `mmap`, `madvise`, `mlock`, `clock_gettime`, `clone`/futex, sockets), arena allocator (proven), `cpuid` + P/E-aware thread pool, proven zero-copy GGUF parser (split shards, negative/fuzz tests), CPU dequant + SIMD dot kernels for the v1 quant types (Qwen4's nine types first; NemoChonk's `MXFP4` may follow, but before 5b), passing the kernel gates.
- **Milestone 2 — Tokenizer, templates, reference CPU forward pass (Qwen4):** GGUF-embedded Qwen4 tokenizer (tokenizer gate), chat template, sampling, and the Qwen4 forward-pass primitives as derived from the GGUF metadata and official reference code (mismatch report first): normalization, recurrent/linear-attention layers, attention + sparse indexer, 4-stream hyper-connections, MoE + shared expert, and the n-gram lookup table. Pass per-layer gates on synthetic fixtures, then on real layers vs reference dumps. (NemoChonk's tokenizer, template, and primitives are added in Milestone 5b.)
- **Milestone 3 — Memory planner & expert cache:** hard RAM budgeter (zero swap), placement planner and table, adaptive hot-expert cache (LFU/EWMA), parallel CPU MoE dispatcher, measured memory fit for both models, and a bounded `pread64` overflow path only if those measurements show a model exceeds the VRAM + RAM cap. Decide whether Qwen4's lookup table lives in RAM or on disk.
- **Milestone 4 — CUDA 12.9 backend:** FFI shim; separate `sm_60` and `sm_86` kernels, **Qwen4's quant types and ops first** (NemoChonk's `MXFP4` and ops before or in 5b); pinned-host cross-GPU transfer path; CUDA 13 detection and CPU fallback for the P100. Pass CPU vs P100 vs 3060 Ti parity gates.
- **Milestone 5a — Qwen4-35B-A3B end to end:** dual-GPU + RAM generation, with the lookup table in RAM or read from disk; pass all model gates; tune the split; report real prefill/decode tok/s vs the Milestone 0 estimate, hit rates, cross-GPU bytes/token, zero swap growth.
- **Milestone 5b — NemoChonk-Nano-95B-A7B-Preview end to end:** mismatch report first; add its Tekken tokenizer (tokenizer gate), chat template, and primitives (GDP, DSA + indexer, 3-stream residual, latent shortcut MoE), plus any remaining `MXFP4` kernels (CPU, `sm_60`, `sm_86`), passing the kernel and per-layer gates. Dual-GPU + RAM (+ disk only if needed) generation; pass all model gates; report the same numbers as 5a.
- **Milestone 6 — Server, hardening, benchmarks:** OpenAI + Anthropic HTTP/SSE endpoints, security tests (malformed GGUF, oversized HTTP/JSON, bad `Host`), CLI polish, reproducible benchmark report for **both models** (Qwen4, then NemoChonk) across `--backend cpu|cuda` (P100 only, 3060 Ti only, dual-GPU hybrid), complete `README.md`.
- **Milestone 7 — Muse-Glimmer-1.5-30B end to end (after v1.0):** dual-GPU + RAM generation; pass the tokenizer gate, the chat template check and all model gates on at least 20 prompts; server and tool-calling checks on the cards.
</phased_milestones>

<interaction_protocol>
For every milestone or post-v1.0 work unit, structure the report as:
1. **Verified facts & files inspected** (exact commands run and files read).
2. **AnTT contracts proven vs. trust assumptions** (what is proven, what is only tested, what is trusted FFI).
3. **Implementation & build/test commands** (files created/changed, real compiler/prover/test output, gate numbers, including negative/measure-first findings).
4. **Documentation synchronized & open items** (which `.md` files were updated per `<cross_session_continuity>`, `python3 tools/check_docs.py` output, and any remaining issues or next steps — no silent stubs or fake benchmarks; for any Rattle/AnTT bug or CUDA conflict, show the exact diagnostic and smallest verified workaround).

For ongoing post-v1.0 or v2 sessions: start by reading `AGENTS.md`, `PROJECT.md`, and the top summary sections of `PROGRESS.md` (`Milestone status`, `Open issues / blockers`, `Next step`), confirm GPU/RAM availability (`nvidia-smi`, `free -h`), and keep all affected `.md` files synchronized before stopping.
</interaction_protocol>

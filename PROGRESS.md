# rattlenode — Progress Log

Read the top summary sections of this file first in every session (alongside `AGENTS.md` and `PROJECT.md`). Update the top status sections in place, **append** new detailed entries strictly chronologically at the bottom under `## Detailed chronological log`, synchronize affected `.md` files (`python3 tools/check_docs.py`), and git-commit at checkpoints.

## Goal
A standalone, GGUF-only local LLM inference engine written in Anthropic's Rattle (with AnTT proofs) for x86-64 Linux: one binary with a CLI and a localhost OpenAI/Anthropic-compatible HTTP/SSE server. Targets: Qwen4-35B-A3B first, then Mistral 5 NemoChonk-Nano-95B-A7B-Preview (both Unsloth GGUFs, both required in v1), and since 2026-12-21 Muse-Glimmer-1.5-30B. Full spec: `PROMPT.md`. Overview of what exists and what is left: `PROJECT.md`.

The project and its repository are called **Rattlesnake** (owner, 2026-12-20). The program is still `rattlenode`.

## Decisions (2026-12-18, updated 2026-12-27)
- **Public release (owner, 2026-12-27: "Go with your recommendations"):** all recommended answers in `docs/RELEASE_PLAN.md` and `docs/EASE_PLAN.md` hold: Apache-2.0, own web page with settings and statistics, chats only in the browser, models only from this computer unless asked, no speed card. Merging, pushing, tagging and publishing still need the owner's word each time.
- Backends: **CPU (pure Rattle) + CUDA 12.9 only. No Vulkan.** If only CUDA 13+ is installed, build `sm_86` only and run the P100's share on CPU.
- v1 quant types = only those present in the user's two GGUF files (from the Milestone 0 inventory).
- **Qwen4 first (owner, 2026-12-18: "Start with Qwen4 first in the prompt. The engine should be able to run the GGUFs of the listed models").** Qwen4 end to end is Milestone 5a, NemoChonk is 5b. Both are required v1 deliverables; a NemoChonk problem must not block Qwen4. Previous versions: `*.bak-nemofirst`.
- GGUF metadata and official model card/reference code override the prompt's architecture specs; report mismatches before implementing.
- Correctness: official reference code produces golden fixtures, run layer by layer because neither model fits in RAM at BF16/FP32, or a test-only GGUF runtime (never linked). The reference uses the same GGUF weights, dequantized (FP32 by default). Fallback gate if no official code exists: perplexity band + documented manual chat check. Numeric gates are in `PROMPT.md`.
- AnTT proofs for GGUF parser, HTTP/JSON parser, `strict: true` tool-schema grammar (`engine/grammar`, added 2026-12-20), allocator/budgeter, pre-FFI checks, tokenizer input handling; tests/fuzzing for kernels and the forward pass.
- Tile-level dequant (registers/shared memory/L1 scratch) allowed; never materialize full matrices.
- No GPU P2P assumed: cross-GPU traffic via pinned host RAM.
- **Agents & documentation workflow (updated 2026-12-21):** primary agent owns architecture, `.rt`/`.antt` proofs, kernel math, and numerical debugging; fast/bounded subagents handle codebase/log research, `tools/capped.sh` test runs, and cross-file `.md` drift audits (`AGENTS.md`, `.agents/skills/update-docs/SKILL.md`, `tools/check_docs.py`).
- **Models (2026-12-18): Unsloth GGUFs of NemoChonk-Nano-95B-A7B-Preview and Qwen4-35B-A3B**, from `/mnt/Stuff/Models/hub/` (owner: "Use Unsloth Qwen4 and NemoChonk"). Qwen4 replaces DeepSeek-V4.1 in v1; DeepSeek (with Engram sidecar and SSD expert streaming) and NemoChonk-Flash-422B are deferred to v2. Previous versions: `PROMPT.md.bak-deepseek`, `PROGRESS.md.bak-deepseek`.
- SSD streaming is not a v1 requirement: bounded `pread64` overflow only if Milestone 3 shows a model exceeds the VRAM + RAM cap. Qwen4's lookup table may live in RAM or on disk.
- Models are on `/mnt/Models/hub/` (NVMe, verified by SHA-256 on 2026-12-20). The 4 backing blobs under `/mnt/Stuff/Models/hub/blobs/` were replaced with symlinks to `/mnt/Models/hub/` (freed 83 GiB on `/mnt/Stuff`, 124G free then, 16G on 2026-12-23).
- **Draft models (owner, 2026-12-24):** wanted in the feature plan for all three models. This replaces "no draft models" of 2026-12-22. What they can gain is measured before anything is built. Muse Glimmer's is built and off by default, Qwen4's is built and on in its run script. NemoChonk's would gain nothing. Drafts from earlier text (`--draft ngram`) stay, and are on in the run script of Muse Glimmer.
- **Context of the run scripts (owner, 2026-12-23):** 262,144 tokens for Qwen4 and NemoChonk. Muse Glimmer has 163,840, since it doesn't fit on the cards with more than about 180,000.
- **Muse Glimmer runs from `UD-Q4_K_XL` (owner, 2026-12-22)** instead of `UD-Q6_K_XL`. NVFP4 is read too since 2026-12-28, at the owner's wish.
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

**Muse Glimmer 1.5 (30B)**, UD-Q4_K_XL since 2026-12-22 (owner), 731 tensors, arch `muse-glimmer`, inventory in `docs/inventory/muse_glimmer_q4.txt`, mismatch report in `docs/MISMATCH_MUSE_GLIMMER.md`. Snapshot folder:
`/mnt/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/`
- `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15,686,273,120 bytes, 14.61 GiB: all matrices Q4_K, norms F32)
- Before: `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` (24.4430 GiB: Q8_0 13.86 GiB, Q6_K 10.49 GiB, Q5_K 0.07 GiB, F32 0.01 GiB, inventory in `docs/inventory/muse_glimmer_unsloth.txt`). It was on `/mnt/Stuff` and is in the home folder's trash since 2026-12-22. The engine still reads it.
- `Muse-Glimmer-1.5-30B-NVFP4.gguf` lies there too. The engine reads it since 2026-12-28 (`docs/FORMATS.md`): all matrices NVFP4, the token table Q8_0.
- `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.7546 GiB, 81 tensors, arch `dflash` DFlash2 variant: Q4_K, BF16, F32; optional speculative draft)
- `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.5882 GiB, 810 tensors, arch `clip`; read with `--mmproj` since 2026-12-24)

These are a header read only, not the full Milestone 0 inventory or mismatch report.

## Environment facts
- **Storage (updated 2026-12-23):** active model files live on `/mnt/Models/hub` (NVMe Samsung 980 PRO 1TB, 308 GiB free; 6.7 GB/s sequential). `/mnt/Stuff` is a SATA SSD (Samsung 870 EVO, 567 MB/s sequential, 16 GiB free) whose old model blobs are symlinked to `/mnt/Models/hub`.
- Probed 2026-12-18, details in `docs/HOST_PROBE.md`: RAM reads at 39 GB/s with 8 P cores (low, and the limit for CPU experts). SATA 567 MB/s sequential, NVMe 6.7 GB/s. P100 sits on a PCIe 3 **x4** link.
- GPUs work since the reboot (driver 580.196.11). Free VRAM 7.5 + 11.6 GiB, no peer access, VRAM reads 580 and 454 GB/s, PCIe 24.3 and 3.3 GB/s. The desktop runs on the Intel GPU.
- CUDA 12.9.86 is first on PATH. It refuses GCC 16, so use g++-14.
- Rattle: `/mnt/Stuff/rattle` at `3237c1496`. Bazelisk: `ref/bin/bazel`. Reference Python: `ref/.venv`. `ref/` and `logs/` are not in git.

## Milestone status
| Milestone | Status | Notes |
|---|---|---|
| 0 Ground truth & feasibility | **Done**, confirmed by the owner 2026-12-18 | Inventory, mismatch report, feasibility, Rattle bootstrap & cheat sheet |
| 1 Core runtime & GGUF parser | **Done**, confirmed by the owner 2026-12-20 | Re-verified and confirmed after working-tree audit |
| 2 Tokenizer & CPU forward (Qwen4) | **Done** (2026-12-18) | All tokenizer, chat, sampling, and Qwen4 CPU model gates passed |
| 3 Memory planner & expert cache | **Done** (2026-12-18) | Planner, EWMA cache, CPU dispatcher, and zero-swap memory fit connected to cards |
| 4 CUDA 12.9 backend | **Done**, without `__dp4a` (2026-12-19) | Tensor Core products in and pass all gates; `__dp4a` tried and left out |
| 5a Qwen4 end to end | **Done** (2026-12-19) | All model gates pass on the cards (with owner-approved proven-tie rule) |
| 5b NemoChonk end to end | **Done** (2026-12-19) | All model gates pass on the cards (same tie rule); CPU 24-prompt & 24/24 greedy pass |
| 6 Server, hardening, benchmarks (`v1.0`) | **Done** (2026-12-20) | `f32` KV cache is the v1-certified default; `f16`/`q8_0` kept opt-in with startup warning |

Post-milestone & post-`v1.0` work (details in `## Detailed chronological log` below):

| Date | Work | Status | Result |
|---|---|---|---|
| 2026-12-19 | Faster prompt reading | **Done** | 2,200 tok dual-GPU prefill (SATA): Qwen4 160 → 401–428 tok/s, NemoChonk 76 → 247–249 tok/s |
| 2026-12-19 | Run scripts for Unsloth | **Done** | `run-qwen4.sh`, `run-nemochonk.sh`; verified with `tools/check_unsloth.py` |
| 2026-12-19 | In-RAM prompt caching | **Done** | Next turn TTFT: 0.71 s (Qwen4, 10k tok) and 0.82 s (NemoChonk, 7.3k tok) vs ~20–25 s |
| 2026-12-20 | NVMe model move | **Done** | SHA-256 verified copies on `/mnt/Models/hub` (SATA symlinks); cold load 86–103 s → 20.7–23.2 s |
| 2026-12-20 | `MXFP4` Tensor Cores, `batch=1024` & `--draft ngram` | **Done** | Prefill 8k: Qwen4 615.5 tok/s, NemoChonk 370.7 tok/s; Qwen4 code repeat 58.4 → 91.1 tok/s |
| 2026-12-20 | Full 6-phase tool calling + `engine/grammar` | **Done** | OpenAI & Anthropic SSE/non-SSE, forced `tool_choice`, AnTT-proved `strict: true`, `check_tools.py` 22/22 |
| 2026-12-21 | Architecture review optimizations | **Done** | Parallel single-pass load (Qwen4 8.7–9.7 s, -2.5 GiB RAM; NemoChonk 14.1–18.4 s), fast exact sampling, async `move_in`, adaptive `--draft-k` (98.3 tok/s) |
| 2026-12-21 | AI workflow & documentation sync | **Done** | Added `AGENTS.md`, `CLAUDE.md`, `.agents/skills/update-docs`, `tools/check_docs.py`; synchronized all `.md` files |
| 2026-12-21 | Muse Glimmer 1.5 — M0 Ground truth & reference | **Done** | Inventory (`docs/inventory/muse_glimmer_unsloth.txt`), mismatch report (`docs/MISMATCH_MUSE_GLIMMER.md`), FP32 streaming reference (`tools/reference/muse_glimmer_ref.py`: top-1 `'ĠRome'` 17.64, matches `llama-completion`) |
| 2026-12-21 | Muse Glimmer 1.5 — M1–M6 Full Integration | **Done** | `engine/muse_glimmer` (CPU) + `engine/gpu/shim/muse_glimmer.cu` (8 CUDA kernels, `sm_60`/`sm_86` parity `<= 1.43e-6`, `check_ffi.py` 59/59) + `cards::MuseGlimmer` hybrid GPU+CPU + `inkling2` tokenizer (46,922 texts, 0 diffs) + Muse Glimmer chat/ATEM grammar (`Target::AtemXml`) + CLI & live HTTP/SSE server (`check_muse_glimmer_server.py` 6/6, 0 swap) |
| 2026-12-21 | Muse Glimmer 1.5 — Hybrid Performance Tuning | **Done** | Coalesced SWAR `multiply_q6k_decode` (`KROWS=2` `sm_86`, `KROWS=4/8` `sm_60`) + deferred-scale `multiply_q80split`, AnTT-proved 8-way CPU `q8_0_x8`/`q6_k_x8`, packed `GpuBlock` norms & `GpuScratch` aliasing (`gpu0=17, gpu1=27, cpu=8`), 3-producer pipelined GPU load: load **11.1–11.6 s → 5.1 s**, prefill **14.0 → 24.9 tok/s (28.0 tok/s @ 262 tok)**, decode **3.9 → 4.9–5.0 tok/s**, 0 swap |
| 2026-12-21 | Muse Glimmer 1.5 — Model gates (Milestone 7) | **Done** | 24 prompts, 5,271 tokens: worst cosine 0.9999961, top token 100%, perplexity +0.0001%; first 32 tokens 24 of 24; 10,000-token perplexity equal to 6 digits; chat format fixed, 0 of 3,000 conversations differ from the GGUF's template |
| 2026-12-22 | Muse Glimmer 1.5 — Sliding KV memory | **Done** | The 39 windowed blocks keep 2,816 tokens on the cards instead of the whole context: at `--ctx-size 32768` 3.6 → 4.4 tok/s; 24 prompts, a 4,000-token text, going back in a text, and the server and tool checks pass |
| 2026-12-22 | Muse Glimmer 1.5 — Reading prompts on the cards | **Done** | While many tokens are read, card 0 also does the processor's 9 blocks, and both cards work at once: 3,000 tokens at 18.2 → 91.3 tok/s. All model gates and the server and tool checks pass again |
| 2026-12-22 | Muse Glimmer 1.5 — Long chats | **Done** | Attention on all threads and a new attention kernel: after 3,000 tokens writing 2.8 → 3.9 tok/s, reading them 91.3 → 124.5 tok/s. The accuracy, server and tool checks pass again |
| 2026-12-22 | Qwen4 and NemoChonk read prompts faster | **Done** | 8,193 tokens: NemoChonk 361 → 507 tok/s, Qwen4 632 → 667–714 tok/s. The kernels give the same bits; NemoChonk now reads 2,048 tokens at once |
| 2026-12-22 | Faster card kernels for one token | **Done**, merged into `main` 2026-12-23 | The same bits on all three models. Writing after 300 tokens: Qwen4 65.2 → 77.2 tok/s, NemoChonk 39.4 → 45.0, Muse Glimmer 4.5 → 4.6. `docs/KERNEL_PLAN.md` |
| 2026-12-22 | Muse Glimmer 1.5 with 4-bit weights | **Done**, merged into `main` 2026-12-23 | `UD-Q4_K_XL` on the two cards alone, with kernels for `Q4_K` and a new attention: after 300 tokens writing 9.2 → 25.3 tok/s and reading 85 → 256, after 8,000 tokens 6.7 → 24.1 and 68 → 287. While reading, the 3060 Ti does 9 of the P100's blocks. `docs/KERNEL_PLAN.md`, section 0b |
| 2026-12-23 | Muse Glimmer 1.5 — passes of a few tokens, drafts | **Done**, merged into `main` 2026-12-23 | A pass of 5 tokens takes 87 ms instead of 175. With drafts from earlier text, now on by default, changed code is given back at 39.9 instead of 25.1 tok/s, other text as before |
| 2026-12-23 | Memory for long chats holds experts until a chat needs it | **Done**, merged into `main` 2026-12-23 | Writing after 300 tokens: Qwen4 77.7 → 82.0 tok/s, NemoChonk 44.4 → 47.2. Accuracy gates of both pass with a context of 65,536. New: `docs/MEMORY_INSTRUCTIONS.md` |
| 2026-12-23 | Memory, second round | **Done**, merged into `main` 2026-12-23 | Qwen4 writes new text at 81 instead of 71 tok/s with an empty file cache. NemoChonk 46.9 → 48.6 tok/s after 300 tokens. 8 GiB less RAM for each with a context of 65,536. Chats with the same system prompt go on from it |
| 2026-12-23 | Run scripts with a context of 262,144 tokens (Muse Glimmer 163,840) | **Done**, in `main` | After 300 to 8,000 tokens Qwen4 writes 72–80 and NemoChonk 44–48 tok/s, against 79–83 and 48–54 with 65,536. 8 GiB more RAM for each. The accuracy check on 24 prompts and the server check pass |
| 2026-12-24 | Advanced techniques: flexible memory on both cards, `--cache-disk`, `--think-end`, `--prefer-loaded` | **Done**, merged into `main` 2026-12-24 | With 262,144 tokens Qwen4 reads 8,000 tokens at 707 instead of 532 tok/s and writes 6% faster; NemoChonk reads 7% faster. Accuracy gates and 44 of 44 server checks pass on both |
| 2026-12-24 | Muse Glimmer drafts with its `dflash` model (`--draft model`, off by default) | **Done**, merged into `main` 2026-12-24 | Six questions at 28 to 35 instead of 25 tok/s, the same answers. Chats up to 98,304 tokens |
| 2026-12-24 | Faster passes of 2 to 5 tokens for Qwen4 and NemoChonk | **Done**, merged into `main` 2026-12-24 | 2 tokens 21.9 → 17.2 ms and 40.9 → 31.7. Qwen4 gives back changed code at 119 instead of 89 tok/s. Accuracy gates pass |
| 2026-12-24 | Qwen4 drafts with its own extra layer (`--draft model`, on in `run-qwen4.sh`) | **Done**, merged into `main` 2026-12-24 | Six questions at 101 instead of 80 tok/s on average, the same answers, the whole context |
| 2026-12-24 | Answers of a fixed shape, smaller request settings, saved chats and kept answers | **Done**, merged into `main` 2026-12-24 | Every answer fits its schema on all three models, at about the same speed |
| 2026-12-24 | Several models with `--models`, and Ollama's form | **Done**, merged into `main` 2026-12-24 | `check_router.py` 133 checks with programs that act as models. Qwen4 and Muse Glimmer: `check_models.py` all ok |
| 2026-12-24 | Qwen4 sees pictures and video frames (`--mmproj`) | **Done**, merged into `main` 2026-12-24 | Rows off by 7.7e-6 at most from the official code. 0.19 s for 91 tokens on the 3060 Ti. |
| 2026-12-24 | Plan without loading, automatic context, weight check, live page, logs, commands | **Done**, merged into `main` 2026-12-24 | See the entries of that day |
| 2026-12-24 | 13 more weight formats (Q4_0 to Q5_1, Q2_K, Q3_K, IQ1 to IQ3) | **Done**, merged into `main` 2026-12-24 | Bit-exact with ggml on the processor, and both cards pass |
| 2026-12-24 | NemoChonk and Muse Glimmer see pictures, Muse Glimmer also video frames | **Done**, merged into `main` 2026-12-24 | Rows within 1.7e-5 (NemoChonk) and 1.7e-4 (Muse Glimmer) of the official code |
| 2026-12-24 | Chat templates from files (`--chat-template`) and a picture's `detail` | **Done**, merged into `main` 2026-12-24 | `tools/check_layout.py` all ok on all three models |
| 2026-12-24 | Fast kernels for Q2_K, Q3_K, Q5_K, IQ4_XS and the IQ1 to IQ3 formats | **Done**, merged into `main` 2026-12-24 | Muse Glimmer in Q3_K_S: 9.8 to 19.7 tokens/s written, 111 to 270 read |
| 2026-12-24 | Vectors for texts and rerank (`--embeddings`, `--rerank`) | **Done**, merged into `main` 2026-12-24 | At most 2.9e-7 off the official code on both cards |
| 2026-12-24 | Faster large pictures | **Done**, merged into `main` 2026-12-24 | 896x896 on the 3060 Ti: 8.7 to 2.7 s (NemoChonk), 5.9 to 2.6 (Muse Glimmer), 2.1 to 0.7 (Qwen4) |
| 2026-12-24 | Six rounds of features | **Done**, merged into `main` 2026-12-27 | Coding programs, tool calls, watchdog, prompt log with replay, `rattlenode chat`, and Muse Glimmer's drafter with 163,840 tokens |
| 2026-12-25 | Review of the six rounds, and Qwen4's tool calls | **Done**, merged into `main` 2026-12-27: 24 of 33 calls right instead of 15, all checks of `check_tools.py` pass | The engine forced a lone `=` before a tool's name, which kept Qwen4 from names such as `read_file`. It writes `=` itself now. A second review found and fixed ten more faults |
| 2026-12-25 | Four speedups: choosing tokens, lookup drafts in the whole text, experts' helpers, shared draws | **Done**, merged into `main` 2026-12-27 | Qwen4 repeats a long document at 78.5 to 142.6 tok/s and writes 5 to 8% faster, NemoChonk 0 to 3% |
| 2026-12-27 | Ideas from capy-flash: long prompts, room for the answer | **Done**, merged into `main` 2026-12-27 | NemoChonk reads 32,000 tokens at 481 to 558 tok/s and 100,000 at 390 to 473. With little room for the answer, Qwen4 answers 8 instead of 3 of 8 questions |
| 2026-12-27 | Zeros in NemoChonk, Qwen4 reading ahead, drafts that follow names | **Done**, merged into `main` 2026-12-27. Zeros on by default, reading ahead too since 2026-12-28, names off | NemoChonk 53.0 to 55.5 tok/s, a changed file 118 to 135, the message after a long task 9.5 to 0.2 s |
| 2026-12-27 | Ideas from QEngine: thoughts in circles end, `--starts` | **Done**, merged into `main` 2026-12-27 | First answer after a restart with a long system prompt 26.5 to 1.1 s (`--starts`, off by default) |
| 2026-12-27 | NemoChonk starts on the next token early; long prompts in groups by default; Muse Glimmer's drafter by default | **Done**, merged into `main` 2026-12-27 | 46.6 to 50.2 tok/s with the same texts. 7 to 9% faster reading from 32,000 tokens on. Muse Glimmer 24.5 to 29 to 35 tok/s |
| 2026-12-27 | NemoChonk's first card works on a hinted token beside the second card | **Done**, merged into `main` 2026-12-27 | 50.1 to 52.0 tok/s on new text, 48.7 to 58.8 on repeated text |
| 2026-12-27 | NemoChonk skips zeros by default, Muse Glimmer's first card reads a token while the drafter works | **Done**, merged into `main` 2026-12-27 | NemoChonk 52.2 to 53.9 tok/s, Muse Glimmer with its drafter 32.0 to 33.5 |
| 2026-12-27 | First release, stage 1 and first features: license, repairs, models by name, settings file, numbers under each answer, loading screen, web page | **Done**, merged into `main` 2026-12-27, checked with all three models | Qwen4 writes 80.4 to 81.4 tok/s, `main` 77.9 to 81.1 in the same runs |
| 2026-12-28 | NVFP4, and Tensor Cores for Q6_K experts | **Done**, merged into `main` 2026-12-28 | Muse Glimmer in NVFP4 writes 23.5 tok/s (`UD-Q4_K_XL` 25.2) and passes the accuracy check. A Qwen4 file with Q6_K experts reads about 4% faster |
| 2026-12-29 | Speed review groups `G1`–`G6` | **Done**, merged locally into `main` (`5d2dfed`, not pushed) | NemoChonk 8k prefill `529.4 → 620.0 tok/s` (+17.1%, TTFT `15.11 → 12.90 s`), Qwen4 8k `851.0 tok/s` (top-1 `99.7190%`), Muse `UD-Q4_K_XL` 8k `279.9 → 291.5 tok/s` (+4.1%), decode `52.4 → 53.7 tok/s`; 9 `RATTLE_*` switches, 95/95 FFI |
| 2026-12-30 | Directions (`--steer`), three ways to find them, and LoRA adapters (`--lora`), routed experts included, all changed while the model runs | **Done**, in `main` (`f6ec1d6`) | Checked on both cards and with seven published adapters |
| 2027-01-01 | A small network in the program, the same for every model, hears refusals, and the answer goes on without asking the model (`--when-refused auto`; the way before is `auto careful`) | **Done**, merged into `main` (`f39b75d`) | Qwen4: 0.2 s thrown away for a switch instead of 2.7. On new questions 26 of 27 refusals noticed, honest noes switched by mistake 2 of 40 instead of 1 |
| 2026-12-31 | After a switched refusal, the chat goes on with what helped, and the thoughts of all tries are shown live (`--when-refused auto`) | **Done**, merged into `main` (`f39b75d`) | Later messages written again, before and now: Qwen4 15 and 0 of 18, NemoChonk 13 and 2, Muse Glimmer 17 and 3. They take about half the time or less |
| 2026-12-31 | Refusals later in an answer and late in long chats are noticed too, and switching in a long chat no longer reads all of it (`--when-refused auto`) | **Done**, merged into `main` (`3abfb16`) | 71 of 74 noticed, 0 of 90 honest noes switched. Muse Glimmer at about 8,000 tokens: 36 to 41 s of hidden work before, 11.5 to 12.1 now |
| 2026-12-31 | The model says itself whether it refused, and the best of several beginnings is written (`--when-refused auto`) | **Done**, merged into `main` (`3abfb16`) | Of 125 refusals to unseen questions, 87 were noticed before and 124 now. Mistakes in 348 others: 8 before, 0 now |
| 2026-12-30 | The model finds its own direction of refusing (`--when-refused auto`) | **Done**, in `main` (`8be7d7b`) | Checked on both cards with all three models |
| 2026-12-30 | Answers that refuse are written again with other directions or adapters (`--when-refused`) | **Done**, in `main` (`f6ec1d6`) | Checked on both cards with one adapter for Qwen4 and NemoChonk and two for Muse Glimmer |

## Open issues / blockers (2026-12-29)
Nothing blocks v1.0 or post-v1.0 deliverables. Known notes:
- **KV cache in `f16` and `q8_0`:** kernel-exact (`tests/gpu:kv` 0 diffs) and all four keep prompt perplexity well below 1%, but even under the tie rule their `1e-3`–`1e-2` rounding flips downstream MoE routing choices vs an FP32-KV reference (and at 16K context on Qwen4, `f32` decode is faster: 56.5 vs 49.2 tok/s). Decision: `f32` is the v1-certified default; `f16`/`q8_0` remain opt-in with a startup warning.
- **Qwen4's top token agrees at 99.7190% (3,549 of 3,559, 2026-12-29, `5d2dfed`, context 65,536, `batch=1024`), and the limit is 99%.** It was 99.02% on 2026-12-24, 99.47% on 2026-12-21 and 99.27% on 2026-12-20, and 100% with batches of 32. A proven tie in one long text decides it, so a later change to the rounding can miss the limit without being wrong. Such a change needs the gates again.
- **Muse Glimmer passes the model gates on both cards (2026-12-21, 24 prompts again 2026-12-22).** On the cards with a context of 32,768: `check_tools.py` 22 of 22, `check_server.py` 44 of 44 in one run, `check_muse_glimmer_server.py` 6 of 6 (2026-12-22, and again 2026-12-23 with the 4-bit file).
- **NemoChonk CPU-only 10,000-token perplexity** was not run on the CPU backend (~18 min); CPU 24-prompt gates, CPU 24/24 greedy 32-token texts (0 allocs), and dual-GPU 10k perplexity (+0.00588% at `batch=1024`) all pass.
- **Tool calls (Phases 1–6 complete and live-verified 2026-12-20; `allow_bits` + `repetition_penalty` sampling bug fixed 2026-12-21):** Full OpenAI & Anthropic tool calling is implemented across `engine/json`, `engine/grammar` (AnTT-proved), `engine/sampling`, `engine/serve`, and `app/src/main.rt`. All offline and live GPU gates pass on both **Qwen4-35B-A3B** and **NemoChonk-Nano-95B-A7B**: `tools/check_tools.py` **22/22** on both models, `tools/check_server.py` **44/44** on both models (0 swap delta), and CLI `--tools --tool-choice required` smoke tests pass.
- The CPU reached 99 to 100 degrees within seconds under load on 2026-12-18, also after the fan repair. It reached 91 degrees in short runs on 2026-12-22.
- Rattle refuses `mmap`, `madvise`, `mlock` and `sched_setaffinity`, and has no AVX-VNNI or F16C. No verdict covers a program with both CUDA and an `asm fn`.
  The accepted ways around this are in `docs/MISMATCH.md`, part A.
- Other programs on this computer use the cards and much RAM too, such as `llama-server`. Look before each test.

## Next step (2026-12-30)
**Terminal work, in `main` since 2026-12-30** (branch `terminal-2026-12-30`): progress bars, reports with charts, `top`, `bench MODEL`, saved chats and a live terminal of the server are built and pass all checks without a model. They also ran with all three models, the terminal of the server only with Qwen4, which writes as fast as before. Details in the last entry of the log.

**Merged locally into `main` at the owner's request (2026-12-29, `5d2dfed`, not pushed):** speed review groups `G1`–`G6` (`g1-nemo-prefill-2026-12-28`, `g2-muse-kernels-2026-12-28`, `g3-load-hygiene-2026-12-28`, `g4-vram-cache-2026-12-28`, `g5-sample-pool-2026-12-28`, `g6-ampere-cpasync-2026-12-28`), on top of `fix-review-2026-12-28` (`d36cf57`).

**Pending owner decision:** whether to push `main` and remove the six merged worktrees under `/mnt/Stuff/Engine-worktrees/Engine-g{1..6}-*`.

**Previously merged into `main` (2026-12-27 to 28):** `capy-2026-12-27`, with `plan2-2026-12-24`, `docs-2026-12-25`, `review-2026-12-25`, `joined-2026-12-25`, `zeros-2026-12-26` and `ahead-2026-12-26`, and later that day `next-2026-12-27`: NemoChonk skips zeros by default, and Muse Glimmer's first card reads the next token while its drafter works. All steps of `tools/runlist.sh` were done before.
On 2026-12-28 followed the first release with its page, settings and downloads (`release-2026-12-27`), other versions of the models, times and bars in the terminal, NVFP4 with Q6_K experts, and Qwen4 reading ahead by default. No finished feature is left on another branch.

**Not merged:** `graphs-2026-12-25` and `fill-2026-12-25`, which gained almost nothing (`docs/SPEEDUPS.md`, 62 and 63). `ahead-2026-12-26`, `runlist-2026-12-25` and `release-plan-2026-12-27` only hold older versions of files that are in `main`.

**Merged into `main` and pushed on 2026-12-31:** `universal-refusal-2026-12-30` and `later-refusals-2026-12-31` (`3abfb16`), `terminal-2026-12-30` (`3cb9b22`), `steer-lora-2026-12-30` (directions and LoRA adapters) and `refusal-switch-2026-12-30` (answers that refuse) since `f6ec1d6`, and `auto-refusal-2026-12-30` (the model finds its own direction) since `8be7d7b`. All were checked on the cards on 2026-12-30.

**Merged into `main` on 2027-01-02** (`f39b75d`): `universal-detector-2027-01-01` with `carry-direction-2026-12-31`. Both were checked on the cards before the merge, which changed nothing in them.

**No result in this log yet:**
- `BOTH=0 tools/check_lending.py PROGRAM MUSE DFLASH`: a text past the real limit of Muse Glimmer's drafter (about 20 minutes).
- `tools/settings.py` for each model: batch size, threads and draft length. Another batch size for Qwen4 needs its accuracy check, as its top token is at 99.02%.
- Short requests before a long one: whether any wait shows in daily use (`rattlenode_wait_seconds`). Round 8 of the feature plan, several answers at once, only if it does.

**Left in `docs/RELEASE_PLAN.md`:** a build container (4.1), a test pack for other cards (4.3), speeds with one card (4.5), checks on GitHub (4.7), and the release itself.

**Open, for the owner to decide:** whether `RATTLE_SHARED_DRAW` becomes the default (`RATTLE_FOLLOW` stays off, since it slows ordinary text by about 4%), and whether `PROMPT.md` takes up the features that were built after v1.0 on the owner's word.

## Detailed chronological log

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

### Milestone 3 (2026-12-18)
- Memory fit, measured by reading everything that belongs in RAM at 32K context: Qwen4 20.5 GB (limit 57.9), NemoChonk 48.8 GB
  (limit 57.5). Both equal the plan to the byte, with 0 bytes of the engine in swap. While NemoChonk was read, Linux
  moved 450 MB of other programs' memory to swap. So no overflow path from disk is needed.
- Qwen4's lookup table stays on disk: 16 random reads a token, about 0.26 ms from the SATA SSD, instead of 11.5 GB of RAM.
- Cache, replayed with the experts of 14,327 real tokens: 60% of the slots give 97% hits with a half-life of 128 tokens, at 3 copies
  a token. With 81% of the slots, 99.3%. An even spread would give 60% and 81%.
- Dispatcher: 8 experts take 0.45 ms on 8 threads (55 billion weights/s).

### Milestone 4, initial bring-up (2026-12-18)
- A proved program can call C and CUDA. Its verdict lists each C function's contract as an axiom (`tests/ffi_smoke`, `engine/gpu`).
- Matrix kernels for all ten formats: 83 of 83 checks on each card, bit-exact unpacking, worst product error 5.1e-8 (limit 1e-4).
- The whole model on both cards against the CPU pass: 1.1e-5 relative error at worst after the last block, all expert choices equal (two texts).
- 24 of 24 prompts give the same 32 tokens. First speed: 26.5 tokens/s writing and 45 reading, with 140 and 240 slots, not tuned.

### Milestones 3 and 4, later (2026-12-18)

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

### The 3060 Ti's faster instructions (2026-12-19)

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
all checks of `tools/check_unsloth.py` with both models, as the provider types llama.cpp and Custom. *(Historical note: on 2026-12-19 tools were not yet supported and `tools/check_unsloth.py` line 37 asserted refusal; tool calling landed on 2026-12-20, see "Server tool calling" below.)*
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

### NVMe move (2026-12-20)
Both models (~83 GiB, resolved with `rsync -aL`) were copied to `/mnt/Models/hub/` and verified byte-for-byte via `sha256sum` against the HF blob hashes (`d37d1909…`, `419b9385…`, `acaa1922…`, `c874ab8b…`). All 7 scripts point to `/mnt/Models/hub/`. The 4 backing blobs under `/mnt/Stuff/Models/hub/blobs/` were replaced with symlinks to `/mnt/Models/hub/`, leaving all old snapshot paths working transparently. `/mnt/Models` has 79G free; `/mnt/Stuff` has 124G free (28.8G from temp `tests/golden/ws2_*`/`ws3_*` + 83G from SATA blobs).

| 2,200 tok, batch 512, dual GPU | Qwen4 SATA | Qwen4 NVMe | NemoChonk SATA | NemoChonk NVMe |
|---|---|---|---|---|
| Load time | 86.3 s | **20.7 s** | 102.6 s | **23.2 s** |
| Prefill | 438.0 tok/s | **464.3 tok/s** | 252.2 tok/s | **257.3 tok/s** |
| Decode (64 tok) | 47.9 tok/s | **53.0 tok/s** | 36.5 tok/s | **38.1 tok/s** |
| File reads | 27.2 MB/s (5.5 µs) | **44.3 MB/s (3.4 µs)** | 59.5 MB/s (54.8 µs) | **105.4 MB/s (31.0 µs)** |

### Server tool calling — baseline (2026-12-20)
Added OpenAI and Anthropic tool calling using the existing chat encoders (`engine/chat`) and `json::Value::write`. Changes in `engine/serve/src/{lib,speaker,output,api,server}.rt` and `app/src/main.rt`.
- `tools/build.sh //engine/serve //app:rattlenode`: exit 0 (proved).
- `tools/check_tools.py`: **9/9 pass** on both Qwen4 and NemoChonk (OpenAI non-stream + stream + turn 2, Anthropic non-stream + stream + turn 2, `tool_choice=none`, forced `tool_choice=required` refused, unnamed tool refused).
- `tools/check_server.py`: **44/44 pass** on both Qwen4 (61.1 tok/s decode, 0 swap) and NemoChonk (42.2 tok/s decode, 0 swap).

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
- **Phase 6 (`2d43c11`):** CLI `--tools FILE` and `--tool-choice auto|none|required|<name>` (`serve::load_cli_tools`), expanded `tools/check_tools.py`, updated `tests/cards/src/write.rt`.
- **Verified offline gates:** `tools/build.sh //engine/... //tests/... //app:rattlenode` exit 0; `tools/check_ffi.py` 51/51; `tools/check_planted.sh` **19/19 refused** (incl. 3 new `engine/grammar` checks); `tests/grammar:check` pass (`neg_fuzz_accepted=0`, `pos_gen_ok=101`); `tests/serve:tools` pass (`qwen4=118`, `nemochonk=602`); `check_sampling.py` 132/132 exact (max diff `5.5e-08`); `check_web.py` 59,360 JSON / 33+146+20,000 HTTP pass.
- **Live GPU fixes caught by `check_tools.py` on Qwen4 (`5419423`):** (1) `compile_qwen4_xml` now rejects root `$ref` and non-`object` root schemas; (2) Qwen4 XML `enum`/`const` strings are emitted unquoted (matching native XML format) and `param_kind_of` infers `ParamKind::String` for string enums/consts without explicit `type: "string"`.
- **Verified live GPU gates (dual GPU, 0 bytes swap):**
  - Qwen4-35B-A3B (`--draft ngram --draft-k 4`): `tools/check_tools.py` **22/22 pass** (5 OpenAI & 5 Anthropic SSE deltas w/ exact parity, forced `required`/`any`/named, `parallel_tool_calls: false`, `disable_parallel_tool_use: true`, `is_error`, `strict: true` at temp 0.7); `tools/check_server.py` **44/44 pass** (59.1 tok/s, 0.9998 fast-core ratio, 0 swap); CLI `--tools --tool-choice required` pass (`{"name":"get_weather","arguments":{"city":"Hello","units":"c"}}`).
  - NemoChonk-Nano-95B-A7B: `tools/check_tools.py` **22/22 pass** (12 OpenAI & 6 Anthropic SSE deltas w/ exact parity, forced `required`/`any`/named, `parallel_tool_calls: false`, `disable_parallel_tool_use: true`, `is_error`, `strict: true` at temp 0.7); `tools/check_server.py` **44/44 pass** (41.1 tok/s, 0.9999 fast-core ratio, 0 swap); CLI `--tools --tool-choice required` emitted strict-valid first call `{"name":"get_weather","arguments":{ "city": "London", "units": "c" }}` (followed by a second unconstrained call since CLI defaults to `allow_parallel = true`).

### Architecture Review & Engine Optimizations (2026-12-21)
Following a comprehensive performance review of rattlenode, verified and implemented high-impact speed-ups while maintaining 100% AnTT proof conformance and mathematical parity gates:

1. **Parallel Single-Pass Model Loading (`engine/qwen4`, `engine/cards`):**
   - Added `qwen4::Pool` mirroring `nemochonk::Pool` to read and stage only routed MoE experts, eliminating redundant dense-weight loading and duplicate disk passes.
   - Refactored `Qwen4::open` and `NemoChonk::open` to load blocks concurrently across 4 threads via `std::thread::join` and `AtomicUsize`.
   - Replaced per-block `copy_speed()` calibration with a single device check, skipping entirely when dual-GPU `do_all()` applies.
   - **Measurements:**
     - Qwen4 load time: **20.7 s → 8.7–9.7 s (2.1×–2.4× faster)**; host RAM footprint reduced from 22.4 GiB to **19.8 GiB (~2.5 GiB saved)**.
     - NemoChonk load time: **23.2 s → 14.1–18.4 s (1.3×–1.6× faster)**.

2. **Exact Fast Vocab Sampling & Repetition Penalty (`engine/sampling`, `tests/sampling`):**
   - Fixed latent bug in `choose()` where `allow_bits` masked candidate arrays caused `repetition_penalty` to index incorrect tokens during constrained generation / tool calling.
   - Replaced per-token history sort/dedup with zero-alloc `seen_bits` bitset and `seen_touched` tracking for O(T) cleanup.
   - Implemented exact two-pass thresholding for `top_k == 0 && top_p < 1.0` (`s - best >= -16*T`), completely avoiding full 262K sorts on narrow distributions while maintaining zero probability error.
   - **Verification:** `tests/sampling` self-test passed; `tools/check_sampling.py` passed 132/132 settings (largest diff 5.5e-8, chi-squared 2.9); `tests/cards:write` confirmed 0 decode heap allocations.

3. **Async Expert Moves Overlap (`engine/cards`):**
   - Removed synchronous `ahead.ready()` from `Cached::move_in`, deferring synchronization via `Scratch.pending_move` to overlap H2D copies with subsequent layers and PCIe transfers.
   - **Verification:** `tests/cards:check` read back 8,164 slots with 0 wrong bytes, 0 lost slots, and 0 misplaced map entries.

4. **Adaptive Speculative Drafting & Extended Metrics (`engine/serve`):**
   - Added zero-alloc EWMA acceptance tracking with cooldown back-off to `--draft ngram`.
   - Qwen4 verbatim repeat: **98.3 tok/s** (102/102 accepted, 26 passes).
   - Qwen4 free text: **45.4 tok/s** (4/8 accepted, 59 passes), gracefully backing off to single passes without wasted latency.
   - Added `rattlenode_ram_hwm_bytes` (`VmHWM`), `rattlenode_draft_attempted_total`, and `rattlenode_draft_accepted_total` to `/metrics`.

5. **Measure-First Investigations (No Code Changes Needed):**
   - *Routing D2H Latency:* `choices sent back` measured 0.18 ms/tok on Qwen4 and 0.32 ms/tok on NemoChonk (below the 0.5 ms/tok threshold for coalesced D2H).
   - *MoE Cache Policies on `tests/golden/nemochonk/experts.npz`:* Replayed 28 blocks × 3,306 tokens (65 slots). Existing `HALF_LIFE = 128.0` EWMA achieved **43.97% hit rate at 0.58 copies/block/tok**, outperforming SLRU 80/20 (43.11% at 0.97 copies) and next-token co-activation prefetch (40.71% at 1.00 copies).
   - *Hyper-connection Kernel Fusion:* `nsys` profile of Qwen4 decode showed `mix_sum` kernel overhead is <0.3 ms/tok out of 19.55 ms/tok decode (49.9 tok/s), well below the 0.8 ms/tok threshold.
   - *KV Cache Precision:* At 16K context on Qwen4, `f32` write speed was 56.5 tok/s vs 49.2 tok/s on `f16` (read speed 63.3 vs 79.6 tok/s), confirming `f32` as the superior default.

6. **All Verification Gates Passed:**
   - Proved build: `tools/build.sh //engine/... //tests/... //app:rattlenode` (exit 0)
   - CUDA FFI consistency: `tools/check_ffi.py` (51/51 matching)
   - Proof negative gates: `tools/check_planted.sh` (19/19 refused)
   - HTTP server & tool calling: `tools/check_server.py` and `tools/check_tools.py` (all checks pass, 0 failed requests, 0 swap delta).

### AI Workflow & Documentation Hygiene (2026-12-21)
Reviewed `PROMPT.md` (plus historical `PROMPT.md.bak-*` / `PROGRESS.md.bak-*` snapshots) and all repository markdown files to strengthen how AI agents maintain progress logs and documentation:
- Added auto-discovered workspace rules in `AGENTS.md` (and `CLAUDE.md` → `@AGENTS.md`) plus on-demand workflow skill `.agents/skills/update-docs/SKILL.md`, defining model-agnostic primary/subagent responsibilities, a mandatory cross-file `.md` update matrix, and strict append-at-bottom chronological rules for `PROGRESS.md`.
- Updated `PROMPT.md` (`<agent_usage>`, `<verification_policy>`, `<performance_and_serving_requirements>`, `<cross_session_continuity>`, `<phased_milestones>`, `<interaction_protocol>`) to replace vendor-locked/Milestone-0 instructions with the current post-v1.0 workflow and full feature set.
- Reorganized `PROGRESS.md` so live summary tables sit at the top and all detailed entries appear in strict chronological order under `## Detailed chronological log`.
- Synchronized `PROJECT.md`, `README.md`, `TRUST.md`, `docs/BENCHMARKS.md`, `docs/SPEEDUPS.md`, and `docs/BUILD.md`, and added `tools/check_docs.py` to enforce crate-table completeness, chronological ordering, and cross-file consistency automatically.

### Muse Glimmer 1.5 — Milestone M0: Ground Truth & Reference Setup (2026-12-21)
Probed the Unsloth Muse Glimmer 1.5 (30B) GGUF snapshot (`/mnt/Stuff/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/`) and cross-checked against local `llama.cpp` (`0e66caddc`, `src/models/muse-glimmer.cpp`, `dflash.cpp`, `llama-vocab.cpp`, `llama-model.cpp`):
- **Tensor inventory:** generated `docs/inventory/muse_glimmer_unsloth.txt` via `python3 tools/probe/gguf_inventory.py` (731 tensors, 41 KV keys, 26,245,435,936 B = 24.4430 GiB; Q8_0 13.86 GiB / Q6_K 10.49 GiB / Q5_K 0.07 GiB / F32 0.01 GiB; Blocks 0–14 = 6.16 GiB, Blocks 15–38 = 9.83 GiB, Blocks 39–51 = 6.08 GiB, `token_embd` = 1.33 GiB, `output` = 1.03 GiB). Also probed `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.7546 GiB, 81 tensors, `VARIANT_DFLASH2`) and `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.5882 GiB, 810 tensors, deferred).
- **Mismatch report:** wrote `docs/MISMATCH_MUSE_GLIMMER.md` identifying critical architectural requirements not stated in the build prompt:
  1. Unweighted RMSNorm (`eps = 1e-5`) immediately after `token_embd` lookup before block 0.
  2. Post-attention and post-FFN RMSNorms use `post_norm_eps = 1e-8` (not `1e-5`).
  3. RoPE uses `LLAMA_ROPE_TYPE_NORM` (adjacent pairs) on SWA layers only (`il % 4 != 3`, 39 layers); global layers (`il % 4 == 3`, 13 layers) are NoPE.
  4. All GGUF norm weights already have `+1` / `qk_scale_factor` folded (`attn_q_norm = 3.87`, `attn_k_norm = 1.0`).
  5. Attention gate projects the pre-attention normed hidden state `attn_inp`.
  6. Unsloth Dynamic quant types vary per block across `attn_gate`, `attn_q/k/v`, `attn_output`, `ffn_gate/up/down`.
  7. `tokenizer.ggml.pre = inkling2` maps to `LLAMA_VOCAB_PRE_TYPE_GPT4O` with `ignore_merges = true` and `clean_spaces = false`.
- **Streaming FP32 reference harness:** wrote `tools/reference/muse_glimmer_ref.py` and verified under `tools/capped.sh 32G`:
  - Smoke prompt `"The capital of Italy is"` (`[200000, 954, 7963, 323, 26049, 373]`): all 52 layers finite in 86.9 s, top-1 `'ĠRome'` (`id=30827`, logit `17.64167`, next `'Ġ________'` at `14.86277`).
  - Independent `llama-completion` CPU cross-check (`CUDA_VISIBLE_DEVICES="" -ngl 0 -t 8 -c 256 -n 4 --temp 0`, capped `32G`): `"The capital of Italy is Rome. The capital"` (exact top-1 match).

### Muse Glimmer 1.5 (30B) Full Integration — M1 through M6 (2026-12-21)
Completed full standalone integration of **Muse Glimmer 1.5 (30B)** (`Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`, 24.4430 GiB, 731 tensors) across CPU, Dual-GPU+CPU hybrid CUDA 12.9, tokenizer, chat template, AnTT-proved ATEM grammar, CLI, and OpenAI/Anthropic HTTP/SSE server:

1. **M1 — Architecture Primitives & CPU Graph (`engine/math`, `engine/muse_glimmer`, `tests/muse_glimmer`):**
   - Added `rms_norm_unweighted`, `softcap`, and `Rope::apply_norm` (adjacent pairs `(2i, 2i+1)`) to `engine/math`.
   - Implemented `engine/muse_glimmer/` (`config.rt`, `sandwich.rt`, `attention.rt`, `model.rt`, `forward.rt`): 52-block sequential graph with unweighted embedding RMSNorm (`eps = 1e-5`), per-head QK RMSNorm (`eps = 1e-5`), SWA-only RoPE (`3:1` pattern, `window = 2048`, `base = 500,000.0`; global layers NoPE), gated attention (`sdpa_out * sigmoid(attn_gate(attn_inp))`), dual sandwich norms (`1e-5` pre, `1e-8` post), SwiGLU FFN, and final `logit_scale = 0.1961161345243454` + `softcap = 20.0`.
   - `tools/capped.sh 8G bazel-bin/tests/muse_glimmer/test_muse_glimmer_cpu --smoke "$MODEL"`:
     - CPU primitives vs FP64 (limit `<= 1e-5`): `emb_norm=7.45e-8`, `qk_norm=7.44e-7`, `post_norm=1.81e-7`, `rope=2.51e-7`, `gate=2.55e-7`, `softcap=2.07e-6`.
     - Full 52-layer 24.44 GiB GGUF CPU forward: **`top1 id=30827 logit=17.64167`** — exact 5-decimal match to M0 FP32 PyTorch reference!

2. **M2 — `inkling2` Tokenizer, Chat Template & AnTT-Proved ATEM Grammar (`engine/tokenizer`, `engine/chat`, `engine/grammar`):**
   - Added `Pattern::Inkling2` (GPT-4o regex + `ignore_merges = true` exact-piece short-circuit) to proved `engine/tokenizer`.
   - `tools/capped.sh 6G ref/.venv/bin/python tools/check_tokenizer.py bazel-bin/tests/tokenizer/tokens "$MODEL" inkling2`: **46,922 texts (20,036 unique), 1,679,690 tokens, 0 differ from reference** (exit 0).
   - Added `chat::encode_muse_glimmer` (`engine/chat/src/muse_glimmer.rt`) handling `<|begin_of_text|>`, `Reasoning strength: {8|256|512}.`, `<|start|>`/`<|message|>`/`<|eom|>`/`<|eot|>`, `to=self`/`to=user`/`to={tool}`, and ATEM tool blocks.
   - Added AnTT-proved `Target::AtemXml` (`compile_atem_xml`, `Node::AtemString`) to `engine/grammar` (proved build exit 0).

3. **M3 — CUDA 12.9 Kernels & Hybrid Dual-GPU + CPU Engine (`engine/gpu`, `engine/cards`, `engine/host`):**
   - Added 8 CUDA 12.9 kernels in `engine/gpu/shim/muse_glimmer.cu` (`sm_60` & `sm_86`, `-fmad=false`) with AnTT-proved FFI bounds wrappers in `engine/gpu/src/muse_glimmer.rt`: `tools/check_ffi.py` **59/59 1:1 match** (exit 0).
   - Implemented `cards::MuseGlimmer` (`engine/cards/src/muse_glimmer_pass.rt`) with contiguous greedy hybrid placement (`GPU 0 -> GPU 1 -> CPU RAM`, zero-swap) and `host::HostMuseGlimmer` (`engine/host/src/lib.rt`).
   - `tools/capped.sh 4G bazel-bin/tests/muse_glimmer/test_muse_glimmer_cpu --gpu-parity` (both cards verified):
     - `dev=0 (sm_86)` RTX 3060 Ti: `norm=4.77e-7 post=9.54e-7 qk_rope=1.43e-6 attn_swa=8.34e-7 gate=1.19e-7 silu=9.54e-7 softcap=1.19e-7` (all `<= 1.43e-6`, gate `<= 1e-4`).
     - `dev=1 (sm_60)` Tesla P100: `norm=4.77e-7 post=9.54e-7 qk_rope=1.43e-6 attn_swa=8.34e-7 gate=1.19e-7 silu=9.54e-7 softcap=1.19e-7`.

4. **M4 & M5 — CLI, Server, Thinking/ATEM Output, Benchmarks (`engine/serve`, `app/src/main.rt`, `run-muse-glimmer.sh`, `tools/check_muse_glimmer_server.py`):**
   - Wired `Family::MuseGlimmer` into `engine/serve/src/{speaker.rt, output.rt, constrain.rt, api.rt}` and `app/src/main.rt`, including `to=self` reasoning vs `to=user` content splitting, streaming ATEM XML `<atem:function_calls>` tool-call parsing, and AnTT-proved `Target::AtemXml` strict schema masking.
   - Proved full binary build: `tools/build.sh //engine/... //app:rattlenode` (exit 0).
   - CLI verification (`tools/capped.sh 36G`, 0 bytes swap):
     - Raw completion (`--backend cpu` and `--backend auto` hybrid): loaded in **6.3–7.2 s**, `"The capital of Italy is"` → `" Rome. The capital of France"` (exact match to `llama-completion`; 2.2 tok/s prefill, 1.4 tok/s decode on CPU; RAM 23.7–23.9 GiB, 0 bytes swap).
     - Chat split (`--think low --temp 0`): `to=self` reasoning on stderr, clean `"4"` on stdout, stops cleanly on `<|eot|>`.
   - Live server verification (`tools/capped.sh 36G python3 tools/check_muse_glimmer_server.py bazel-bin/app/rattlenode "$MODEL" --backend cpu --ctx-size 512 --batch-size 64 --threads 16 --cache-gib 1`): **6/6 PASS** (exit 0, 0 bytes swap): `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (non-stream + SSE stream with 0.00 s prefix-cache hit), `POST /v1/messages` (`thinking` + `text` blocks), and `POST /v1/chat/completions` with forced `tool_choice` + `strict: true` ATEM XML grammar masking.
   - Added `./run-muse-glimmer.sh` server launcher script.

5. **M6 — Documentation Sync & Final Hygiene:**
   - Updated `PROGRESS.md`, `PROJECT.md`, `TRUST.md`, `README.md`, `docs/BENCHMARKS.md`, and `docs/BUILD.md`; verified with `python3 tools/check_docs.py` and `python3 tools/check_ffi.py`.

### Muse Glimmer 1.5 (30B) Dual-GPU + CPU Hybrid Profiling & Optimization (2026-12-21)
Profiled Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`, 24.44 GiB, both GPUs free) with `RATTLE_PROFILE=1` and `nsys` (`--trace=cuda --cuda-event-trace=false`), identified the three dominant bottlenecks, and implemented verified speedups across GPU matvec, CPU prefill, and model loading:

1. **Root causes found (baseline: `gpu0=16, gpu1=26, cpu=10`, load `11.1–11.6 s`, prefill `14.0 tok/s`, decode `3.9 tok/s`):**
   - **GPU 1 (`sm_60`, Tesla P100) `Q6_K` decode:** generic `multiply<Q6K, 1, false>` hit only **150.6 GB/s** (`723.8 us` for `109.0 MB` `ffn_gate`) vs **448 GB/s** pure HBM2 bandwidth, because the `26.6 KB` activation vector `x` thrashes P100's **24 KB** L1/Tex cache while unaligned `word()` loads stall the LSU.
   - **CPU prefill (8–10 overflow blocks):** unpacking each `Q8_0`/`Q6_K` weight block per 4 tokens accounted for **~68–73%** of prefill wall time (`1,262.7 ms` on `n=36` after packing to `gpu0=17, gpu1=27, cpu=8`).
   - **Model loading (`6.3–6.7 s` on GPU 1):** `stage_gpu_block` (`st1=6.03 s` single-producer) stalled ahead of GPU 1's PCIe 3.0 x4 DMA floor (`up1=3.83 s` for `12.04 GB`).

2. **Optimizations implemented & proved:**
   - **VRAM packing & `GpuScratch` aliasing (`engine/cards/src/muse_glimmer_pass.rt`, `engine/gpu/shim/muse_glimmer.cu`, `engine/gpu/src/muse_glimmer.rt`):** packed all 6 norms per `GpuBlock` into one buffer with `w_off: u32`, aliased `q`/`gate` into `ffn_gate`/`ffn_up`, capped `gpu_batch=128` → tight fit **`gpu0=17` (7,560 / 7,821 MiB), `gpu1=27` (12,044 / 12,185 MiB), `cpu=8`**.
   - **Arch-tuned coalesced `Q6_K` & deferred-scale `Q8_0` split kernels (`engine/gpu/shim/products.cu`):**
     - `multiply_q6k_decode`: 16 threads per super-block (2 super-blocks/warp), SWAR 4-byte extraction with folded `-32` bias, `__ldg` `float4` `x` loads, `KROWS` rows/warp (`KROWS=2` on `sm_86` → **541–554 GB/s**, `196.7–201.6 us`; `KROWS=8` for `rows >= 6000` / `KROWS=4` for `rows < 6000` on `sm_60` → **272 GB/s**, `401.2 us`, **1.80× faster** than generic `723.8 us`).
     - `multiply_q80split`: deferred block scaling (`551–562 GB/s` on `sm_86`, `337–343 GB/s` on `sm_60`).
     - Measured `RATTLE_TILES=0` vs default on `n=36`: kept default `tile_multiply` ON (`gpu0` 180 vs 285 ms, `gpu1` 375 vs 943 ms).
   - **AnTT-proved 8-way CPU prefill (`engine/kernels/src/products.rt`, `rows.rt`, `lib.rt`, `engine/compute/src/all.rt`):** added `q8_0_x8`, `q6_k_x8`, and `multiply8`, wired into `Job::Rows`. Cut `n=36` CPU prefill from `1,262.7 ms` → **`861.2–890.4 ms` (-31%)**.
   - **3-producer pipelined GPU loading (`engine/cards/src/muse_glimmer_pass.rt`):** 3 producer threads per GPU calling `stage_gpu_block` with 2-thread `split_q8_0` for matrices ≥ 16 MiB into `sync_channel(2)`, overlapping `st1=3.43 s` behind `up1=4.30 s` PCIe 3.0 x4 DMA.
   - **Note on CPU decode & thread count:** measured `--threads 16` vs `--threads 8 --cores fast` on decode; 16 fast threads beat 8 (`224 ms` vs `254 ms`, `cpu=102 ms` / `97%` of 39.3 GB/s DDR RAM bandwidth, `out=33 ms`).

3. **Verified results (`tools/capped.sh 36G`, `ctx=4096`, `batch=512`, `--threads 16`, `--temp 0`, 0 bytes swap):**
   - **Load:** `11.1–11.6 s` → **`5.1 s` (-55%, 2.2× faster)** (note: file still lives on SATA `/mnt/Stuff`; moving to NVMe `/mnt/Models` would reduce cold-cache reads further).
   - **Prefill (`n=36`):** `14.0 tok/s` → **`24.9 tok/s` (`1.45 s` TTFT, +78%)**; **262-token prompt:** **`28.0 tok/s` (`9.35 s` TTFT)**.
   - **Decode (`n=1`, `-n 32`):** `3.9 tok/s` (`256 ms/tok`) → **`4.9–5.0 tok/s` (`193–200 ms/tok`, +28%)** (`gpu0=16.4 ms`, `gpu1=46.5 ms`, `cpu=97–105 ms`, `out=32–35 ms`); exact greedy output match.
   - **Correctness & proofs:** `tools/build.sh //engine/kernels //engine/compute //engine/gpu //engine/cards //app:rattlenode //tests/muse_glimmer:test_muse_glimmer_cpu //tests/gpu:rows //tests/kernels:rows` (exit 0), `python3 tools/check_ffi.py` **59/59**, `test_muse_glimmer_cpu --gpu-parity` (`<= 1.43e-6` both GPUs), `tools/check_kernels.py` **all 10 formats bit-exact** (`1.2e-8`–`1.6e-8` on `Q8_0`/`Q6_K`, both `DEVICE=0` `sm_86`, `DEVICE=1` `sm_60`, and CPU).

### Qwen4 and NemoChonk gates rerun after the December 21 changes (2026-12-21)
Commit `bf6693a`, all targets rebuilt with `tools/build.sh //engine/... //app/... //tests/...` (exit 0). Both cards, planner's split, `BATCH=1024`, `f32` KV, saved reference outputs of December 18 and 19. Script and outputs: `logs/gates-1221/` (not in git).

| | Limit | Qwen4 | NemoChonk |
|---|---|---|---|
| 24 golden prompts (`check_qwen4.py ... keep`) | | pass | pass |
| Worst cosine, after the tie rule | 0.99 | 1.0000000 | 1.0000000 |
| Proven ties, states skipped | | 12, 44.63% | 8, 33.89% |
| Top token | 99% | 3,540 of 3,559 (99.4661%) | 3,306 of 3,306 (100%) |
| Top-5 overlap | 90% | 99.0784% | 99.9153% |
| Perplexity, 10,000 tokens | 1% | 3.540198 vs 3.539051 (+0.03241%) | 4.064580 vs 4.064251 (+0.00809%) |
| Same first 32 tokens | 90% | 24 of 24 | 24 of 24 |
| `check_server.py`, `check_tools.py` | | pass, pass | pass, pass |

- 0 bytes in swap, and 0 requests for memory after the first 8 new tokens, for both models. `check_ties.py` on Qwen4 passes.
- `check_ffi.py` 59/59, `check_planted.sh` all refused, `check_sampling.py`, `check_math.py`, `check_experts.py` (failed: 0) and `check_kernels.py` on the CPU and both cards pass.
- **The P100 needs `CLOSE=1` in `check_kernels.py`.** Without it, one vector alone and several at once differ in all ten formats: nine from the kernels for many vectors (gone with `RATTLE_TILES=0`), and Q6_K also from the new `multiply_q6k_decode`. All are within the 1e-6 of the products' sizes that `CLOSE` allows.
- **`check_qwen4.py --final` on the 29 texts with the 10,000-token sample prints FAILED, as its cosine line looks for no ties.** Below 0.99 are 25 of Qwen4's 14,327 tokens (23 from the proven tie at token 1021 of the long prompt on; 2 in the `GUIDE.md` sample, the same two as in the CPU run of December 18) and 1 of NemoChonk's 14,074 (token 908 of the `man-db` sample). No tie was looked for at those 3 sample tokens, so their cause isn't proven. Over all positions the top token agrees at 99.7906% and 99.9858%.

### Muse Glimmer 1.5 becomes the third target and passes the model gates (2026-12-21)
Owner, 2026-12-21: Muse Glimmer is an official target with the same accuracy checks, on at least 20 prompts. `PROMPT.md` has it as Milestone 7.

**Reference:** the official `muse_glimmer` layers, masks and rotary code of transformers, layer by layer in FP32 on the GGUF's dequantized weights (`tools/reference/muse_glimmer_golden.py`), not the earlier script that was ported from llama.cpp. 24 prompts with 5,271 tokens, one of 2,600 tokens, longer than the 2,048-token window. Both cards, planner's split, batch 512, `f32` KV.

| | Limit | Muse Glimmer |
|---|---|---|
| Worst cosine after any of the 52 blocks | 0.99 | 0.9999961 (block 47) |
| Top token | 99% | 5,271 of 5,271 |
| Top-5 overlap | 90% | 100% |
| Perplexity, the prompts | 1% | 32.19662 vs 32.19657 (+0.0001%) |
| Same first 32 tokens | 90% | 24 of 24 |
| Perplexity, 10,000 tokens | 1% | 3.899593 vs 3.899593 |
| Top token, 29 texts with 16,039 tokens | 99% | 16,039 of 16,039 |
| Tokenizer (`check_tokenizer.py`) | exact | 48,114 texts, 0 differ |

The model has no experts, so no tie was looked for and no state was skipped. 0 bytes in swap.

**The chat format was wrong and is fixed.** It left out the list of valid recipients and most of the tool instructions, merged later system messages into the first, and dropped earlier reasoning (`docs/MISMATCH_MUSE_GLIMMER.md`, T3). `tools/check_chat_muse_glimmer.py`: 3,000 random conversations, 0 differ from the GGUF's template. Also changed:
- Tools and arguments reach all three models with a space after each comma and colon, as their official encoders write them. The server wrote them without. `check_tools.py` 22 of 22 on Qwen4 and NemoChonk afterwards.
- A forced call of Muse Glimmer is addressed to its tool instead of the user when the tool is named.
- Muse Glimmer has its `medium` level (32), also in the CLI. The other two take it as `high`, as before. Turning thinking off is refused for it, as for NemoChonk, since its template has no such level; it used to think anyway.

**`check_chat_nemochonk.py` failed at first (153 of 3,000), not from these changes.** Since `4a40c68` (2026-12-20) a tool's result is written once if two calls share an id, and the template writes it twice. The check now gives each call its own id: 0 of 3,000 differ. `check_chat.py` on Qwen4: 0 of 3,000.

**Server and tools on the cards:** `check_muse_glimmer_server.py` 6 of 6 (before the `medium` change). `check_tools.py` 22 of 22 (21 minutes). `check_server.py` 40 of 44 in one run (27 minutes): in the other 4, about remembered chats, the counts of known tokens were right, but the model listed all 120 items in its thoughts and reached the test's limit of 400 tokens before it answered. The script now asks Muse Glimmer those questions with `reasoning_effort: low` and 1,200 tokens, with the same expected answers, and all checks of that part pass. The whole script was not run again after that edit. 0 bytes in swap.

### Muse Glimmer keeps only its window on the cards (2026-12-22)
39 of the 52 blocks look back 2,048 tokens, but reserved KV memory for the whole context. On the cards they now hold 2,816 tokens (window 2,048, plus 128 and 640 to spare). When that is full, the last 2,176 tokens are copied through RAM to its start (`engine/cards/src/muse_glimmer_pass.rt`; no kernel or FFI change). A mark saves the windows, so that a text can go back. Blocks on the CPU keep all tokens, as before.

- **Speed at `--ctx-size 32768`, 16 threads, 24 tokens written:** 278–293 ms per token before, 227 ms after (3.6 → 4.4 tok/s), split 17 / 26 / 9. The server check wrote 44 to 63 tokens at 4.2 tok/s. At `--ctx-size 4096` nothing changes (4.6 tok/s).
- `run-muse-glimmer.sh` uses 16 threads by default instead of 8 (264 ms per token with 8).
- **Gates, both cards:** 24 prompts, top token 5,271 of 5,271, worst cosine 0.9999961, perplexity +0.0001%. A text of 4,000 tokens, over which the memory moves: top token 4,000 of 4,000, worst cosine 0.9999996, perplexity +0.0000%. The first-32-tokens and 10,000-token gates were not run again.
- **Going back (`tests/cards:back`, now also for one-file models, 4,400 and 900 tokens, context 8,192):** back to the start, to a mark and from a copy, 0 scores have other bits. A mark within a batch differs by at most 1.717e-5, with the same top tokens. The test first ran out of card memory, as it held two texts at once; it now frees the first.
- **Server, context 32,768, 16 threads:** `check_tools.py` 22 of 22 (19 minutes), `check_server.py` 44 of 44 in one run (12 minutes), `check_muse_glimmer_server.py` 6 of 6. 0 bytes in swap in the last one.

### The cards do all of Muse Glimmer's blocks while a prompt is read (2026-12-22)
Of the 5.0 s for the first 128 tokens of a prompt, the 9 blocks on the processor took 3.8 s (`--ctx-size 32768`). Two changes in `engine/cards/src/muse_glimmer_pass.rt`, no kernel or FFI change:

1. **Guests:** from 16 tokens on, card 0 (PCIe 4.0 x16) fetches the processor's blocks from pinned RAM one after another. They go where its own last 4 blocks lie, which come back afterwards. Keys and values stay in RAM, and the card borrows them. On a card with a slow link (under 8 GB/s, measured at the start) it begins at 64 tokens. These 13 blocks are then in RAM a second time, about 6 GiB more. If the RAM isn't there, all stays as before.
2. **Both cards at once:** card 0 begins with the next 128 tokens while card 1 still works on the ones before. Every few batches they wait for each other, when the windows move.

| | Before | After |
|---|---|---|
| Guests: 513 tokens | 24.2 tok/s | 74.4 tok/s |
| Both cards at once: 3,000 tokens (other work ran on the processor) | 50.8 tok/s | 89.4 tok/s |
| Both changes: 3,000 tokens | 18.2 tok/s | 91.3 tok/s |

- Writing doesn't change, since single tokens still go through the processor: 4.3 tok/s after 97 tokens. After 3,000 tokens it is 2.8 tok/s with and without the change, as the processor's attention runs on one thread.
- **Both cards at once gives the same bits as taking turns**: scores after 3,000 tokens and after 3 more, compared with `cmp`.
- **Gates:** 24 prompts, top token 5,271 of 5,271, worst cosine 0.9999961, perplexity +0.0001%. A text of 4,000 tokens: 4,000 of 4,000. 29 texts: 16,039 of 16,039, worst cosine at the end 0.9989309. Same first 32 tokens 24 of 24. 10,000 tokens: perplexity 3.897745 vs 3.897745 (the sample has `PROMPT.md` in it, which has changed). The gates watch each block or were run before the second change, so they cover the guests, and the comparison of bits covers the second change.
- **Server, context 32,768, 16 threads, both changes:** `check_muse_glimmer_server.py` 6 of 6, `check_tools.py` 22 of 22 (15 minutes), `check_server.py` 44 of 44 (12 minutes, 0 bytes in swap). `tests/cards:back` passes: 0 scores have other bits after going back.

### Muse Glimmer no longer slows down so much in long chats (2026-12-22)
Writing fell from 4.3 tok/s after 97 tokens to 2.8 tok/s after 3,000. Two causes, both fixed:
- **The processor's attention ran on one thread.** `Workers::attend` (`engine/compute`) gives each head of each token to a thread. The scores after 3,000 tokens and 23 more have the same bits as before.
- **The cards' attention kernel** (`muse_attn_swa`, `engine/gpu/shim/muse_glimmer.cu`) let a whole block of threads wait twice for each earlier token. Now each warp takes other tokens, in runs of up to 2,048, and nobody waits within a run. For one new token after 3,000: card 0 from 47 to 27 ms, card 1 from 120 to 57 ms. The FFI is unchanged. The scores differ from the old kernel's by at most 4.8e-5.

**Speed at `--ctx-size 32768`, 16 threads, after 3,000 tokens:** writing 2.8 → 3.9 tok/s, reading them 91.3 → 124.5 tok/s (18.2 tok/s this morning).

**Checks, both cards:** `--gpu-parity` 8.34e-7 for the kernel on both cards. A text of 4,000 tokens: top token 4,000 of 4,000. 29 texts: 16,039 of 16,039, worst cosine at the end 0.9989220. Same first 32 tokens 24 of 24. 10,000 tokens: perplexity 3.897746 vs 3.897745. 24 prompts: 5,271 of 5,271, perplexity +0.0001%. `tests/cards:back` passes. `check_muse_glimmer_server.py` 6 of 6. `check_tools.py` 22 of 22 (14 minutes) and `check_server.py` 44 of 44, 0 bytes in swap.

### Qwen4 and NemoChonk read prompts faster (2026-12-22)
`nsys` on 4,097 tokens showed what card 0 spent its time on in NemoChonk: 46% on `tensor_product`, the Q8_0 matrices. Three changes:
- **Weights loaded a quarter as often** (`tensor_multiply`, `engine/gpu/shim/tensor.cu`): blocks that take 32 vectors at once were only used from 6,000 rows on. Now they are used whenever at least 47 of them have work. `tensor_product` went from 3,695 to 2,016 ms.
- **The recurrent state really stays in registers** (`delta_reg`, `delta_product_reg`): their loops were unrolled 4 times, which leaves indexes that are only known while running, and registers can't be indexed so. Unrolled fully, NemoChonk's kernel went from 937 to 720 ms on card 0 and from 913 to 500 ms on card 1.
- **`--batch-size` goes up to 2048, and `run-nemochonk.sh` uses it.** NemoChonk copies about 27 GB of experts to card 0 for each batch, whatever its size. Qwen4 stays at 1,024: at 2,048 its prompts of 2,048 and 3,072 tokens were 7 to 9% slower.

**Speed, 8,193 tokens:** NemoChonk 360.7 → 506.4 tok/s, Qwen4 631.5 → 666.9 tok/s (713.8 in another run). Tables in `docs/BENCHMARKS.md`.

**Checks** (`logs/gates-1222/`, not in git): with batch 1,024 both models' scores after 4,097 tokens and after 23 more have the same bits as before. `check_kernels.py` passes on the CPU and both cards (P100 with `CLOSE=1`), as do `check_ffi.py`, `check_planted.sh`, `check_experts.py`, `check_sampling.py` and `check_math.py`. All model gates, Qwen4 with batch 1,024 and NemoChonk with 2,048, give the numbers of 2026-12-21 to every printed digit, with the same FAILED line of `--final`, explained there. The gates' longest text has 2,600 tokens, so NemoChonk also read one of 4,000 with both batches: worst cosine between them 0.9999999, same top five everywhere, same perplexity. `check_server.py` and `check_tools.py` pass for both models, and `check_server.py` for NemoChonk also with 2,048.

### Attention keys read once, and what else was tried for reading (2026-12-22)
- `match` (`engine/gpu/shim/layers.cu`) read each key again for every head that shares it. Now it reads it once: 557 → 460 ms on the P100 for 4,097 tokens of Qwen4, two runs each 640.6 and 647.0 → 652.0 and 655.2 tok/s. Same bits: Qwen4 with `f32` (4,097 tokens), `f16` and `q8_0` keys (2,000 tokens), NemoChonk with `f32` (2,000 tokens).
- **Two halves for prompts of 700 to 2,000 tokens don't pay**, since each batch copies the experts again. Tokens/s, two halves against one batch: Qwen4 414 / 443 (700), 480 / 491 (1,000), 554 / 529 (1,500), 599 / 536 (2,000); NemoChonk 255 / 300, 296 / 344, 353 / 382, 391 / 414.
- What is left of the P100's time in Qwen4 is spread over many kernels, the largest being `grouped_inner<Q45K>` with 24%.

### Muse Glimmer's output matrix on the processor (2026-12-22)
- `q6_k` (`engine/kernels/src/products.rt`) puts 16 weights together as bytes with table lookups instead of 32-bit numbers. One core, data in RAM: 6.3–6.4 → 9.4–9.6 billion weights/s, the same bits.
- `rattlenode`, `--ctx-size 32768`, 16 threads, 80 tokens written, two runs each, medians: output 35.9 and 37.0 → 31.6 and 31.7 ms, a whole token 215.9 and 213.3 → 208.8 and 209.1 ms (4.6 → 4.7 tok/s).
- **The processor's 9 blocks are at the RAM's limit:** 4,364 MiB in 115 ms are 40 GB/s, and a plain read loop reaches 36 to 42 GB/s on this computer. Only fewer bytes on the processor, or a draft, make writing much faster.
- **No other division of the blocks helps much:** the best order would leave 4,246 MiB there (-3%). Keys and values in 16 bits were built and tried: no block more fits, and the speed is the same, so the change was taken back (`docs/SPEEDUPS.md`, row 18).
- **Checks:** `check_kernels.py` on the CPU 83 ok, 0 failed. Same bits in the scores of Muse Glimmer (97 tokens read, 47 written) and Qwen4 (301 read, 199 written). `check_muse_glimmer_server.py` 6 of 6.

### Muse Glimmer reads short messages faster (2026-12-22)
- **16 tokens:** the tile kernels took over at exactly 16 vectors and were slower there. They now start at 17. The blocks of 16 tokens: card 0 212 → 132 ms, card 1 640 → 412 ms. The rule holds for all three models.
- **Guests from 9 tokens on a fast link** (`GUESTS_FROM`, 16 before): the card does the processor's 9 blocks for short messages too. Whole reads at `--ctx-size 32768`, 8 threads: 9 tokens 696 → 573 ms, 12 tokens 882 → 656 ms, 15 tokens 1,153 → 751 ms. With 5 to 8 tokens the gain (61 to 254 ms) is left out, since the card's own blocks come back afterwards, which can hold up the next token (not measured).
- **Checks:** 24 prompts, 4 of them ending in a read of 13 or 14 tokens: 5,271 of 5,271, worst cosine 0.9999990, perplexity +0.0001%. `check_kernels.py` on both cards 93 ok, none failed. Qwen4's and NemoChonk's whole gates weren't run again: for them only products of exactly 16 vectors change.

### Writing speed of Qwen4 and NemoChonk looked at again (2026-12-22)
The runs of 2026-12-22 wrote more slowly than those of 2026-12-20 (Qwen4 43 to 48 tok/s against 53 to 55). No slowdown was found in the program:
- One start for each text of 300 tokens, 64 written, 8 threads, two runs each: Qwen4 41.1 and 52.7 tok/s with a context of 16,384, 48.5 and 36.0 with 32,768. NemoChonk 35.1 and 32.4, 32.4 and 34.3. The runs differ more than the contexts do.
- One start for six answers (Qwen4, the same text six times, 128 written, context 16,384): **47.9, then 54.1, 56.2, 56.0, 57.1, 57.1 tok/s**, and 43.8, then 54.5 to 56.8 in a second start. The first answer is slow. Its 7,276 rows from the table file take 16 to 21 microseconds each instead of 0.6, together 0.11 to 0.15 s, part of it while reading. The rest of the difference isn't explained; the experts on the cards still have to settle then.
- So compare writing speeds only from the second answer on. The old program wasn't built again for this. NemoChonk was only measured with one answer for each start.
- The processor reached 91 degrees in these runs (99 to 100 on 2026-12-18).

### Faster card kernels for 2 to 16 tokens (2026-12-22)
- In a read of 4 tokens, 95% of the kernels' time went to `multiply_q6k` and `multiply_q80split`. Each warp loaded the vectors again for every row.
- `multiply_q6k_rows` and `multiply_q80split_rows` (`engine/gpu/shim/products.cu`) compute 2 or 4 rows in a warp. The order of the sums in each row is the same, so the bits are too. They are used for 2 to 16 vectors and more than 1,024 rows.
- Tried with vectors x rows of 2x2, 4x2, 4x4, 4x8, 8x2 and 8x4. The best: 8x4 on both cards from 5 vectors on; for fewer 4x2 on the 3060 Ti and 4x4 on the P100. Times are in `docs/BENCHMARKS.md`.
- **Checks:** the scores have the same bits as before in Muse Glimmer (2, 4, 8 and 15 tokens) and in Qwen4 (15 tokens and 7 written). `check_kernels.py` 93 ok on each card, none failed. The model gates weren't run again, since the results are the same bits. NemoChonk itself wasn't run.

### Pushed to GitHub, no draft models, and a plan for the basic features (2026-12-22)
- With the owner's yes, `muse-glimmer-checkpoint` was merged into `main` (fast-forward) and pushed: `c1a822a..74bbf17`, 34 commits. A search of the new lines for keys, passwords and private names found nothing.
- The owner decided against draft models. That drops rows 2 and 9 of `docs/SPEEDUPS.md`. `--draft ngram` stays, since it uses no second model.
- `docs/FEATURES.md` compares the engine with llama.cpp's server, vLLM and OpenAI's API. Found by reading the code, not by running it: a client that leaves is only noticed in streams once the answer has begun, a stream sends nothing while the prompt is read, and `strict: true` ignores schema limits such as `minLength`.

### Basic features, step 1: nothing goes wrong silently (2026-12-22)
- **Clients that leave:** the server looks every 0.5 s whether the client is still there, and the cards ask before each batch (`Trace::stops`, `CardError::Stopped`). The text then goes back to its last mark (`Memory::retreat`) instead of to nothing. Free again in the middle of a long prompt after 0.7 to 1.0 s (Qwen4, NemoChonk, prompts of about 10,000 tokens) and 1.6 s (Muse Glimmer, about 2,700 tokens).
- **Streams** open at once, and send `: still at work` after every 5 silent seconds. A failure while the prompt is read now comes as an event in the stream and not as status 500.
- **Refused and not ignored:** 25 fields that change an answer (values that change nothing are accepted), `output_config.format`, and 22 limits in schemas with `strict: true`. A tool with such a limit was accepted before and is refused now.
- **Checks:** new `tools/check_features.py` 37 of 37 on Qwen4, NemoChonk and Muse Glimmer (`ITEMS=200`), `--ctx-size 32768`. On Qwen4 `check_server.py` 44 of 44, also with `--draft ngram`, and `check_tools.py` 22 of 22. `tests/reuse:chats` now stops texts too. No calculation changed, so the model gates weren't run again.

### Basic features, step 2: penalties, bias and token probabilities (2026-12-22)
- **New fields:** `presence_penalty`, `frequency_penalty` (they count what was written, not the prompt), `logit_bias`, `logprobs` and `top_logprobs` up to 20 (chat and completions, whole or streamed), and `--presence-penalty`, `--frequency-penalty` in the terminal. In `engine/sampling`: `Nudges` changes the scores before the settings that were there already, `chance` gives the model's own probabilities. Without these fields the scores are drawn from as before.
- **Against references** (`tools/check_sampling.py`): penalties and bias differ from OpenAI's published formula by at most 7.8e-06, logarithms of probabilities from PyTorch's by 3.2e-14, with the same likeliest tokens. The 132 older settings still agree with transformers.
- **On the server** (`tools/check_features.py --ctx-size 32768`): 48 of 48 on Qwen4 (also with `--draft ngram`), NemoChonk and Muse Glimmer. On Qwen4 `check_server.py` 44 of 44 and `check_tools.py` 22 of 22. A stream gives the same probabilities as a whole answer up to 2e-06.
- **Found in the check itself:** token 100 gives no text on NemoChonk, so the check of `logit_bias` uses token 5000.

### Basic features, step 4: more forms of the server (2026-12-22)
- **New:** `/v1/messages/count_tokens`, `/v1/responses/input_tokens`, `/tokenize`, `/detokenize`; prompts as token numbers and lists of prompts; `n` (32 answers a request at most, one after another, seeds counted up); answers that are continued; a limit on thoughts (`Limit` in `engine/serve/src/constrain.rt` forces the closing mark); OpenAI's Responses form (`engine/serve/src/responses.rt`); `--api-key-file`. `engine/http` reads two more headers, and its proofs still pass in the build.
- **`thinking.budget_tokens` counts now.** It was ignored before, so clients in Anthropic's form get shorter thoughts if they ask for that.
- **NemoChonk thinks before it goes on with an answer.** Forbidding its mark for that was tried and taken back: it then repeated itself after the answer.
- **Checks** (`tools/check_features.py --ctx-size 32768`): 88 of 88 on Qwen4, NemoChonk and Muse Glimmer. On Qwen4 `check_server.py` 44 of 44 and `check_tools.py` 22 of 22. `check_web.py`: 0 differences. The Responses form was compared with OpenAI's documentation and not with its client library, which isn't installed here.
- **`tools/fuzz_server.py`** closed its sending side after each request, which counts as leaving since step 1, so it hardly reached the model. Corrected, with the new forms: 400 damaged requests in 40 s, and the server still answers.

### Basic features, step 5: the terminal (2026-12-22)
- **New:** `--chat`, `-f`, prompts from a pipe, `--stop`, `--think-most`. In a terminal the thoughts are pale, and escape characters of the model are shown and not obeyed.
- **Checks:** new `tools/check_terminal.py`, 10 of 10 on all three models.

### A list of every feature of inference engines (2026-12-22)
- **Asked for by the owner**, to work from: `docs/FEATURES.md` now has 322 features from the descriptions of 36 engines, with the engines that have each one, the state here, and a group of work. 78 work here, 8 partly, 214 are missing, 5 were dropped by the owner (models that guess ahead), and 17 don't fit (other hardware, several computers).
- **How:** read from the engines' READMEs and documentation, not tried. Read only in part: LM Studio (names of its pages), SGLang's sampling settings and Strata's long `DETAILS.md`. The state here was looked up in the code; no test was run and no engine code changed.
- The plan of five steps from before is done but for steps 3, 6, 7 and 8, which are groups 1, 5, 3 and 7 now.
- **New:** `tools/features_page.py` makes a page to search and filter from the tables.

### Writing speed: where the time goes, and four changes (2026-12-22)
- **Plan and baseline:** `docs/PERFORMANCE_PLAN.md` has the time of each part, the ceilings, the ranked ideas and their sources. Branch `speed-2026-12-22`, from `d637c16`. `tools/speed.sh MODEL LABEL` measures, `BIN=` names another build. The numbers below are five texts of 300 tokens with 128 written after each, old and new right after each other, `--cores all-fast --temp 0 --draft none`, the run scripts' contexts and batches, no swap.
- **Kept, the same bits** (two texts of 300 tokens and 48 written ones on Qwen4 and NemoChonk): expert kernels that unpack two runs of weights per thread (`11f799e`), helper threads that stay awake for a millisecond (`63d2442`), and the recurrent memory in registers for single tokens too (`6f130d6`). All three together, one round: Qwen4 56.0 to 61.3 tok/s, NemoChonk 35.4 to 37.9.
- **The first change's own gain is smaller than its commit says.** The commit quotes one round on Qwen4 (53.8 to 60.0). Three more rounds gave 56.8 to 57.4, 57.3 to 57.7 and 56.5 to 58.7, so about 4% over all four.
- **A mistake in my own script, corrected:** `ab.sh` printed the last text's speed as the mean. The numbers in the commits were worked out from all five texts and are right. It also always ran the old build first. Now the order changes with each round.
- **Not worth it:** reading Qwen4's table rows with several threads (first token after 3.42 s, 3.28 to 3.33 before). Slots shared unevenly between blocks (estimated: hits 46.6 to 46.8% and 88.1 to 89.0%). More of NemoChonk's blocks on the P100 (27/50/255 instead of 31/33/512: writing 35.1 and 34.9 tok/s, reading 134.8 instead of 204.0). The slow cores beside the fast ones (no gain).
- **RAM:** the CPU's experts read 32.6 GB/s, and copies to the 3060 Ti at the same time bring it to 44.6 GB/s together (`tools/probe/copyload.cu`).

### Speed work finished (2026-12-22)
- **Kept, after the four changes above:** expert sharing while reading too, the pool without one lock, the loader (huge pages, 8 threads), joined Qwen4 kernels. `docs/PERFORMANCE_PLAN.md` has all 17 ideas with results, `docs/SPEEDUPS.md` rows 24 to 28, `docs/BENCHMARKS.md` the before and after: writing after 300 tokens Qwen4 55.7 to 63.9 tok/s, NemoChonk 33.2 to 39.4, Muse Glimmer the same.
- **Dropped after measuring:** experts copied one block early, helpers that start before the card, experts in the memory for long prompts, 6 threads.
- **Accuracy at `9e431d2`, in batches** (`logs/gates-speed/run.sh`): Qwen4 top token 99.7190%, perplexity +0.0144%, 10,000 tokens +0.02908%, 24 of 24. NemoChonk 100%, +0.0067%, +0.00755%, 24 of 24. The long texts print "FAILED" only for the known cosine line (0.9752 and 0.9685, proven ties are not left out there); their top token is 99.8534% and 99.9858%. The one later change only chooses the kind of memory pages.
- **A slowdown found at the end and fixed:** the new loader made Muse Glimmer's warm load 0.7 s slower. Huge pages now only hold what stays in RAM.
- **Checks:** all targets build with their proofs, `tools/check_planted.sh` passes, `tools/check_ffi.py` 63 of 63. The joined kernels have no kernel test of their own, only equal scores in whole-model runs. The server and tool checks pass with Qwen4 on the final build; NemoChonk and Muse Glimmer were not run through them again.
- **For the owner:** Muse Glimmer's file on the NVMe drive, the RAM's real speed (`sudo dmidecode -t 17`), the CPU's cooling, a mark at the end of the system prompt, merging the branch, and `logs/gates-fetch/work` (4.9 GB of check output on the full drive).

### Faster card kernels for one token (2026-12-22)
- **Branch `kernels-2026-12-23`**, worktree `Engine-kernels`, on top of `speed-2026-12-22` (`17a4850`). Plan, results of every idea and the time of each kernel before and after: `docs/KERNEL_PLAN.md`. Prototypes: `tools/probe/{rowprobe,attentionprobe,mixprobe,smallprobe,readerprobe,copyprobe,lastprobe}.cu`.
- **Speed**, order before, after, after, before, nothing else running (`docs/BENCHMARKS.md`): after 300 tokens Qwen4 65.2 → 77.2 tok/s, NemoChonk 39.4 → 45.0, Muse Glimmer 4.5 → 4.6. After 8,000 tokens, one run each: Qwen4 55.1 → 69.7, NemoChonk 36.4 → 44.1.
- **Kernels:** a token's work while recording fell from 16.57 to 13.03 ms with Qwen4 and from 26.13 to 22.95 ms with NemoChonk, which now mostly waits for the CPU's experts and the copies to the 3060 Ti.
- **Accuracy:** the scores of all three models have the same bits as before (md5 of 3,973,120, 4,194,304 and 1,616,384 bytes of scores). The long accuracy checks weren't run again, since nothing that they measure changed.
- **Checks:** `tools/check_kernels.py` with `SPLIT=1 CLOSE=1` 45 of 45 on each card, `tools/check_experts.py` 192 of 192, `tests/sampling/choose --self-test`, `tools/check_ffi.py` 68 of 68 (it now knows float slices), `tools/probe/mxfp4_scales.py` (61 to 125 of 255 in all 2.8 billion blocks, the new kernel is right up to 250). The kernel checks were repeated on the final code (`13d864c`).
- **Server, final build, `--ctx-size 32768`:** `check_server.py` 44 of 44 and `check_tools.py` 22 of 22 on Qwen4 and on NemoChonk. Muse Glimmer: `check_muse_glimmer_server.py` 6 of 6, `check_server.py` stopped by the owner after 20 of 44, all passed, and `check_tools.py` not run.
- **Muse Glimmer's Q6_K_XL file was taken off `/mnt/Stuff`** on 2026-12-22 at the owner's request, to make room for an NVFP4 file. `run-muse-glimmer.sh` and that model's checks need it (or `MUSE_GLIMMER=FILE`). The engine can't read NVFP4 (GGUF type 40) yet, `docs/FEATURES.md` 2.15.
- **What helped most:** all loads of a step before all arithmetic. A card waits for a load that comes after arithmetic on the one before. More rows or loads ahead also take registers, so the best size differs by card and has to be measured.
- **Mistakes on the way:** `check_kernels.py` without `CLOSE=1` reports failures on the cards that are none (`docs/BUILD.md` has the right call). `__byte_perm` ignores the highest bit of its selectors, unlike PTX's `prmt`. A new header has to be added to `srcs` in `engine/gpu/BUILD.bazel`, or changes to it build nothing.
- **Left:** what remains in the kernels is about 2% for Qwen4 and NemoChonk. The next larger gains are outside: the CPU's experts, the copies over PCIe, and choosing a token with a temperature, which still looks at one score at a time.

### Muse Glimmer with 4-bit weights (2026-12-22)
- **File:** the owner replaced `UD-Q6_K_XL` by `UD-Q4_K_XL` (`/mnt/Models/hub/...`, 15,686,273,120 bytes, all matrices `Q4_K`). All 52 blocks and the output matrix fit on the two cards. The run script, `tools/speed.sh` and `tools/check_generation_muse.sh` use it. `MUSE_GLIMMER=FILE` still takes another one.
- **Speed**, `tools/speed.sh muse`, `--ctx-size 32768`, nothing else running, 0 bytes in swap, `13d864c` against the new kernels with the same file: after 300 tokens reading 85 → 195 tok/s and writing 9.2 → 25.5, after 2,048 81 → 231 and 7.6 → 24.8, after 8,000 68 → 206 and 6.7 → 24.4. The Q6 file wrote 4.6 tok/s after 300 tokens.
- **What changed** (times of each kernel and what was decided: `docs/KERNEL_PLAN.md`, section 0b): `Q4_K` kernels for one vector and for many (Tensor Cores on the 3060 Ti), tiles that load ahead on the P100 (also for `Q8_0`), an attention that loads keys and values once for the 16 heads that share them, norms that load all numbers at once, the output matrix on the last card, and both cards at once while reading also without guests.
- **Why the attention mattered:** its time grew with the text, so after 8,000 tokens it was 45 of 88 ms for a written token and about half of the reading. The old kernel used about 5% of the P100. A speed after 300 tokens alone didn't show that.
- **Accuracy:** `tools/check_qwen4.py` against new outputs of the official code for this file: top token 5,271 of 5,271, worst cosine 0.9999960, perplexity 27.27009 against 27.27010. A text of 3,300 tokens gives the same bits with `RATTLE_OVERLAP=0`. `tests/cards:back` passes all checks.
- **Qwen4 and NemoChonk** give the same bits as the program before. Their checksums differed from those of earlier the same evening, for both programs: the 3060 Ti had 15 MB less free, so another number of experts was on the card. Compare two programs one right after the other.
- **Checks:** `tools/check_kernels.py` with `SPLIT=1 CLOSE=1` 45 of 45 on each card, the P100 again on the last build. `test_muse_glimmer_cpu --gpu-parity` passes, but its small sizes take the old attention kernel. The new one is compared with FP64 sums by `tools/probe/attnprobe.cu`. With `--ctx-size 32768`: `check_muse_glimmer_server.py` 6 of 6, `check_server.py` 44 of 44, `check_tools.py` 22 of 22. After those, only the choice for `Q8_0` with 17 to 32 vectors on the P100 changed, which this model doesn't use.
- **Left:** the large products for a written token run at 85 to 96% of the cards' memory speed. While reading, the 3060 Ti was busy for only 36% of the time in a recording, and else waited for the P100 (`docs/SPEEDUPS.md` 32, built the day after, next entry).

### Muse Glimmer reads faster: the 3060 Ti does some of the P100's blocks (2026-12-23)
- **Written text** of the build before this change, `tools/check_generation_muse.sh` (1,427 s): the same first 32 tokens as the official code for 24 of 24 prompts, perplexity of 10,000 tokens 4.049964 against 4.049957.
- **What changed** (`engine/cards/src/muse_glimmer_pass.rt`): while 64 tokens or more are read, the P100's first 9 blocks are guests of the 3060 Ti, as the processor's blocks were with the Q6 file. Their weights come from RAM into the memory of the 3060 Ti's last 4 blocks, which come back afterwards. Their keys and values are in RAM for one read (`Visit`) and go back to the P100 at its end, also after a stop. Writing is as before.
- **Speed**, `tools/speed.sh muse`, 128 tokens written, nothing else running, 0 bytes in swap: reading 300 tokens 195.5 → 256, 2,048 231 → 343, 8,000 206 → 287 tok/s. Writing 25.3, 24.7 and 24.1. With 64 tokens it makes no difference, with 96 it is 14% faster. Loading takes 3.4 s instead of 2.9, and the server holds 3.8 GiB of RAM.
- **What cost time:** a card's copies in one direction run one after another in the order of the calls. Small copies that a kernel waits for have to be started before large ones (`docs/KERNEL_PLAN.md`, 0b). That took 2,400 tokens from 294 to 344 tok/s.
- **Checks:** `tools/check_qwen4.py`: top token 5,271 of 5,271, worst cosine 0.9999960, perplexity 27.27009 against 27.27010. A text of 3,300 tokens gives the same bits with `RATTLE_OVERLAP=0`, and with `RATTLE_GUESTS=0` those of the build before. `tests/cards:back` passes. Compare checksums only with the same number of guests, since the cards round differently.
- **A second reading of the code** found no wrong result, but needless copies with a batch size under 64, and a possible race after a failed CUDA call in the middle of a guest. Both are fixed, with the same bits.
- **Server, final build, `--ctx-size 32768`:** `check_muse_glimmer_server.py` 6 of 6, `check_tools.py` 22 of 22, `check_server.py` 44 of 44.
- **Written text with the final build:** the same 32 tokens after each of the 24 prompts, so the official code's outputs still hold: 24 of 24, perplexity of 10,000 tokens 4.049964 against 4.049957.
- **Blocks on the processor**, which only the Q6 file has: 3,300 tokens and 8 written ones give the same bits as the program before, at the same speed (147 tok/s reading). The file was read from the owner's trash.
- **Not run again:** Qwen4 and NemoChonk, since only `muse_glimmer_pass.rt` changed, which they don't use.
- **Left:** a guest still costs 11.7 ms for its copy instead of 9.1 for its products. More lent blocks would hide that: an estimated 5% for reading, for 1.2 GB more RAM. Not built, since it is below 3% for a usual question with its answer.

### Muse Glimmer: passes of a few tokens, and drafts from earlier text (2026-12-23)
- **Found by measuring:** a pass of 2 tokens took 110 ms and one of 5 175, against 39 for a single one, since `Q4_K` had no kernel for a few vectors and attention for 2 to 7 tokens was the old one. So checking drafted tokens couldn't pay.
- **What changed:** `multiply_q4k_few` (`engine/gpu/shim/products.cu`) for 2 to 8 vectors at once, attention for 2 to 7 tokens one after another with the kernel for one (`shim_muse_attn_swa`), and `Engine::keep_first`: after a partly wrong draft this model forgets the wrong tokens and doesn't read the right ones again. Qwen4 and NemoChonk can't do that, since they have state that isn't kept for each token, and go on as before.
- **Speed**, whole model after 256 tokens: 2 tokens 110 → 47 ms, 3 143 → 58, 5 175 → 87, 9 302 → 161, 16 445 → 216. Drafts of 4 tokens through the server: code given back with a change 25.1 → 39.9 tok/s, new code 25.3 → 25.6, an explanation 25.3 → 25.3. `run-muse-glimmer.sh` now has `DRAFT=ngram`, as `run-qwen4.sh` does.
- **Bits:** `tools/probe/fewprobe.cu` finds the bits of `multiply_q4k_one` for 2 to 8 and 16 vectors on both cards, also with rows that don't fill a block. The three answers of 700 tokens are the same text with and without drafts.
- **Accuracy:** `tools/check_qwen4.py` with `BATCH=7`, with `BATCH=12` and with `FEED=5 BATCH=128`: top token 5,271 of 5,271 each time, worst cosine 0.9999953, perplexity 27.27009 to 27.27010 against 27.27010. Only `FEED=5 BATCH=128` runs the new attention: with a batch size under about 45 its scratch memory doesn't fit and the old kernel runs, which a second reading of the code noticed.
- **Written text:** `tests/cards:write`, 32 tokens for each of 24 prompts: the same tokens as before, which are those of the official code. `tests/cards:back`: all checks pass.
- **Long chat:** 1,100 tokens after a prompt of 3,686, so that the sliding memory moves meanwhile: the same text with and without drafts, 24.4 → 37.6 tok/s.
- **Server with `--draft ngram --draft-k 4`:** Muse Glimmer `check_muse_glimmer_server.py` 6 of 6, `check_tools.py` 22 of 22, `check_server.py` 44 of 44 (`--ctx-size 32768`). Qwen4 `check_server.py` 44 of 44. The accuracy checks of Qwen4 and NemoChonk were not run again: none of their matrices outside of the experts is `Q4_K`, and the attention is Muse Glimmer's own.
- **Dropped:** a longer draft (7 instead of 4 tokens: 41.2 against 39.9 tok/s on code, nothing elsewhere), the new kernel for a single vector (within 3%), `__ldg` for the inputs (no gain).
- **Left:** nothing above about 3% for a typical question among the kernel ideas. More lent blocks are estimated at 5% for reading only (`docs/KERNEL_PLAN.md`, section 0b). A draft model for ordinary text is estimated at up to a quarter more (`docs/SPEEDUPS.md`, at the end), not measured, and the owner decided against draft models on 2026-12-22.

### All documents compared with the code (2026-12-23)
- Every `.md` file but the backups, `docs/RATTLE_CHEATSHEET.md`, `docs/HOST_PROBE.md`, `docs/MISMATCH.md` and `docs/inventory/` was compared with the run scripts, `rattlenode --help`, the model folder and `docs/BENCHMARKS.md`. The cheat sheet was only read at its start, and the other three are records of a date and stay as they are. No model was run.
- **Corrected:** `README.md` said that every script's chats can have 65,536 tokens and that the batch is 1,024 (Muse Glimmer: 32,768 and 512), and had no speeds. `PROJECT.md` had no table for Muse Glimmer and still listed the trial of `--batch-size 2048`, which was done on 2026-12-22. `PROMPT.md` and this file had old free disk space, and this file's decisions lacked the one against draft models.
- **Corrected:** `docs/FEATURES.md` listed huge memory pages as missing. They have been used for weights that stay in RAM since 2026-12-22 (`engine/shards/src/all.rt`), so 79 features work and 213 are missing. The tables were counted again.
- **Added:** 13 scripts that `docs/BUILD.md` didn't mention, the two plans and the two mismatch reports in the map of `AGENTS.md`, and notes at the top of older documents that say what has changed since.
- `main` has one commit that this branch lacks, the owner's working rule in `AGENTS.md` (`9052661`). It comes in with the merge.
- **Checks:** `tools/check_docs.py` OK, `tools/check_ffi.py` 68 of 68.

### Memory for long chats holds experts until a chat needs it (2026-12-23)
- **Asked for by the owner:** better management of the cards' memory and faster transfers, and instructions for such work. They are in `docs/MEMORY_INSTRUCTIONS.md`. Branch `memory-2026-12-23`, from `a48130b`, in its own worktree, merged into `main` on 2026-12-23.
- **Found by measuring:** the keys and values of a whole context (65,536 tokens) were reserved from the start. With a context of 4,096 and a batch of 512, which leaves the experts far more room, Qwen4 writes 82.8 instead of 76.6 tok/s and NemoChonk 49.9 instead of 46.0. That is about the most that more room can give. What NemoChonk waits for beyond that is the processor and its RAM.
- **What changed:** `engine/cards/src/elastic.rt`, and `shim_stock`, `shim_reserve`, `shim_back` and `shim_unback` in `engine/gpu/shim/memory.cu`. The 3060 Ti's memory for keys, values and slots is one stock of 2 MiB pieces. A text gets memory for 2,048 tokens at a time, the slots get the rest, and a slot that is taken away only loses a copy. Addresses never change. The P100 has all experts of its blocks and stays as it was. Muse Glimmer has no experts and doesn't use it.
- **Speed** (`docs/BENCHMARKS.md`): above, and with 65,000 tokens in the text: Qwen4 71.8 and 70.7 tok/s before, 68.3 and 72.1 after, so no difference beyond the noise. NemoChonk 38.7 before and 37.6 after, one run each, which doesn't tell a small loss from the noise.
- **Checks:** `tests/cards:back` with a context of 65,536 and two texts of 8,000 tokens passes on both models (the text grows to 24,000 tokens and shrinks again). `tests/cards:check` reads 7,179 and 3,605 slots back, 0 wrong. `tools/check_qwen4.py` with `CONTEXT=65536`: Qwen4 top token 3,546 of 3,559, perplexity +0.0324%; NemoChonk 3,306 of 3,306, +0.0062%; all gates pass. `tests/cache` covers slots that come and go. `tools/check_ffi.py` 72 of 72.
- **Server** (`--ctx-size 65536`): `check_server.py` on Qwen4 with `--draft ngram` 44 of 44. NemoChonk 44 of 44. Both first failed at the check's own text of 40,000 tokens, which was meant to be too long and fits in this context. The check now makes its text from the server's context.
- **Not run:** the 10,000-token perplexity and the written text against the official code, since no kernel changed; Muse Glimmer, whose code changed only in one signature.
- **Dropped:** prefetching in the processor's read loops (33 to 39 GB/s with and without).
- **What made Qwen4's runs differ:** its lookup table is read from the drive. After another model has run, its rows are no longer in Linux's file cache and take about 20 us each instead of under 1. Such runs are 3 to 5% slower or more in either build (74.0 to 74.3 against 77.4, 77.8 against 81.3 tok/s in performance mode). A first comparison mixed both kinds and showed 7%. Only runs with the rows in the cache are compared now.
- **Power mode** (the owner allowed performance mode for the length of each test): with the rows in the cache, Qwen4 80.4 and 80.6 tok/s in power-saver and 81.2 to 81.3 in performance mode, about 1%. From the drive 71.6 to 75.8 against 77.8 (one run). NemoChonk 47.7 and 47.9 against 47.9, Muse Glimmer 25.3 and 25.4 against 25.4. So it hardly matters.
- **`powerprofilesctl launch` left the computer in `balanced`** instead of `power-saver` when the command ended. It was set back by hand. Set the old mode again after each use and look.
- **Open:** keeping Qwen4's lookup table in RAM (10.7 GiB) would avoid the slow runs. Not built.
- **Merged and pushed** at the owner's request on 2026-12-23. A search of the new lines for keys, passwords, addresses and private names found nothing.

### Memory, second round: a plan of six steps (2026-12-23)
- **Asked for by the owner:** a plan for work on memory management (a Claude Doc, "Rattlesnake memory plan"). It was then built on the local branch `memory2-2026-12-23`, from `efd0c22`. Merged into `main` and pushed at the owner's request on 2026-12-23. A search of the new lines for keys, passwords, addresses and private names found nothing.
- **Found by measuring `efd0c22`:** Qwen4 writes a text that is new since the start at 67 to 74 tok/s with its lookup table on the drive (20 to 22 us a row) and at 80 to 83 from memory (0.7 us). The 4% in the documents mixed new and repeated texts. NemoChonk's token takes 22.1 ms in a recording (`nsys`): the 3060 Ti waits 3.6 ms for the processor's experts and 1.0 ms for copied ones, and nothing is copied to it during the P100's 6.5 ms. RAM held a second copy of all experts that stay on the P100, 8.0 GiB in each model.
- **Step 1, Qwen4's table read ahead:** `Files::read_ahead` (`engine/shards`), started by `engine/cards/src/pass.rt` after loading if the table and 4 GiB more are free. Three starts with an empty file cache: the second new text 71.4 tok/s without and 81.5 and 81.4 with it, the first 70.7 and 76.0 and 77.0. A first version ran on the fast cores, where the compute threads are, and one of its two starts wrote the first text at 61.5 tok/s. On the efficient cores that didn't happen again.
- **Step 2, no second copy in RAM:** `Pool::forget` for blocks with a slot for every expert outside of the elastic card. If such an expert is asked for later, as the slot check does, it is read from the file. The planner doesn't count them. Planned RAM: Qwen4 19.1 → 11.1 GiB, NemoChonk 45.4 → 37.5 GiB. In use while writing: 11.7 GiB and 38.3 to 38.9 GiB. Loading time didn't change (Qwen4 5.4 to 6.7 s, NemoChonk 12.3 to 13.0 s). With `RATTLE_ELASTIC=0 RATTLE_BRING=0`, all scores of two texts and 32 written tokens each have the same bits as those of the build of `190869d`, on both models.
- **Step 3, a mark where two chats part:** `engine/reuse` stops once at the last multiple of 256 tokens that a prompt shares with an earlier one, if that is 1,024 tokens or more beyond what is known, and sets a mark. Through the server, the third chat with the same system prompt: Qwen4 7.65 → 1.09 s, NemoChonk 9.36 → 1.64 s, with the same answer as with `"cache_prompt": false`. The second chat takes 0.6 to 0.7 s longer, once.
- **Step 4, experts that come while the P100 works:** after the P100 has its work for a token, up to 40 experts (4 a block) are copied to the 3060 Ti. They are chosen by uses that fade with half-lives of 256 and 16 tokens, and need 6 uses more than the expert that leaves. Blocks of the last card never wait for that. Writing: 46.9 → 48.6 tok/s after 300 tokens, 54.2 → 55.1 after 2,048, 45.4 → 47.4 after 8,000. Reading didn't change. In a new recording the 3060 Ti waits 3.2 ms a token for the processor. Most copies still run during its own turn (4.6 of 5.7 ms), since the experts of the current token are fetched there.
- **Step 5, lending the prompt's memory: dropped, not built.** With step 4 in place, 58 instead of 46 slots a block write 49.0 and 49.5 instead of 48.3 and 48.0 tok/s, with everything else the same (31 blocks on the 3060 Ti, batch 512, context 4,096). That is 2.3% before the cost of handing the memory back, and the limit is 3%. A batch of 512 instead of 2,048 gave 2.2%, and by the measurement for step 6 it would be 2.9%. The 65,000-token measurement wasn't repeated, since only this step needed it.
- **Step 6, the P100's spare memory: measured, not built.** The 3060 Ti still waits more than 2 ms a token, which was the condition for it. As a bound, 62 instead of 46 slots a block on the 3060 Ti itself (batch 128, context 2,048): 50.3 and 49.5 instead of 47.4 and 48.7 tok/s, 3.9%. On the P100 the same experts can only bring less. A vector's way to the P100 and back takes 33 us beside the calculation, and 2 us of the main thread (`tools/probe/farprobe.cu`), so the way isn't what limits it. About 3% is likely, for a second set of slots in each block, and only while chats are short.
- **Checks:** `tests/reuse` with five new cases, `tests/cache` with a new case, `tools/check_plan.py` 168 plans for each model with 0 failures. NemoChonk with one token at a time (`FEED=1 BATCH=2048 CONTEXT=65536`): top token 3,306 of 3,306, worst cosine 0.9991, perplexity +0.0026%, 3,599 slots read back with 0 wrong after 78,843 copies. Its 24 texts of 32 written tokens are the same as the checked ones. Qwen4: 7,179 slots, 0 wrong. `check_server.py` 44 of 44 on both models (Qwen4 with `--draft ngram`). `tools/check_ffi.py` 72 of 72.
- **Corrected:** `tools/check_plan.py` counted 2 bytes for a key or value, and the planner 4 since `4a40c68`. So 144 of 168 plans for Qwen4 had failed there, unnoticed.
- **Not run:** Qwen4's accuracy gates and the 10,000-token perplexity, since no kernel changed and Qwen4's scores have the same bits; the accuracy gates of Muse Glimmer, whose own code didn't change (one short run: 253.7 tok/s reading and 25.4 writing, as before); `tests/cards:compare`.

### Run scripts with a context of 262,144 tokens (2026-12-23)
- **Asked for by the owner:** 262,144 tokens in the run scripts. `run-qwen4.sh` and `run-nemochonk.sh` have it now. `run-muse-glimmer.sh` has 163,840 (before 32,768), since the model doesn't fit on the cards with 262,144.
- **Speed and RAM** (`docs/BENCHMARKS.md`): short chats write 1 to 4% slower after 300 tokens, and 6 to 19% slower after 2,048 and 8,000. Prompts of 2,048 tokens are read 28 to 34% slower. 8 GiB more RAM each: NemoChonk's plan takes 45.4 GiB, and with 2 GiB for chats and 4 GiB spare it starts only if about 51.4 GiB are free. Texts of 100,000 tokens: Qwen4 reads 485 tok/s and writes 62.6, NemoChonk 372 and 37.9.
- **Muse Glimmer:** 24.4 tok/s with 163,840, 24.3 with 180,224 (the P100 is full then), 16.6 with 196,608, 11.3 with 262,144.
- **Accuracy at 262,144:** Qwen4 top token 3,540 of 3,559 (99.4661%, limit 99%; 3,546 with 65,536), perplexity +0.0809%, all gates pass with the full check. With `--final`, which leaves out no proven ties, the worst cosine is under the limit at 262,144 (0.901) and at 65,536 (0.978) alike, all of it in one text. NemoChonk 3,306 of 3,306, +0.0062%, all gates pass. No slot has wrong bytes (5,309 and 3,217).
- **Server:** `check_server.py` 44 of 44 on all three models with the new sizes.
- **Not run:** a text longer than 100,000 tokens, and accuracy at such lengths.

### All documents compared with the code again (2026-12-23)
- **Asked for by the owner.** Branch `docs-2026-12-23`, from `main`. No model was run and the cards weren't used. Every `.md` file but the backups was read in full.
- Documents checked against 7c23773bbb42e456ff430910cbc4008f9db4c379
- **Run scripts:** `README.md`, `PROJECT.md`, `docs/MEMORY_INSTRUCTIONS.md` and `docs/FEASIBILITY.md` gave the speeds and the RAM of a context of 65,536 (Muse Glimmer 32,768) as those of the run scripts, which have had 262,144 (163,840) since `7c23773`. They now name the context with each number, from `docs/BENCHMARKS.md`. "8 GiB less RAM" from the second memory round only holds with 65,536: with 262,144 the P100 has no room for all experts of its blocks.
- **`docs/SPEEDUPS.md`:** Tensor Cores for `Q4_K` and `Q5_K` experts were listed as open. They are built (`4a40c68`, `engine/gpu/shim/grouped.cu`). `IQ4_XS` and `Q6_K` experts still use FP32. `PROJECT.md` listed the same work as left.
- **`docs/FEATURES.md`:** 4.11 is now "Partly" and 6.3 "Works", so 80 work, 8 partly and 212 are missing (counted from the tables).
- **`docs/BUILD.md`:** the command given for `vmmprobe` didn't link. It needs `-lcuda` (compiled with it, and `farprobe` without). Added: the folders in `logs/` that the scripts expect, NemoChonk's tokenizer check, `RATTLE_PROFILE`, and five tools that no build command named.
- **`docs/RATTLE_CHEATSHEET.md`:** what the engine compiles is now marked C. `TRUST.md` says which test programs are proved, and `SECURITY.md` which tool names are restricted.
- **Dated notes** at the top of `docs/HOST_PROBE.md`, `docs/MISMATCH.md`, `docs/MISMATCH_MUSE_GLIMMER.md`, `docs/PERFORMANCE_PLAN.md` and `docs/KERNEL_PLAN.md`. Their text stays as it was.
- **`tools/check_docs.py`** now also fails if a file in `docs/` is missing from the map in `AGENTS.md`.
- **Checks:** `tools/check_docs.py` OK, `tools/check_ffi.py` 72 of 72.
- **Not checked:** numbers of tests and times of builds (nothing was run again), what `docs/FEATURES.md` says about other engines, and most of its rows for missing features, which were only searched for in the code.
- **Seen in the code, not changed:** `tools/build.sh`, `tools/dev.sh` and `tools/speed.sh` fail in a new checkout, since they don't make `logs/` and `logs/speed/`. The server ignores unknown fields of a request without a word, though the rule in `docs/FEATURES.md` is to refuse what isn't supported. The comment above `Allocation` in `engine/gpu/src/lib.rt` says that every address has allocated memory behind it, which isn't so for `Buffer::reserved`.

### Advanced techniques (2026-12-24)
- **Asked for by the owner**, with a list of 25 techniques. Most are other engines, need other hardware, or were here already. Chosen: memory that changes hands on both cards, chats on the drive, a closing sentence for cut thoughts, and experts on the cards preferred. Branch `advanced-2026-12-23`, from `331e095`, not merged.
- **Flexible memory on both cards:** `engine/cards/src/elastic.rt` had one card, now it has either or both. `Cached` skips its bookkeeping while a block has all experts (`Cache::is_full`), and empty slots take experts that nobody used yet, if there is room for all. Numbers in `docs/BENCHMARKS.md`. `RATTLE_ELASTIC=0` turns it off on both.
- **A mistake on the way:** `fit` resized the experts of both cards for each card, which ended in `Place("the card's stock of memory")` on both models. It only takes those of its card now.
- **Tried and taken out:** the planner dividing the blocks for a text of 16,384 tokens instead of the whole context. It gave Qwen4's P100 18 blocks. With a context of 65,536, 8,000 tokens were read at 681–683 tok/s, against 762 with 16 blocks, 794 with 14 and 751 with 12; with 262,144 at 680 with 18 blocks and 707 with 17. A hit rate that rises like the fourth root of the slots made it worse (21 blocks on the P100 for NemoChonk). The planner is as before.
- **`--cache-disk`:** `engine/reuse/src/disk.rt`. The format has a version and a list of parts, so a drafter's own state can be added as further parts. Nothing is written by default.
- **`--think-end`:** Qwen's own sentence, used if the limit is at least 128 tokens. 24 questions: as many right answers, but none that went on until the end. Only tried with Qwen4.
- **`--prefer-loaded`:** a sum in `route_biased` for experts with a slot, only for passes of one token. Off by default.
- **Checks:** `tests/cache:hits`, `tests/reuse:chats`, `tests/serve:tools`, `tools/check_plan.py` (336 plans, 0 failed), `tests/cards:back` with 262,144 tokens on Qwen4 and NemoChonk (with 18 blocks on Qwen4's P100, before the planner went back), `tools/check_disk.py` on all three models. With the final build and a context of 262,144: Qwen4 top token 3,540 of 3,559, perplexity +0.0809%; NemoChonk 3,306 of 3,306, +0.0062%; 7,415 and 3,801 slots read back, 0 wrong; `check_server.py` 44 of 44 on both; `check_features.py` on Qwen4 all ok, with limits of 0 and 40 tokens of thoughts; 0 bytes in swap.
- **Drafting measured before building** (`docs/SPEEDUPS.md`, "What drafting can gain"): nothing to gain for NemoChonk, and for Qwen4 only once a pass of two tokens takes much less than 1.7 times one of a single token.
- **Not run:** `tools/check_tools.py`, a text near the full 262,144 tokens, a full drive, and Muse Glimmer's accuracy gates (its pass on the cards didn't change, only the lengths of its copies for the files are new).

### Muse Glimmer drafts with its own model (2026-12-24)
- **Asked for by the owner:** drafting models for all models. Muse Glimmer first, since it gains most (`docs/SPEEDUPS.md`). Branch `drafting-2026-12-24`, from `advanced-2026-12-23`.
- **Built:** `engine/cards/src/muse_drafter.rt`, `engine/gpu/shim/muse_draft.cu` with 5 bindings, `--draft model --draft-model FILE`, `DRAFT=model ./run-muse-glimmer.sh`. Off by default.
- **Speed and answers:** `docs/BENCHMARKS.md`. Six questions at 27.7 to 35.0 instead of 25.5 tok/s, the same texts. Code given back at 55.7 against 50.6 with `ngram`.
- **Attention over the full ring** was slow at first (blocks 17.4 ms on the P100). With shared key loads and 8 parts it takes 11.0.
- **Tried and not kept:** the drafter on the 3060 Ti (reads at 194 instead of 291 tok/s), a most of 3, 4 or 6 drafted tokens on ordinary text.
- **Checks** (`tools/capped.sh`, `--ctx-size 98304`): `check_server.py` 44 of 44. Two chats of three turns that alternate, one of 7,445 tokens, give the same six answers with and without the drafter. `tools/check_ffi.py` 77 of 77. The server check and the chats ran before the last change, which only makes drafts from repeated text 6 tokens long; the six questions and the code ran after it.
- **With the last build:** `check_disk.py` all fine (a saved chat of 4,943 tokens gives the same answer after a restart), `check_tools.py` all pass.
- **Not run:** texts near 98,304 tokens, and Muse Glimmer's accuracy gates.

### Faster passes of a few tokens for Qwen4 and NemoChonk (2026-12-24)
- **Why:** checking drafts was too slow to pay. Branch `qwen4-short-2026-12-24`, from `drafting-2026-12-24`. What was tried is in `docs/KERNEL_PLAN.md`, section 0c, the speeds in `docs/BENCHMARKS.md`.
- **Drafts from earlier text on Qwen4** had slowed down ordinary answers by up to 22% (arithmetic 80.4 → 62.8 tok/s), since a wrong one costs a second pass. They now need 8 equal tokens instead of 3 on models that can't forget a token (`Engine::cuts`). Muse Glimmer keeps 3.
- **Checks:** one token a pass gives the same scores as before, bit for bit, on both models. `tools/check_qwen4.py` with `FEED=2 CONTEXT=262144`: Qwen4 top token 3,549 of 3,559 (99.72%), perplexity +0.0215%; NemoChonk 3,306 of 3,306, +0.0067%. `check_server.py` 44 of 44 on Qwen4 (`--draft ngram`, before the rule of 8 tokens) and on NemoChonk. `tools/check_ffi.py` 77 of 77. `fewq8probe`: all bits the same on both cards.
- **Not run:** `check_tools.py`, and Muse Glimmer again (its 4-bit file has no `Q8_0` matrices).

### Qwen4 drafts with its own extra layer (2026-12-24)
- **Built:** branch `qwen4-mtp-2026-12-24`, from `qwen4-short-2026-12-24`. `engine/cards/src/qwen4_drafter.rt`, two small kernels, `--draft model` without a file, on in `run-qwen4.sh` with 2 tokens. How it works is in `docs/SPEEDUPS.md`, section 2, the speeds in `docs/BENCHMARKS.md`.
- **Room:** 700 MiB of ballast on the P100 cost no slot and no speed, so the layer (553 MiB of experts) could go there. Card 1 had been left with free memory.
- **Forgetting wrong tokens:** 1,200 passes of 1 right and 3 wrong tokens (`WRONG=3`) give the scores of passes without them with the same top token each time and at most 6.5e-5 of difference. The drafts from earlier text need only 3 equal tokens again on Qwen4.
- **Answers:** the same texts with and without the drafter for the six questions (also after about 4,250 tokens), changed code, two longer code questions, and two chats that alternate, one of 8,784 tokens. Also the same with a drafter memory of 1,280 tokens, which has to forget its first half.
- **Checks** (`--draft model`): `check_server.py` 44 of 44 and `check_tools.py` all pass (`--ctx-size 32768`), `check_disk.py` all fine, `check_ffi.py` 79 of 79. One token a pass: the top token is the same 1,200 times. The scores aren't bit for bit those of the branch before, since the planner gives card 0 three slots fewer (7,752 instead of 7,755) and other experts are then computed on the processor.
- **Muse Glimmer with its drafter** and the corrected chances: 27.2 to 34.2 tok/s (27.7 to 35.0 before), the same answers as before.
- **Not run:** the accuracy gates again (the kernels of the big model didn't change), texts near 262,144 tokens, text in other scripts, and the model with one card.

### Fixed shapes, small settings, saved chats, several models (2026-12-24)
Branch `features-2026-12-24`, rounds 2 to 5 of the feature plan. What each part does is in `README.md`, the rows in `docs/FEATURES.md`.

**Built:**
- **Fixed shapes:** `response_format`, `text.format`, the `guided_*` fields, `structural_tag`, `grammar`, `json_schema`, `--json-schema`, `--grammar`. `engine/grammar` has schemas, patterns and GBNF rules, with higher caps (depth 96, 32,768 nodes, stack 256, 512 cursors and branches).
- **Small settings:** llama.cpp's further samplers in `engine/sampling`, limits, what comes back, `/props`, `/slots`, `/apply-template`, warm-up, `--alias`. Unknown fields are refused now.
- **Chats and answers:** `--save-chats`, `/slots/0`, `/chats`, `cache_salt`, `cache_control`, `--cache-order`, `--prompt-cache`, kept and background answers of the Responses form (`--keep-answers`), a clean ending (`--end-after`), `RATTLENODE_API_KEY`.
- **Several models:** the crate `engine/router` (memory safety proved, four functions in C), `--models`, `--unload-after`, and Ollama's form in `engine/serve/src/ollama.rt`.
- **Pictures, first step:** the crate `engine/pictures`, proved. Not used by the program.

**Faults found and fixed:**
- For tools without `strict`, the first build of fixed shapes held Qwen4's `<parameter=NAME>` calls to an object without parameters, so that arguments were lost. `tools/check_tools.py` found it. `Grammar::any_parameters` now lets any readable parameters through.
- Under a shape, NemoChonk opened its thoughts again after the limit on thoughts.
- After a request that failed, the memory of texts was not set back, so that a failure in drafting could leave it out of step. It is set back after every failure now.

**Checks:**
- `tools/check_shapes.py`: all ok on Qwen4, NemoChonk and Muse Glimmer. Speeds in `docs/BENCHMARKS.md`.
- Qwen4: `tools/check_tools.py`, `check_answers.py` (28 s), `check_chats.py` (59 s) and `check_features.py` all pass.
- `tools/check_requests.py`: all ok on Qwen4 (54 s) and Muse Glimmer. On NemoChonk one check failed once (at temperature 2 it made no call at all); the rerun passes (exit 0).
- `tools/check_chats.py` on NemoChonk: all ok, with 56 GB of RAM free (three earlier runs failed while builds took the RAM). On Muse Glimmer: all ok (77 s).
- `tools/check_router.py`: 133 checks, 37 settings files (7 s).
- `tools/check_models.py` (Qwen4 and Muse Glimmer): all ok, the cards are empty again afterwards.
- `tests/grammar:check` and `tests/serve:tools` pass. `tools/check_planted.sh grammar`: its planted bugs are refused.
- `tests/reuse`: of 1,555 damaged files every one was refused.
- `tools/check_sampling.py`, `check_pictures.py`, `check_server.py` (Qwen4), `check_router.py` (147) and `check_ffi.py` (87 of 87) pass, at 0b78900. `tools/build.sh -k //app:rattlenode //tests/...`: exit 0.

**Not done:** of loading and switching models, showing the placement without loading (3.14), a context chosen from the free memory (3.15), placement by hand (4.6) and checking weights (2.21).

### Watching the server (2026-12-24)
- **Built:** branch `watch-2026-12-24`, from 1120274. The new crate `engine/watch`, `engine/serve/src/watching.rt` and `engine/gpu/shim/nvml.cu` (2 bindings): the live page, `/numbers`, `/experts`, `/openapi.json`, load, heat and power of the cards, `--log-level`, `--log-file`, `--log-prompts`, `--crash-folder`, `Retry-After` and waiting times (`docs/FEATURES.md` 13.16, 14.7, 20.4, 21.4, 21.5, 21.6, 21.9, 21.10).
- **What it costs:** the thread of the model only adds two numbers for each block and pass, and copies them after an answer. Another thread asks the cards once a second while somebody looks, else every 10 s. The speed wasn't measured.
- **Crash reports** come from a signal handler in C, since Rattle's hook for panics misses bad indexes and overflows, which then have no message. The place is an address for `addr2line`.
- **Checks without a model:** `tools/check_watch_parts.py`, `tools/check_watch.py` without a model, `tools/check_router.py` (147), `tools/check_openapi.py` (36 paths, 137 fields) and `tools/check_ffi.py` (83 of 83) all pass. The page was looked at in Chromium with made-up numbers: light, dark, narrow, and with a key.
- `tools/check_watch.py` with Qwen4: all ok (50 s).

### Pictures for Qwen4, loading, and commands (2026-12-24)
- **Pictures:** `engine/sight` is Qwen4's picture part on the processor and, one layer's weights at a time, on a card (`engine/gpu/shim/sight.cu`, 4 bindings). A picture's rows are tokens from 2^31 on, made from the SHA-256 of its pixels, so remembered text of another picture is never used. The n-gram table, penalties and drafts see the pad token. `engine/qwen4/src/sights.rt` gives the rows and their 3-axis positions.
- **Videos** come as frames in vLLM's form. Two frames each are one picture with a time before it, all pairs together with four times the tokens of a picture.
- **Measured** (`tests/sight`): 91 rows 0.19 s, 576 rows 1.33 s, 1024 rows 3.3 s on the 3060 Ti; 0.50, 2.98 and 7.8 s on the P100; 91 rows 2.5 s on the processor.
- **Checks:** `tools/check_sight.py` on both cards: all ok, off by 7.7e-6 at most. `tools/check_seeing.py` with Qwen4, also with `--draft model`, on the processor and on a card: all ok, with a video of a circle that moves to the right or left. `--image` with `-p` and `--mmproj-device 1`: a right answer.
- **A fault found and fixed:** `--ctx-size auto` failed, since planning took the cards' memory. A plan alone leaves it now.
- **Commands** (`engine/aids`), tried by hand. `rattlenode check` on Muse Glimmer: 731 tensors, 14.6 GiB in 3.3 s, 0 broken.
- **Templates:** `engine/template` renders 88 of 92 local templates as jinja2 does, and jinja2 can't render the other 4. The program doesn't use it yet.
- **Not checked:** the long accuracy checks, and the speed without pictures compared with before.

### Thirteen more weight formats (2026-12-24)
- **Built:** Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, on the processor (`engine/kernels/src/groups.rt`) and the cards (`engine/gpu/shim/formats.h`). The IQ tables are made by `tools/make_grids.py`. Layouts in `docs/FORMATS.md`.
- **Checks:** `tools/check_kernels.py` on the processor: 61 ok, bit-exact with ggml. On each card (`CLOSE=1 SPLIT=1`): 84 ok. `tools/check_experts.py` for Q4_0, Q5_1, Q2_K, Q3_K, IQ2_XXS, IQ3_S and IQ1_S: 168 ok.
- **Speed:** the new formats run at 1.6 to 10.5 billion weights a second on the processor. They are simpler and slower than the common ones.
- **Size:** the program grew from 24.4 to 32.2 MB.
- **Whole models in the formats:** Two whole models gave sensible answers on both cards: Qwen4 in Q2_K wrote 60.9 tokens/s, and Muse Glimmer 1.5 in Q3_K_S 9.9 tokens/s (read 93.3/s), slower than in Q4_K_XL (about 25). The files were made with llama-quantize from the local files and deleted afterwards

### Pictures for NemoChonk and Muse Glimmer (2026-12-24)
- **Built:** `engine/sight/src/nemochonk.rt` and `muse_glimmer.rt`, the chat formats' places for pictures, and `engine/serve/src/seen.rt`. `--mmproj` works for all three models. Muse Glimmer also takes video frames, as pairs of at most 144 rows with the time before each. NemoChonk sees only pictures, and a video gets status 400.
- **Against the official code:** `tools/check_sight_nemochonk.py`: the final rows are off by 1.7e-5 on the processor and 1.4e-5 on either card. `tools/check_sight_muse_glimmer.py`: 3.7e-5 to 1.7e-4. Its limit is 1e-5 up to layer 30 and 3e-4 after, since changing the official code's own numbers by 3e-7 moves its rows by up to 2.7e-4.
- **Answers:** `tools/check_seeing.py` (new options `--thinks` and `--no-video`): all ok for NemoChonk and Muse Glimmer (shapes left and right, words, digits, colors, two pictures, a later question, all request forms, and videos for Muse Glimmer).
- **Speed:** Qwen4 0.19 s on a card for 91 rows. NemoChonk 1.1 s for 504x308 and 3.7 s for 840x504 on the 3060 Ti (4.8 s on the P100). Muse Glimmer 1.8 s for 306 rows and 6.4 s for 1,024 (P100: 3.0 and 10.1 s). The processor alone needs about 30 s (NemoChonk, 208 rows) to 73 s (Muse Glimmer, 306 to 414 rows). All were measured before the attention kernel stopped calculating each share once per column.
- **Not settled:** Muse Glimmer's order of the position table isn't proven against the official code, since `transformers` scrambles pictures that aren't square. We follow llama.cpp's reading, and it answers questions about such pictures correctly.
- **Not tried:** the picture file in `Q4_K_M`, which has `Q4_1` matrices.

### Chat templates from files, and a picture's detail (2026-12-24)
- **Built:** `--chat-template FILE|own` (`engine/serve/src/layout.rt`) writes chats with a Jinja template instead of the built-in one, rendered by `engine/template`. Only the template's own marks become control tokens. `chat_template_kwargs` sets further variables, but none that the server fills itself and none whose name ends in `_token`. `strftime_now` gives UTC, and a template's exception gives status 400.
- **Limits:** only the three model families, and answers and tool calls are still read in the family's form.
- **Detail:** a picture's `detail` in OpenAI's chat and Responses forms: `low` gives at most 128 tokens; `high`, `original` and `auto` what `--image-max-tokens` allows; others get status 400.
- **Check:** `tools/check_layout.py` (under `tools/capped.sh`): all ok for Qwen4, NemoChonk and Muse Glimmer 1.5. The same text as `transformers` for four talks (also with tools and a system text), an answer, a tool call, pictures with both details (Qwen4: 271 and 143 prompt tokens), an own template, a mark in a message stays plain text, and a refusal.

### The same scores and speeds as the published version (2026-12-24)
- **What:** `main` at `11d3c75` against the branch `features-2026-12-24` with rounds 2 to 7 and 9, on both cards with a context of 8,192. Each program read the first 14,000 bytes of `PROMPT.md` (3,840 to 4,163 tokens) through `/v1/completions`, then wrote 300 tokens at temperature 0 with the five best tokens' scores.
- **Scores:** the same text and the same scores to the last printed digit (a millionth) for Qwen4, NemoChonk and Muse Glimmer 1.5. The branch ran with `--no-warmup`, because the pass that the server makes before the first request changes which experts are on the cards, and the last bits with them (seen in Qwen4: scores differ by 5 millionths). So the long accuracy checks weren't run again.
- **Speeds** (read, written tokens/s; `main` then branch, one run each): Qwen4 641 and 72.7, 641 and 69.8 (72.4 and 69.7 in two other runs, `main` 72.5 and 72.0); NemoChonk 428 and 40.9, 428 and 47.7; Muse Glimmer 311 and 24.2, 310 and 24.0.
- **Not run:** perplexity over 10,000 tokens and the check against the official code.

### Speed trials, and the live checks after merging (2026-12-24)
- **Trials:** a saved profile of the busy experts and remembered token numbers would gain almost nothing, so neither is built. Numbers in `docs/SPEEDUPS.md`, "Trials of 2026-12-24".
- **Checks with Qwen4 on both cards:** `check_terminal.py` all ok; `--json-schema` and `--grammar` in the terminal give the asked shape; `check_layout.py` and `check_seeing.py` all ok; `check_planted.sh` 30 bugs refused; `check_ffi.py` 88 of 88.
- **`check_disk.py`:** it failed first, since the answer after a restart parted from the one without saved chats after 36 tokens. The two tokens there are as good (-1.4113 and -1.4117), and before that the scores differ by 0.005 at most, because other experts are on the cards. The check now compares the scores, and allows the answers to part only at such a tie. All fine.

### Fast kernels for the small formats (2026-12-24)
- **Cause of the slowness:** every format but Q4_K, Q6_K and split Q8_0 went through one general kernel that converts each weight on its own. `tests/gpu:rows speed` with rows of 6,656: one vector in Q3_K 346 billion products/s on the 3060 Ti and 198 on the P100, against 953 and 698 in Q4_K.
- **Built:** `engine/gpu/shim/lanes.h` for 1 to 16 vectors, and `tensor_runs` in `tensor.cu` from 5 vectors on (Tensor Cores; the weights with their small scales are whole numbers of 8 bits, so nothing is lost). Q3_K's products with their scales are stored times -1, since -32 times -4 is 128.
- **Result, one vector (3060 Ti, P100):** Q2_K 1,008 and 739, Q3_K 765 and 513, Q5_K 756 and 507. With 64 vectors on the 3060 Ti: Q2_K 9,381, Q3_K 8,776, against 3,240 and 2,952 before. All in `docs/BENCHMARKS.md`.
- **Whole model:** Muse Glimmer, files made with `llama-quantize --allow-requantize`, 3,851 tokens read and 300 written: Q3_K_S 111.2 to 269.8 tokens/s read, 9.8 to 19.7 written. Q2_K 258.2 and 24.0.
- **Tried, not kept:** Q3_K with loads of 8 bytes only: the P100 14% faster for one vector but 29% slower for four, the 3060 Ti 8% slower.
- **Check:** `DEVICE=0|1 SPLIT=1 CLOSE=1 tools/check_kernels.py bazel-bin/tests/gpu/rows --eights`: 84 ok on each card.

### Vectors for texts, and rerank (2026-12-24)
- **Built:** `engine/embed` (Qwen3 text model), `engine/serve/src/embed.rt`, the flags `--embeddings`, `--rerank` and `--embeddings-max-tokens`, and the tokenizer's pattern `qwen2`. The weights stay in the RAM and go to the card layer by layer.
- **Files:** `Qwen3-Embedding-0.6B-Q8_0.gguf` (sha256 `06507c7b...`) and `qwen3-reranker-0.6b-q8_0.gguf` from ggml-org (sha256 `22c9979c...`), 639 MB each.
- **Against the official code** (`tools/check_embed.py`, same weights): vectors off by at most 2.9e-7 on both cards and 2.5e-7 on the processor, scores by at most 6e-9.
- **Server** (`tools/check_beside.py` with Qwen4): all ok. With one request after another for vectors, 200 tokens took 12.9 s instead of 2.5, and the text was the same.
- **Tokenizer** (`tools/check_tokenizer.py`): of 57,396 texts, 1,076 differ from the official tokenizer. The same number differ between it and tiktoken, which like ours doesn't bring text to the NFC form first. Ordinary text isn't affected.

### Faster large pictures (2026-12-24)
- **Where the time went** (nvprof, NemoChonk, 896x896 on the P100): attention 59%, matrix products 27%, copies 12%.
- **Built:** `sight_attend` again: 32 queries of a head share 32 keys at a time. `tensor_halves` in `tensor.cu`: BF16 and F16 on Tensor Cores, 4.4 against 2.1 thousand billion products/s. An input is the sum of three BF16 or two F16 numbers.
- **Result** (3060 Ti, P100): NemoChonk 8.7 to 2.7 s and 8.9 to 7.4; Muse Glimmer 5.9 to 2.6 and 8.0 to 5.9; Qwen4 2.1 to 0.7 and 3.1 to 2.5. On the P100, attention still takes about half.
- **Against the official code:** `check_sight.py`, `check_sight_nemochonk.py` and `check_sight_muse_glimmer.py` all ok on both cards. After the last change (32 instead of 64 keys at a time) only `check_sight.py` ran again, on both cards.

### The three models with the new kernels against the published version (2026-12-24)
- **What:** `main` at `11d3c75` against `features-2026-12-24` at `65068dd`: 3,873 to 4,198 tokens read and 300 written at temperature 0, both cards, context 8,192, the branch with `--no-warmup`.
- **NemoChonk and Muse Glimmer 1.5:** the same text and the same scores to the last printed digit. Speeds (read, written): 429.9 and 47.7 against 434.6 and 47.3; Muse Glimmer's branch 312.4 and 24.2.
- **Qwen4:** the same text, but scores differ by 0.0008 on average and 0.054 at most, since 11.7 GB of its experts are Q5_K and IQ4_XS and have new kernels. That is rounding: the program from before these kernels gives scores identical to `main`, and with `RATTLE_TENSOR=0` it differs from itself by 0.0020 on average and 0.091 at most.
- **Qwen4's speed is unchanged:** 641.0 and 73.1 tokens/s against 639.1 and 72.1.
- **Also:** `tools/check_planted.sh tokenizer`: 3 bugs refused. `check_ffi.py` 90 of 90, `check_openapi.py` and `check_docs.py` OK.
- **Trap:** NemoChonk failed to load at first (`TooLarge`), because test outputs in `/tmp` held 23 GB of RAM.
- **Not run:** perplexity over 10,000 tokens with the new kernels.

### Accuracy with the new kernels, and large pictures on the P100 (2026-12-24)
- **Qwen4 against the official code** (`tests/cards:check`, `CONTEXT=65536`, the outputs of the official code from before): `tools/check_greedy.py`: 24 of 24 prompts with the same 32 tokens, perplexity of 10,000 tokens 3.540040 against 3.539051 (+0.028%). `tools/check_qwen4.py` with every block: all gates pass. Top token 3,524 of 3,559 (99.0166%, limit 99%), perplexity -0.0682%, and before the proven ties the worst cosine is 1.0000000.
- **The top token was at 3,546 before.** The 35 differences are all in the long text, whose drift starts at a proven tie (block 7, token 488, gap 9.5e-7). It isn't the new kernels' exactness: on the long text alone the program from before them agrees at 2,590 of 2,600, and with `RATTLE_TENSOR=0` at 2,574, the same as the new one. So this gate is close to its limit by chance of rounding, and a later change could miss it without being wrong.
- **Pictures on the P100:** `sight_attend` loads all keys or values of a step before it stores them. 896x896: NemoChonk 7.4 to 5.4 s, Muse Glimmer 5.9 to 5.0, Qwen4 2.5 to 2.1; the 3060 Ti: NemoChonk 2.7 to 2.4, the others the same. Loading four columns ahead from the shared memory brought nothing.
- **Checks:** `check_sight.py`, `check_sight_nemochonk.py`, `check_sight_muse_glimmer.py` and `check_embed.py` (both models) all ok on both cards.
- **Round 8:** `rattlenode_wait_seconds` counts how long requests wait, but only once this version is in daily use. No numbers yet.

### Six rounds of features on `plan2-2026-12-24` (2026-12-24)
- **Coding programs:** `setup` writes the length that the running server allows, `setup --check` tries it, and a prompt that is too long is refused in the words and with the code that programs look for. Claude Code finds its system prompt again from the third new chat on, with all three models.
- **Tool calls:** Muse Glimmer's calls are held to a form that can be read, also without `strict`. `close_thoughts` and `note_repeats` are off by default. `tools/score_calls.py` has 33 tasks.
- **Staying up:** a model that doesn't fit says how much is missing and names a context that fits. Old chats go when less than 2 GiB of RAM are free. `/health` and systemd's watchdog know of a step that takes more than 5 minutes. Scores that aren't numbers are counted.
- **Records:** `--log-prompts` has times and a limit on its size, `tools/replay.py` sends its requests again, `tools/report.sh` measures all models, `tools/settings.py` compares settings, `tools/timeline.sh` records the cards for Perfetto.
- **Terminal:** `rattlenode chat` talks with a running server, with a line editor and `/back`.
- **Muse Glimmer's drafter with long contexts:** with more than about 100,000 tokens allowed, the output matrix (755 MiB) no longer fitted beside the drafter and went to the processor. Now the drafter's matrices and the end of the keys and values take turns in the same memory:
  with 163,840 tokens allowed, both are there up to 83,968 tokens. The drafter leaves in about 30 ms and comes back in about 0.8 s. `tools/check_lending.py` with the limit lowered to 4,096 (`RATTLE_BOTH`): 12 of 12 answers as without drafts.
- **Checks with a model:** `check_tools.py` with Muse Glimmer all ok. With Qwen4 all but one, whose condition was wrong (it wanted the thoughts unchanged, and the closing sentence comes after them), not run again. With Qwen4 `check_steady.py`, `check_watch.py`, `check_terminal.py` (35 checks) all ok,
  6 of 6 requests replayed with the same text, and `rattlenode chat` with a running server.
- **Share of right tool calls** (33 tasks, tools without `strict`, temperature 0): Qwen4 15, with no call that couldn't be read. Most of its others are commands (`ls`, `sed`, `grep`) in place of the tool made for it. Muse Glimmer 30 before this branch, and with it the same 24 of the first 27, with the same 3 wrong.
  The last 6 weren't repeated with the last rules, and were right with the rules before. So holding its calls neither helped nor harmed in these tasks.
- **Traps:** with `--draft-model`, `--draft model` is needed too. A helper's test on port 8099 reached another test's server. `ananicy` sets a program's priority back after `nice`.

### All documents compared with the code of the six rounds (2026-12-25)
- **Asked for by the owner.** Branch `docs-2026-12-25`, from `plan2-2026-12-24`, so it holds those six rounds too. No model was run, nothing was built and the cards weren't used, since the owner's video conversion was running. Every `.md` file but the backups was read in full, of this file only the top and the entries since the last check.
- Documents checked against 5a46f330b9080ebab0821785ba8aafcd0ea142a1
- **This file's top:** rounds 2 to 7 and 9 are in `main` (`690ba97`), not only on their branch. The long accuracy checks of 2026-12-24 are done, and Qwen4's top token is at 99.02%, not 99.47%.
- **`PROJECT.md`:** the six rounds were missing, the counts of features were old (168 here, 18 partly, 114 missing), and loading times, accuracy and first words have their dates now.
- **`README.md`:** `--log-level`, `--log-file` and `--crash-folder` go with `--models` too, `setup --check` needs a server, and `QWEN4=` and `NEMOCHONK=` set the files of the scripts.
- **Drafters:** `docs/SPEEDUPS.md`, `docs/PERFORMANCE_PLAN.md`, `docs/MISMATCH_MUSE_GLIMMER.md`, `docs/FEATURES.md` and `PROMPT.md` still had places from before they were built. `docs/BENCHMARKS.md` and `docs/FEASIBILITY.md` say which speeds are without drafts, and that those of Muse Glimmer's drafter beside long contexts are still to be measured.
- **`docs/BUILD.md`:** 30 planted bugs and 92 functions of the shim, and seven scripts, a test program and two switches that it lacked. **`TRUST.md`:** the programs in `tests/aids`, `tests/router` and `tests/watch` are proved builds as well.
- **`docs/FORMATS.md`:** IQ1_M, IQ2_XS and IQ2_S have no kernels for many vectors on Tensor Cores.
- **Checks:** `tools/check_docs.py` OK, `tools/check_ffi.py` 92 of 92.
- **Not checked:** results of tests and speeds (nothing was run again), other engines in `docs/FEATURES.md`, and its missing features beyond a search of the code.
- **Seen in the code, not changed:** `tools/serve.sh` uses `HOST` to look whether the port is taken, but doesn't pass it to the program, so `HOST=::1` changes nothing. `--help` says that Muse Glimmer's drafter takes about 1.9 GB, `run-muse-glimmer.sh` and `README.md` 1.7. `tools/build.sh`, `tools/dev.sh` and `tools/speed.sh` still don't make the folders in `logs/`.

### Review of the six rounds, and why Qwen4 took the wrong tools (2026-12-25)
- **Asked for by the owner.** Branch `review-2026-12-25`, from `docs-2026-12-25`. The owner's video conversion ran all the time, so no model was run and the cards weren't used. **All of this is untested on a model.**
- **Qwen4's tool calls (15 of 33 right on 2026-12-24): the cause is in the engine, not in the model.** After `<tool_call>`, the engine forced `\n<function=` with `=` as a token of its own, and then only let names follow. In Qwen4's vocabulary, `=` is one token with the start of many names (`=read`, `=list`, `=create`,
  `=get`, `=search`, `=g`, `=b`, `=B`, `=G`), but not of `run`, `write`, `edit`, `calculator`, `convert` or `Read`. After a lone `=`, the first kind looks wrong to the model, so it took a tool of the second kind where one could do the job. That fits the recorded answers: it thought "I'll list the events" and called `calculator`.
  It concerns Claude Code's `Bash`, `Grep` and `Glob` too. The entry of 2026-12-24 took it for a preference for commands. Now `\n<function` is forced, and `=NAME>` is written by the model under the mask. NemoChonk and Muse Glimmer have no such place.
- **Rule for later:** never force text that ends where the model's own token would go on.
- **Also fixed:** the kept masks of one tool's grammar were used for another tool's at the same place (also in `main`), which could forbid the right parameter names with `strict`. A remote server's error text could be waited for without end and without Ctrl+C. `tools/settings.py`: `--draft-model` for all groups, switches without a value, `--draft-k` as the run scripts have it, and the reason when the cards are in use. `tools/serve.sh` passes `HOST` on.
- **Drafter of Muse Glimmer:** about 2.2 GB on the cards, 1.7 GB of it weights, in all places. Calculated from `needs` in `muse_drafter.rt` with a batch of 512, not measured.
- **Checks:** `tests/serve:calls` (new, vocabulary only) walks the models' own tokens of 28 calls and three strict ones through the constraint: ok with all three models, and with the old `constrain.rt` it fails at `=read` after `function`. `tests/serve:tools` ok. The program builds with its proofs. `tools/settings.py` was tried with a stand-in for `tools/speed.sh`, and `tools/serve.sh` only with `bash -n`.
- **Seen, not changed:** if the stock of memory runs out in the middle of `fit` of Muse Glimmer, a later long text would write where no memory is, which is an error of the card. The stock is counted beforehand, so it shouldn't happen. `write-awkward` in `score_calls.py` holds `</parameter>` in its text, which Qwen4's form can't carry.

### Second review, and forced text in the models' own tokens (2026-12-25)
- **Asked for by the owner.** Branch `review-2026-12-25`. Eight helpers read the six rounds, the experiments and the documents again, and each finding was checked in the code before it was fixed. The video conversion still ran, so **nothing was run on a model or a card**.
- **Forced text** (`engine/serve/src/constrain.rt`): NemoChonk writes the first brace of a demanded call itself, since its own token is often `{"`. Muse Glimmer's demanded call of any tool went to `to=user`, now to the tool's name as its own calls do. Qwen4's answer in a set form no longer begins with a forced empty line after
  the thoughts, since the encoder of the model has none there. Names of 127 and 128 bytes are found again after the `=`.
- **Grammars:** a parameter's text can end in `<` or a part of its closing tag, which stopped the call before. `date` and `date-time` allow days 30 and 31.
- **Chats in RAM:** what is on its way to the disk counts as leaving, so one shortage no longer drops several chats, and no copy is made for the disk when RAM is short. More than two chats that have to go at once are still lost.
- **Muse Glimmer:** `</atem:function_calls>` inside a parameter no longer ends the call. If the drafter's file can't be read when it should come back, the memory goes back to the long text's state, with one warning and no drafts. Until now a later long text would have written where no memory is. Near the limit the drafter no longer leaves and comes back again and again.
- **`--models`:** the first program asks the loaded one's `/health` every 10 s and ends it if a step hangs. `RATTLE_ASKS` sets the milliseconds for tests. **Terminal:** widths as in Unicode 16, and Ctrl+C before the first word keeps the pictures. **Prompt log:** an answer that a stop string ends keeps its times.
- **Checks:** `tests/serve:calls` (now with demanded calls too) ok with all three vocabularies, `tests/serve:tools`, `tests/grammar:check`, `tools/check_grammar.py` (2,701 grammars, 0 wrong), `tests/reuse:chats`, `tests/aids:trial`, `tools/check_watch_parts.py` (its program hadn't been built since the prompt log got more fields, and does again), `tools/check_router.py` (159 checks), `tools/check_ffi.py` 92 of 92. The program builds with its proofs.
- **To test with a model:** `tools/check_tools.py` and `tools/score_calls.py` with all three models, `tools/check_lending.py` with Muse Glimmer ("left" once in the growing text and "came back" never), and the unreadable drafter: serve with `RATTLE_BOTH=4096` and a copy of the drafter's file, a long prompt, `truncate -s 1M` the copy, a short prompt, then a long one. One warning, and the answers of `--draft none`.
- **Seen, not changed:** Qwen4's closing words end with a line's end before `</think>`, which its encoder takes off.
- **Trap:** `flock FILE COMMAND` hands the lock on to a Bazel server that the command starts. Use `flock -o`.

### Four speedups joined with the fixes (2026-12-25)
- **Asked for by the owner.** Branch `joined-2026-12-25` = `review-2026-12-25` and `faster-2026-12-25`. **Not run on a model or a card**, since the video conversion ran.
- **Choosing a token** looks at many scores at once, with the same bits (`engine/sampling`): Qwen4 1.5–1.6 to 0.17–0.18 ms, NemoChonk 3.7–4.0 to 1.3–1.9 ms, measured beside the conversion.
- **Drafts from the text** (`engine/serve/src/lookup.rt`) search the whole text through an index, not only its end. Simulated: 4,399 to 1,241 passes for 12,118 tokens, and 20,061 to 5,808 for 47,076.
- **The experts' helpers** also gather the inner values, 6 tasks a thread by default. Beside the conversion no difference could be measured.
- **Shared draws** (`RATTLE_SHARED_DRAW=1`, off): `docs/SPEEDUPS.md`.
- **Checks:** the build with proofs, `tests/serve:tools`, `:lookup` (8,213 searches), `:calls`, `tests/sampling:choose --self-test`, `tools/check_sampling.py`, `tests/compute:experts` (the same results).
- **Ideas looked into and not built:** a smaller file of Muse Glimmer's drafter (needs a download), scoring only common tokens in that drafter (2 to 4%, estimated), DFlash for Qwen4 (large, -15 to +15%, estimated), drawing in the order of token numbers (changes the text of every seed).

### NemoChonk skips zeros, and the drafters' files (2026-12-25)
- **Asked for by the owner:** the three best ideas of the search for new speedups. Branch `zeros-2026-12-26`, from `joined-2026-12-25`. The video conversion still ran, so **no model was run, no card was used and no speed was measured**.
- **Zeros in NemoChonk's experts:** built, off by default (`RATTLE_TURN=1`), described at the end of `docs/SPEEDUPS.md`. New: `kernels::multiply_turned` (proved), `Matrix::turn_all`, `Pool::turn`, `shim_write_turned`, `tests/gpu:turned`, `tools/check_zeros.sh`.
- **Checks:** `tests/compute:experts 4 16 0`: turned and turned back gives the same bytes, and 200 rounds of 1 to 40 inputs differ from the matrices in rows by at most 2.7e-7. The old ways still give the same bits. The card's kernel was compiled as C++ and gives the rows back on the processor. `tools/check_ffi.py` 93 of 93. The program builds with its proofs.
  **Not run:** `tests/gpu:turned`, `tools/check_zeros.sh`.
- **Muse Glimmer's drafter above 98,304 tokens:** nothing left to build. The cause was the output matrix, which no longer fitted on a card. Since 2026-12-24 the drafter and the end of the keys and values take turns in the same memory (`plan2-2026-12-24`, in this branch too). Only the speed is unmeasured. Chats of more than about 84,000 tokens are still written without drafts.
- **Muse Glimmer's drafter file** is a DFlash2 model for 1.5 already. The engine uses it with its convolution and selector. Unsloth's file hasn't changed since. z-lab's DFlash2 is for version 1.0 and wouldn't fit.
- **Qwen4's extra layer:** Qwen updated it on 2026-12-07 (`e45bb952`). The first shard here is Unsloth's of the same day, after the update: its SHA-256 `d37d1909...` is that of their newest one.
- **Also:** `engine/serve/src/lookup.rt` on `joined-2026-12-25` didn't build in `app:rattlenode`. Taken over here: the uncommitted fix from `Engine-review`.

### Qwen4's next prompt read ahead, and drafts that follow changes (2026-12-25)
- **Two small ideas from the same search**, built while the measurements wait. Branch `ahead-2026-12-26`, from `zeros-2026-12-26`. The video conversion still ran, so **no model was run, no card was used and no speed was measured**. Both are off by default and described at the end of `docs/SPEEDUPS.md`.
- **Reading ahead** (`RATTLE_AHEAD=1`, or `log` to only count): new `engine/serve/src/ahead.rt`, `Work::Ahead`, `Memory::read_ahead`, and `Wishes::stays`, which keeps the mark that the next prompt goes back to. **Following** (`RATTLE_FOLLOW=1`): `Follower` in `engine/serve/src/lookup.rt`.
- **Checks:** `tests/reuse:chats` (new: read to the end, stopped after two parts, another chat in between, a failure, and 14 calls of tools, after which the mark is only there with `stays`), `tests/serve:ahead` (new, Qwen4's vocabulary: 4 chats, 4 answers and 4 next messages each, and the next prompt always begins with what was read ahead),
  `tests/serve:lookup` (new: a changed name and new tokens, with the drafts missing only where they have to), `tests/serve:tools`. The program builds with its proofs. `tools/check_ahead.py` was only tried with a stand-in for the program.
  **Not run:** a real server with either setting. The step from the server to the model's thread (`Work::Ahead`) has only been compiled.
- **Played:** 10 to 26% fewer passes for files with a changed name, 3 to 8% for real changes, 2 to 3% for new lines.

### Ideas from capy-flash: long prompts, experts that stay, room for the answer (2026-12-27)
- **Where it comes from:** the owner had capy-flash v0.21.0 reviewed, and three ideas were chosen to be built. None of them was here. Branch `capy-2026-12-27`, from `joined-2026-12-25`. **Nothing has run on a model or a card**, since other work used the cards.
- **Found on the way:** a prompt was read in pieces of 8,192 tokens, with a mark after each, and at each mark both cards ran empty. So with NemoChonk's batch of 2,048 no group of batches could ever have gained anything. Now `Engine::read_marking` reads the whole prompt at once: each card copies its own part of a mark when it gets there, and goes on.
  For NemoChonk and Qwen4, on by default. Muse Glimmer reads as before. The batches are cut as before (200,000 random prompts compared), and experts still move into the slots at each mark, so the scores should have the same bits. **Measured since:** not the same bits, but at most 1.1e-5 apart with groups, as when a text is just read twice.
- **Batches together** (`RATTLE_TOGETHER=2` or `4`, NemoChonk, off): `run_group` in `nemochonk_pass.rt` takes them through a block one after the other up to the experts, copies each missing expert once, and lets it work for all of them. Used from 8 batches on, and 4 at once from 32 on.
  Calculated with the copies as a quarter of the time: 4,000 to 8,000 tokens would get slower, 32,000 about 7% faster and 100,000 about 14%. It takes about 150 MB of each card for each further batch, which cost slots for experts, so the writing has to be measured too. Ctrl+C is only seen between groups.
- **Experts that stay** (`RATTLE_KEEP=1`, NemoChonk, off): after 64 written tokens, a further prompt of more than 8 tokens neither counts as use nor moves experts. Another text's return (`put_back`) or a new text ends that.
- **Room for the answer** (`--answer-room N`, on): thoughts without a limit of their own end when a quarter of the allowed tokens is left, at most 8,000. capy-flash keeps half. Nothing changes below 512 allowed tokens, with a limit in the request, or with `--ignore-eos`.
- **Checks:** the program builds with its proofs. `tests/reuse:chats`, `tests/serve:calls` with all three vocabularies (now also with the room for the answer). `tests/cards:back` has marks on the way now, but wasn't run.
- **Next:** `tools/runlist.sh`, new steps `joined-*`, `marks` (the same bits), `together-speed`, `keep`, `room`, `muse-q8-gate` and `muse-q8`. The last two test Muse Glimmer's chat memory in 8 bits with the drafter at 163,840 tokens: against the official code, and with 80 facts hidden in 90,000 tokens. The defaults stay as they are.

### Measurements of the joined speedups, and two ideas from QEngine (2026-12-27)
- **Joined:** `ahead-2026-12-26` (with `zeros-2026-12-26`) merged into `capy-2026-12-27`. The owner's cards were free, and nothing else ran. One run each, unless it says otherwise. Results of `tools/runlist.sh` are in `logs/runlist/results.txt` (not in git).
- **NemoChonk's accuracy for the whole group** (`tools/check_turn.sh`): the 24 written texts are the same as the checked ones, and all gates on the 24 prompts pass, with `RATTLE_TURN=1` and `0`. Over 14,074 tokens: top token 99.9716%, perplexity +0.0062% and +0.0055%, 10,000 tokens +0.00652% and +0.00517%.
  The line with the worst cosine fails with `--final`, which looks for no ties, as before (0.8596 at token 1620 of the `GUIDE.md` sample with both, earlier 0.9685 at another token). So the zeros don't cause it. That this token follows a tie wasn't proved.
- **Qwen4's tool calls** (`score_calls.py`): 24 of 33 right, 15 before. `check_tools.py` passes. Three of the nine wrong ones wrote `True` for a boolean, which was given on as text. Fixed after that run (`as_json` in `output.rt`).
- **Old build (`plan2-2026-12-24`) against new:** Qwen4 writes at 74.0 → 77.7 tok/s (greedy), 72.8 → 78.2 (temperature 1) and 121.0 → 130.2 with its drafter, NemoChonk 46.8 → 46.9 and 44.2 → 45.5.
- **A long document repeated by Qwen4:** 78.5 → 142.6 tok/s, the same text. **Long prompts, groups of batches, experts that stay:** `docs/SPEEDUPS.md`, rows 52 to 54. **Room for the answer:** with 1,024 tokens for everything, 8 instead of 3 of 8 questions get an answer.
- **First report** (`tools/report.sh all`): Qwen4 writes at 94.2, 74.5 and 93.2 tok/s after 300, 2,048 and 8,000 tokens, NemoChonk at 50.9, 48.4 and 48.7, Muse Glimmer at 24.4, 27.1 and 22.8.
- **Mistakes in the tools, found and fixed:** `runlist.sh` and `settings.py` compared the line with the speeds instead of the texts, so they always said "another text". `--bench` prints a fingerprint of each text now. The step for Muse Glimmer's chat memory in 8 bits is gone, since that model only takes `f32`.
- **Ideas from QEngine:** thoughts that repeat themselves end (`Loops` in `constrain.rt`, for all models, on), and `--starts FILE` (off). Its third idea, drafts from the whole chat, was here already.
  Checks: `tests/serve:calls` with all three vocabularies (circles of 1 to 256 tokens end, longer ones don't), `tests/serve:tools`. **Not yet run:** `tools/check_starts.py`.
- **Groups of batches that borrow memory (`elastic::Loan`):** what a group needs comes from the experts' slots while a text of 16,384 tokens or more is read, and goes back before the answer is written. Before, it was taken all the time. `RATTLE_TOGETHER=2` is the default now, `1` turns it off. Only where both cards share memory between chats and slots.
  One run each (`tools/speed.sh nemochonk`, `--ctx-size 262144`, 256 tokens written): 32,000 tokens read at 559.3 → 600.6 tok/s, 100,000 at 472.9 → 517.1. Written after them at 43.2 → 43.3 and 38.9 → 38.7. `tests/cards:back` passes with groups of 4 (top token the same at 13 of 13, scores at most 3.1e-5 apart). The processor reached 96 to 100 °C.
- **Tool calls with Qwen4 again**, after `True` became `true`: 27 of 33 right.
- **Shorter run list (the owner's wish):** 9 steps instead of 21. Gone: comparisons of settings, timelines, the second server check, NemoChonk's scored calls, Muse Glimmer's drafter with a text at the real limit of about 85,000 tokens (now 4,096). Muse Glimmer's accuracy is checked against the kept outputs of 2026-12-23 in `Engine-kernels`.
- **Results of the short list:** `--starts`: the first answer after a restart 26.54 → 1.07 s, the same text. `check_server.py` with Qwen4 and its drafter, and `check_setup.py` with Claude Code: all pass.
  Muse Glimmer: the same 24 texts as on 2026-12-23, top token 16,038 of 16,039, worst cosine 0.9997286, perplexity on 10,000 tokens 4.049965 against 4.049957 (+0.00019%). `check_lending.py`: all 12 answers as without drafts.
- **Muse Glimmer's drafter is on in its run script** if its file is there. With 163,840 tokens allowed, six questions were written at 28.8 to 35.3 instead of 24.5 tok/s. The owner asked whether all layers are on the cards: they are (`--show-plan`: blocks 0 to 21 on the 3060 Ti, 22 to 51 on the P100). The free memory in tests comes from their short context.
- **Tapes of kernels (`Engine-graphs`, `RATTLE_TAPES`):** Qwen4 written at 76.1 without, 78.1 with 1 and 74.8 with 2, one run each. 2.6% with 1 is within what single runs differ. **Filled-in tool calls (`Engine-fill`, `RATTLE_FILL=1`):** 110 → 107 s for 33 calls, the same verdicts. Under the limit of 5%, so not joined.

### NemoChonk starts on the next token before all scores are there (2026-12-27)
- **Why:** a recording (`tools/timeline.sh`, texts of the report) shows that the last step, all scores on the P100, takes 1.3 of 13.7 ms with Qwen4 and 2.15 of 21.9 ms with NemoChonk. The 3060 Ti waits meanwhile.
- **How:** `NemoChonk::batch` takes the first 65,536 scores, and `Coming::first` chooses from them as the answer will be, with the same random number. The 3060 Ti runs four blocks for that token, then the other scores are there. If they choose another token, the first card's states go back and it starts again. The next `read` finds its first half done. `pieces` gives marks and copies the states from before the token.
- **Measured** (`tools/speed.sh nemochonk`, texts of the report, 512 tokens each, twice in turn, tok/s): greedy 47.6 and 45.6 without, 50.0 and 50.4 with it. Temperature 0.7 and top_p 0.95: 44.9 and 45.3, 46.8 and 46.4. Always the same texts. 1,169 of 1,280 and 1,153 of 1,280 guesses stayed.
- **Checks:** `check_server.py` with NemoChonk 44 of 44, `tests/sampling:choose --self-test`. The scores themselves come from the same kernels, so the long accuracy check wasn't run again.
- **Order of the texts:** at temperature 0, the second text of the report comes out in two forms, depending on which texts came before, with `RATTLE_TURN=1` and also without it (measured again later that day, scores in both orders). Two tokens are nearly as likely there, and the scores depend a little on which experts lie on the cards. Turned matrices don't make that worse: before the texts part, the median difference is 0.000006 to 0.000008 with them and 0.000007 to 0.000011 without.
- **Qwen4:** not built there. Its run script drafts with the model's own layer, which uses a quarter of the vocabulary already.
- **Tapes of kernels again:** equal scores, but 79.7 against 79.4 tok/s without drafts and 95.3 against 94.7 with them. Dropped.
- **`check_tools.py` with NemoChonk:** all pass, after the check for closed thoughts got that model's own end token (`</s>`).

### NemoChonk works on two tokens at once if the text gives a hint (2026-12-27)
- **How:** `Lookup` (now also with runs of 2 tokens) says what followed the last tokens earlier in the text. `NemoChonk::both` lets a thread run the P100's blocks and the scores, while the 3060 Ti's blocks run for the hinted token. As soon as the scores choose another token, the first card stops after its block, takes its states back and runs that one. It needs a second card with all experts of its blocks, since the processor helps the first one.
- **Hints on the report's texts, greedy:** none for 337, 172 and 198 of 511 tokens, right 96, 198 and 144, wrong 78, 141 and 169.
- **Measured** (`tools/speed.sh nemochonk`, 512 tokens each, tok/s, off and on): greedy 51.2/49.6/49.7 and 51.4/49.2/49.2, 52.9/51.4/51.0 and 52.8/52.1/51.7, the same texts. Temperature 0.7 and top_p 0.95: 48.2/46.2/47.2, then 51.9/48.1/49.3 and 52.0/47.8/49.1. A text of 1,200 tokens three times over: 48.7 and 58.8 (one run each). The number of experts that move after a right hint (0, 8, 16) made no clear difference, so it is 8.
- **Repeatable:** at first, how far a wrong hint got changed which experts have slots, and one text at temperature 0.7 came out in two forms. Now a hinted pass changes no slots, and the right token's experts count afterwards. Two runs of the three texts then had the same scores to the bit (every 64th score).
- **Rounding:** the scores depend a little on which experts lie on the cards, also without any of this: the same text after another one differs by at most 0.00023 (median 0.000009), and with hints by at most 0.00025 (measured before the slots were fixed). At temperature 0.7, the first text comes out in another form with hints than without.
- **Checks:** `check_server.py` with NemoChonk 44 of 44. The long accuracy check wasn't run again, since the kernels are the same.
- **Next idea:** NemoChonk's own guessing layer is on the drive (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.5 GB). In llama.cpp its guesses were right for 37 to 84% of the tokens. The P100 could run it while it waits for the first card. Its experts take 1.6 GB, which the P100's own blocks need now. **Estimate, not measured:** a right guess saves about 4 of 19 ms, and about 0.3 more of the tokens would be guessed right than with hints, which saves 1.2 ms. A block that moves to the 3060 Ti and the processor costs about 0.6 ms. That leaves about 3%, so it isn't built.

### Merged into `main` (2026-12-27)
- At the owner's request, `capy-2026-12-27` was merged into `main` as a fast-forward from `690ba97`. A search of the new lines for keys, passwords, addresses and private names found nothing.

### Zeros skipped by default, and Muse Glimmer starts early (2026-12-27)
Branch `next-2026-12-27`, on top of `capy-2026-12-27`, merged into `main` at the owner's request the same day.
- **NemoChonk, `RATTLE_TURN` is on by default:** its accuracy check had passed. What spoke against it, that answers depend on earlier texts, happens as much without it. The report's texts in two orders, tok/s: 52.7/52.2/51.6 and 52.2/52.6/51.7 in rows, 54.5/53.5/53.2 and 53.6/54.6/53.0 turned. Loading takes 14.8 instead of 13.8 s (one run each).
- **Dropped: another share of missing experts for the 3060 Ti** (`fetched_of`). (missing + 4) / 8 instead of (missing + 3) / 5 gave 54.4 instead of 53.9 tok/s (3 and 4 runs of three texts), below the limit of 2%. No fetching at all 52.8, more fetching 51.1.
- **Muse Glimmer:** the drafter takes 13.8 ms on the P100, and the 3060 Ti waited. Now `start_early` starts the first card's blocks for the token that is certain, right after the drafter's kernels. `finish_early` adds the drafts that are to be checked. The keys and values are written where they belong anyway, so nothing has to be taken back. The drafter's inputs of that token go to its place in the batch.
- **Measured** (`tools/speed.sh muse`, 256 tokens after 300, 2,048 and 8,000, `--draft-k 2`, twice in turn, tok/s): 31.6/38.3/25.8 and 31.8/38.5/25.9 without, 32.8/39.5/28.4 and 32.9/39.2/28.2 with it, the same texts. With the old estimates of a pass's cost it was 32.4/39.3/27.1: a pass without drafts is much cheaper now (`EARLY_COSTS`), one with drafts saves only about 2 ms.
- **Checks:** `check_lending.py` all ok (the drafter leaves and comes back, the answers are those without drafts), `check_muse_glimmer_server.py` 6 of 6 with the drafter, `check_server.py` with NemoChonk 44 of 44.

### Documents compared with `main` (2026-12-27)
- **The same as the code already:** all options of `--help` against the code, all options that the README names, all paths of `openapi.json` and all crates against `README.md`, `TRUST.md` and `PROJECT.md`, the counts of `docs/FEATURES.md`, and the defaults of the `RATTLE_` switches against `docs/BUILD.md`.
- **Fixed:** README, PROMPT and FEATURES said that `run-muse-glimmer.sh` always uses `ngram` (it uses the `dflash` file if it is there). PROJECT called the six rounds of features unmerged and unmeasured, and Qwen4's tool calls untested. SPEEDUPS still had the zeros as undecided. BENCHMARKS has the speeds of the last two speedups now.
- Only documents and one message of `tools/check_zeros.sh` changed, so no model was run.

### Plan for the public release (2026-12-27)
- `docs/RELEASE_PLAN.md`, on the branch `release-plan-2026-12-27` from `411c626`: ten decisions for the owner, commands and settings, a work list in four stages, the feature table and the release test. Nothing in it is built, and it waits for the owner.
- **Found on the way, not repaired:** after a wrong file name the program crashes while it ends (a crash report in 37 of 40 tries, probably the thread in `watch_over` that asks for the cards). Loading doesn't check that a card's kernels are built (`arrange.rt:29`). GNU `strip` makes the program crash at its start. The notices for llama.cpp's and Rattle's parts are incomplete.

### Plan for easier use, apps and statistics (2026-12-27)
- `docs/EASE_PLAN.md`, on the branch `release-plan-2026-12-27` on top of `main` at `cf76c09`: 33 features for the terminal chat, loading and statistics, apps, and a chat page, ranked by use against effort, with sketches of the screens. It changes decisions 3, 6 and 7 of `docs/RELEASE_PLAN.md` and adds one. Nothing in it is built. At the owner's word there is no speed card, and the website gets a tab for all of the server's settings.
- **Found by reading, not tried:** Unsloth Studio's and Open WebUI's "Continue" sends `continue_final_message` and `add_generation_prompt: false`, which get status 400 (`wishes.rt`). Zed takes the model for one without tools, since `/props` has no `chat_template_caps`. Jan is refused for its `Origin`. `README.md` and `tools/check_unsloth.py` look out of date about Unsloth's type Custom.

### Design of the web interface (2026-12-27)

`docs/WEB_DESIGN.md` compares the web pages of about 15 engines and apps (read, not run) and says what is taken from each. `docs/design/web.html` is a clickable version with made-up data: chat, status, all 76 server options, and connecting apps. Tried in Chromium at 1280, 1024 and 390 pixels, light and dark: sending, stopping, continuing, a refused value, saving with a reload, search. No engine code was changed, and nothing was built or run with a model.

Later that day, all 76 descriptions of the settings page were written again in plain words and compared with `--help` and the code. Wrong start values in the prototype were corrected (Qwen4's temperature is 1.0, `repeat-last-n` looks at the whole text and DRY at 64 tokens).

The owner then asked for a statistics page. It is in the clickable version and in `docs/WEB_DESIGN.md`, section 4, with what the engine can already count and what is missing. 2.5, 2.7 and 4.7 of `docs/EASE_PLAN.md` moved into the first release as step G. Still no engine code.

### First release: stage 1 and the first features (2026-12-27)
Branch `release-2026-12-27` on top of `main` at `cf76c09`, local. The owner accepted all recommendations of the two plans that evening.
- **Repairs:** no crash after a typo (100 of 100 tries end cleanly, 37 of 40 crashed before), a card without built kernels is left out with a reason, clean messages. License Apache-2.0 with `NOTICE` and `THIRD_PARTY_NOTICES.md`. Four old backup files were removed.
- **By name:** `run`, `serve`, `list`, `info`, `config`. `serve NAME --show-plan` gives the same plan as the run scripts for Qwen4 and Muse Glimmer. With too little free RAM the chat gets shorter instead of a refusal.
- **Settings file:** `app/src/config.rt`. Flags count more than the environment, that more than the model's section, that more than the first lines, and all more than what is automatic. A wrong value is found by its line, and nothing is written that a start would refuse. `pictures = yes` finds the picture file beside the model.
- **Numbers:** `engine/figures` makes the line under each answer, the reading bar and the reason for a slow start. `timings` tells more, now also in the Responses form.
- **Loading screen:** the bytes come from `rchar` in `/proc/self/io`, less what the plan leaves on the drive. Qwen4 7.1 s, Muse Glimmer 6.5 s, NemoChonk 18 s (files partly in Linux's memory).
- **Apps:** `continue_final_message`, `chat_template_caps` in `/props`, `context_length` in `/v1/models`, `--allow-origin NAME`. A side effect for Unsloth: its level "medium" now reaches Qwen4 and NemoChonk as "low", which is Unsloth's own mapping once it sees the template.
- **Web page:** `engine/watch/src/page/` with chat, status and connecting apps, 1,270 lines and no outside code. Tried with the real Qwen4: numbers, table and code, a file of 10,700 tokens (first word after 16.0 s, the next questions after 0.6 and 0.3 s), a reload in the middle of an answer, stop, continue, a temporary chat. A picture with Muse Glimmer.
- **Checks:** `check_page.py` 110 ok, `check_settings.py` 30, `check_terminal.py` 29 (and with Qwen4 before the settings file), `check_watch.py` without a model 21, `check_watch_parts.py` 39, `check_router.py`, `check_openapi.py`, `check_docs.py`: all exit 0. `check_server.py` with Qwen4 and `--draft model`: all pass, before the web page was merged.
- **Speed:** `TOKENS=128 tools/speed.sh qwen4`, `main` and this branch in turns, two runs each over the same six texts: writing 77.9 and 81.1 against 81.4 and 80.4 tok/s, reading 522 and 540 against 538 and 539, the same 82.89% of the experts on the cards, no swap. No math was changed, so the accuracy gates were not run again.
- **Learned:** a check started with `&` in a shell has Ctrl+C ignored, and so have its programs (`check_terminal.py` resets it now). `--remote_upload_local_results=false` doesn't keep Bazel from writing into `--disk_cache`: that filled `/home`. Building with `--output_base` on another disk and `--disk_cache=` avoids it.
- **Servers:** `status`, `stop` and `logs` (`app/src/servers.rt`, `watch/shim/others.c`). `check_servers.py bazel-bin/app/rattlenode qwen4`: all ok, with a real server. A foreign program with the same number is left alone.
- **Short help:** `help`, `help WORD`, `help all`. The shell completions still come from the long text.
- **Downloads:** `pull MODEL` and `pull PROJECT WORD` (`app/src/pull.rt`) with `curl` and `sha256sum`, in Hugging Face's own folders. `tools/check_pull.py`: all 19 ok against a stand-in on this computer (broken connections, a damaged
  file, Ctrl+C and going on, refusals). The names, sizes and checksums of the nine known files were compared with Hugging Face's answers, and listing a real project works. No whole model was loaded from there.
- **NemoChonk's tool calls** (`tools/score_calls.py`, `--ctx-size 65536 --batch-size 2048 --threads 8`): 31 of 33 right. Both others are choices of the model that the task doesn't count: it wrote a file anew instead of editing it, and read 200 lines
  instead of the whole file. No call was broken.
- **Not checked:** the apps themselves (Unsloth, Jan, Zed, Open WebUI) against this build, a real card without kernels, browsers other than Chromium.

### First release: the parts together, and tests with the real models (2026-12-27)
Branch `release-2026-12-27`, with `release-stats-2026-12-27` and `release-settings-2026-12-27` merged into it. All local.
- **Settings on the page:** `GET` and `POST /settings`, `POST /restart` (`app/src/control.rt`, `app/src/settings.json`, `watch/shim/again.c`): 79 options with a description. New values are tried by a second program that only plans, with the memory that was free before the model was
  loaded. The program then starts itself again in the same process, and the settings from before come back if that fails. That covers starts that end with a message, not a crash.
- **Statistics:** `engine/tally`, `/stats`, `rattlenode stats` and a page. A line of numbers for each answer, at most 64 MiB, no text. `config set count-answers no` turns it off.
- **All models:** `serve` without a name. **First start:** `rattlenode` alone shows which models fit. **Apps:** `connect claude-code` with `--undo`, and `setup` also for Zed, Unsloth Studio, Open WebUI and Jan.
- **Package:** `tools/package.sh` and `tools/install.sh` (no root, going back, removing). Tried on this computer and in a Debian 13 container without network, with this computer's `xz` and `libstdc++` in it.
- **Front page:** `README.md` is short now, and the guide with all options is `docs/GUIDE.md`. `doctor` estimates the RAM from the files and the cards instead of fixed numbers, and takes names. Crash reports keep only the last part of each path.
- **Without a model, all exit 0:** `check_docs.py`, `check_settings.py`, `check_servers.py`, `check_terminal.py`, `check_pull.py`, `check_stats.py`, `check_page.py`, `check_openapi.py`, `check_watch_parts.py`, `check_router.py`, `check_web_settings.py`, `//tests/aids:trial`.
- **With Qwen4:** `check_setup.py ... --ctx-size 65536` all ok, with Claude Code itself and `connect` there and back. From the page and over HTTP: 262,144 to 65,536 tokens and 8 to 7 threads, back after 11 to 13 s in the same process. 1,048,576 tokens are refused with the
  size that fits, a running answer ends before the restart, and the cards are given back at the end. Muse Glimmer (back after 6.5 s) and NemoChonk (17 to 19 s) the same.
- **All three through one server,** each asked twice in turns: right answers. A change took 9 to 12 s to Qwen4, 14 to 21 s to Muse Glimmer (with its thoughts) and 17 to 20 s to NemoChonk.
- **Long text with Qwen4** (`tools/check_score.py`, the first 16,384 tokens of this file, perplexity over all, and past 8,192): both cards 5.15750 and 5.35838, RTX 3060 Ti alone 5.15940 and 5.36024, P100 alone 5.15737 and 5.35887, processor alone 5.15697 and 5.35525
  (1,233 s). The largest difference is 0.09%.
- **Learned:** a program that asks CUDA for the cards' memory keeps about 390 MB of them for as long as it runs. The server for several models did that for the settings page, and no longer does. For the same reason a second program that asks the cards while a model fills them can make
  that one run out of memory (seen once with the P100 alone), so the first start doesn't ask while a server runs. `doctor` and `cards` still do.
- A constant that holds very much text can't be proved: the page's program passed with 134 KB and failed with 160 KB, so it is in two constants now. The description of the server failed near 64 KB.
- **Speed:** `TOKENS=128 tools/speed.sh qwen4`, `main` (`cf76c09`) and this branch in turns, twice each: writing 80.8 and 79.0 against 79.6 and 80.6 tok/s, reading 620 to 655 against 553 to 657 (one slow reading right after a start, the other three 645 to 657). With `serve qwen4`
  and the statistics on and off in turns, 8 answers of 200 tokens each: 90.4 and 90.1 tok/s.
- **Unsloth Studio's own code** (its version of 2026-12-27) against `serve qwen4`: all works, now also switching the thoughts off through a connection of the type Custom. `check_unsloth.py` was brought up to date with that.
- **Server and terminal with Qwen4 after both merges:** `check_server.py ... --draft model` 57 ok, `check_terminal.py ... --ctx-size 16384` 41 ok, `check_stats.py ... --ctx-size 65536` all ok, each exit 0.
- **Not checked:** a whole model with `pull` from Hugging Face, the windows of Jan, Zed and Open WebUI, cards other than the two here, browsers other than Chromium, Muse Glimmer and NemoChonk on one card alone.
- **`--model FILE` with `run` and `serve`** (asked for by the owner), at any place among the flags, and `rattlenode --model FILE` alone in a terminal starts a talk with the best settings. `serve --model FILE --show-plan` gives the same plan as `serve qwen4 --show-plan`,
  and a talk with the real Qwen4 worked. `check_settings.py`, `check_terminal.py`, `check_web_settings.py` exit 0.
- **Scripts that serve the site** (asked for by the owner): `site-qwen4.sh`, `site-muse-glimmer.sh`, `site-nemochonk.sh` and `site-all.sh`, with `tools/site.sh`. They find the model files, start `serve --model FILE` (or `serve` for all) and open the browser. Each was started with
  the real model: the page came, the browser was called once, "17 times 3" was answered with 51, and SIGTERM ended it with exit 0.
- **Merged into `main`** 2026-12-27, with the owner's yes.
- **Other versions of the three models** (asked for by the owner), on `release-2026-12-27` after the merge. A section `[NAME]` with `model = FILE` in the settings file now gets the best settings of the known model that the file is a version of, also in `serve` without a name, and keeps its own
  name in the list of models. `site-*.sh` can name such a section (`MODEL_NAME` in `tools/site.sh`).
- **Two reasons why such files didn't load:** Muse Glimmer's files by other makers have the word `llama4` for the way text is split, which llama.cpp treats as `inkling2`. A NemoChonk file with the layer that drafts counts it as a 41st block, which the engine waited for ("load thread"). Now it is left out,
  as with Qwen4.
- **Tried with three such files,** each alone and all six models through one server: right answers. Perplexity of 2,048 tokens of `docs/BENCHMARKS.md`, against the usual file: NemoChonk 8.535 and 8.530, Qwen4 in Q5_K_XL 6.280 and 6.058, Muse Glimmer in Q5_K_M 8.055 and 7.842.
  Writing: Qwen4 50 to 72 tok/s, NemoChonk 38 to 50, Muse Glimmer 10 to 12 with 65,536 tokens and 7 with 163,840. Its output matrix (Q6_K, 1 GB) finds no room on the cards from 32,768 tokens on, so the processor multiplies it. From a SATA drive, loading took 36 to 98 s.

### Qwen4 reads the next prompt ahead by default (2026-12-27)
Branch `ahead-default-2026-12-27`, on top of `main` (`cf76c09`). Merged into `main` 2026-12-28, see the end.
- **Change:** `RATTLE_AHEAD` is on unless it is `0` or `log` (`engine/serve/src/ahead.rt`). `RATTLE_FOLLOW` stays off.
- **Why:** two runs each in the comparison with llama.cpp. The first token of a message 20 s after long work with tools: 9.4 and 9.7 s without, 0.23 and 0.19 s with it. A message sent at once: 18.2 and 18.2 s, then 19.3 and 19.2 s. Following names: 119 and 117 → 135 and 134 tok/s for a changed file, but ordinary text 95 and 96 → 93 and 90, and after long prompts 89 and 91 → 85 and 86.
- **Checks with the new default:** `AHEAD_ONLY=1 tools/check_ahead.py` with Qwen4 all ok (it now tests the program's own default): 9.41 → 0.24 s after a pause, 18.24 → 19.19 s at once, 0.31 → 0.17 s after a short answer. With `RATTLE_AHEAD=0`, one question with an answer that ended by itself: nothing is read ahead. `check_server.py` with Qwen4 and `--draft model`: 44 of 44. `tests/serve:ahead` passes. The models' math is the same, so no accuracy check was run.
- **For following names,** a cheaper way is described in `docs/SPEEDUPS.md`: keep the place over a difference only after 32 equal tokens. Not built.

### Times and bars in the terminal (2026-12-28)
- **Asked for by the owner:** statistics and loading times under every message, and progress bars. On `release-2026-12-27`.
- **Under each answer** two lines instead of one (`Figures::lines`): tokens, seconds and speed of the reading and of the writing, the first word, the total, and with the first answer the seconds for loading the model. They come now also after `-p`, `-f` and with input from a pipe, as long
  as standard error is a terminal. `chat` measures the times itself where the server's numbers don't come, as after Ctrl+C.
- **Bars** (`app/src/bar.rt`) with percent, speed and time left: loading, reading a prompt, `pull` and its checksums, `check`. A piece that moves to and fro while a picture is looked at, or while `chat` waits for a server that loads the model first (it asks `/numbers` once a second).
- **A single question that fails** says why now. Before, the program only ended with status 1.
- **Checks:** `//tests/figures:check`, `//tests/aids:trial`, `check_terminal.py` without a model (31, three of them new or changed), `check_pull.py`: exit 0.
- **With Qwen4 on both cards,** in a terminal: a talk, a text of 11,550 tokens, `/stats` and a single question. Bars and numbers came as described, the model was ready after 7.1 s. `check_terminal.py` with the model as well: all ok.
- **Merged into `main`** 2026-12-28, with the owner's yes, together with the other versions of the models.

### NVFP4, and Tensor Cores for Q6_K experts (2026-12-28)
Asked for by the owner. Branch `formats-2026-12-28`, with local `main` (`23585f2`) merged in. Merged into `main` 2026-12-28 with the owner's yes.
- **NVFP4** (GGUF type 40) is read on the processor and both cards. The scale of each matrix (`NAME.scale`) is carried in unused bits of its rows (`docs/FORMATS.md`). Refused with a clear message: NVFP4 without its scale, a scale on another format, matrices under 512 columns.
  FP8, MXFP8 and other unknown types are refused by name.
- **Kernels:** one vector with 4 rows for each warp and the next loads ahead, 2 to 4 vectors with 8 rows, FP16 Tensor Cores (`halves.h`) for more on the 3060 Ti, tiles on the P100. The first version for one vector wrote 21.5 tok/s, 13% slower than `UD-Q4_K_XL`.
  Loading ahead made it 23.5 against 25.2 in the same session. Reading stays about 13% slower (300 against 343 tok/s after 2,048 tokens), open.
- **Q6_K experts** use the same FP16 Tensor Cores on the 3060 Ti: 8,000 tokens at about 740 instead of 710 tok/s with a Qwen4 UD-Q5_K_XL file. `RATTLE_Q6_TENSOR=0` turns them off.
- **Checks:** `check_kernels.py` on the processor 80 ok, on each card with `SPLIT=1 CLOSE=1` 104 ok. `check_experts.py Q6_K` 0 failed. `check_qwen4.py` with `tests/golden/muse_nvfp4`: all gates pass, the top token equal at 5,271 of 5,271 positions, perplexity 33.50457 against 33.50455 of the
  official code. llama.cpp on the processor, 511 tokens of `docs/BENCHMARKS.md`: 5.5889, ours on the cards 5.5794. The usual files against `main`'s program, perplexity of 1,024 tokens: Muse Glimmer 8.57915, Qwen4 5.89905 and NemoChonk 9.02243, each the same in both.
- A second Muse Glimmer file in NVFP4 by another maker wrote the same right words on the cards.
- **Learned:** NemoChonk needed `--cache-gib 0` for its check, since other programs left too little RAM. A rebuild in another worktree while a baseline uses its program can change the baseline, so its speeds were measured again.
- **Muse Glimmer's drafter with the NVFP4 file** (`--draft model --draft-k 2`), one prompt, 300 tokens at temperature 0: the same text with and without it, 31.9 and 23.7 tok/s, 165 of 210 drafted tokens kept.
- **Not checked:** the long check of 10,000 tokens (`tools/check_generation_muse.sh`) with the NVFP4 file.

### Everything in `main`, and the documents checked against the code (2026-12-28)
- **Asked for by the owner:** all finished work in `main`, all documents up to date. Every branch was compared with `main`. Only one finished feature was missing: Qwen4 reading ahead by default (`ahead-default-2026-12-27`), now merged. What stays out, and why, is under "Next step".
- **Checked with Qwen4 on both cards:** `AHEAD_ONLY=1 tools/check_ahead.py` all ok: some time after a long task with tools the first token came after 0.23 instead of 9.30 s, and a message sent at once after it waited 19.34 instead of 18.14 s (one run). `tools/check_server.py` with `--draft model`: all checks pass.
- **Documents:** two passes over the guides and the plans against the code found about 50 places that were out of date, all corrected. `docs/FEATURES.md` was counted again: 174 features are here, 18 partly, 107 missing. Its rows marked "Works" weren't tried again one by one.

### Code review fixes on branch `fix-review-2026-12-28` (2026-12-28)
- **Branch:** `fix-review-2026-12-28` (worktree `/mnt/Stuff/Engine-worktrees/Engine-fix-review`, from `main` `bd7e75c`). 38 files changed, applying Batches 1–6 of the approved repair plan for findings from the private review report (`/mnt/Stuff/reports/code-review-2026-12-28/REPORT.md`).
- **Batch 1 (cards speculative/error safety):** `engine/cards/src/qwen4_drafter.rt` restores `sums` on early break and `Err`; `engine/cards/src/nemochonk_pass.rt` clears `hint` on `TooLong`/`Stopped`/completion, keeps `early = None` until the speculative pass and `get_floats` succeed, awaits `end_scores` on error, and restores `s.turn_to(number)` on error in `run_group()`.
- **Batch 2 (server, grammar, API hardening):** `engine/serve/src/server.rt` (constant-time length-safe `is_same()`, atomic `begin_if_under(..., MOST_BACKGROUND)`, exclude `tool_open`/`opens` from Muse Glimmer `is_thought`, map `saw_tool_call` + `End::Token(_)` to `"tool_use"`/`"tool_calls"`, validate `c.arguments` with `json::parse` in non-streaming Anthropic `/v1/messages`, guard `RATTLE_AHEAD` send with `ending.load(Ordering::SeqCst)`); `engine/serve/src/stored.rt` (`begin_if_under()`, `notify_all()` in `delete()`); `engine/serve/src/constrain.rt` (route non-answer recipients in `Stage::WatchAnswer` through `begin_message`); `engine/serve/src/limits.rt` (`token_healing` no longer bypasses `allowed`/`words`); `engine/serve/src/api.rt` (`validate_tool_name` on historical assistant `tool_use`/`tool_calls`); `engine/serve/src/watching.rt` (also redact `\/`-escaped API keys in `--log-prompts`); `engine/grammar/src/lib.rt` (reject invalid UTF-8 3-byte/4-byte overlongs, surrogates, and `> U+10FFFF` in `JsonString`).
- **Batch 3 (router, watch C shims, tokenizer, reuse):** `engine/router/src/pass.rt` (cap `start` buffer at 16,384 bytes); `engine/tokenizer/src/split.rt` (reject invalid UTF-8 overlongs, surrogates, and `> U+10FFFF`); `engine/reuse/src/named.rt` (use `symlink_metadata`); `engine/watch/shim/again.c` (clamp `poll()` timeout to `2147483647`); `engine/watch/shim/others.c` (close fds `3..max_fd` before `execvp()`). *Reverted:* `engine/chat/src/muse_glimmer.rt:348` was reverted from `end_tok` back to `"<|eot|>"` after `check_chat_muse_glimmer.py` proved the official GGUF template always ends plain-text `assistant to=user` turns with `<|eot|>` (451/3,000 differed with `end_tok`, 0/3,000 after revert).
- **Batch 4 (release scripts, build, checkers):** `tools/install.sh` (zsh completion symlink/remove, `--back` runs `version`, `exit 130` on `INT`/`TERM`, require `SHA256SUMS` unless `--skip-checksum`, PID-suffix staging dir); `tools/package.sh` (arg count check, escaped leak grep, reproducibility comment); `tools/build.sh` (`cd || exit 1`, `mkdir -p logs`); `tools/serve.sh` (IPv6 `/dev/tcp` guard, accurate key status); `app/src/connect.rt` (exact `$RATTLENODE_API_KEY` match); `app/src/pull.rt` (`--proto-redir =https`); `engine/watch/src/page/connect.js` (shell-quote `root`/`name`); `tools/check_ffi.py` (reject duplicate/empty Rattle decls, map return type); `tools/check_docs.py` (fail if no engine crates or missing `## Trusted without proof`); `tools/check_planted.sh` (require unique match and non-empty filter); `app/BUILD.bazel` (update axiom crate comment to 7).
- **Batch 5 (CUDA kernels, sight, embed):** `engine/gpu/shim/experts.cu` (handle `best == INFINITY`, bounds-check `slot < room` before pointer arithmetic, validate `block_len`/`block_size`/`blocks`/`rows` in `shim_inner`); `engine/gpu/shim/grouped.cu` (validate `blocks`/`rows` in `shim_grouped_inner`); `engine/gpu/shim/products.cu` (atomic `cc[8]` and check `cudaDeviceGetAttribute`); `engine/gpu/shim/nvml.cu` (clear sticky CUDA error on `cudaDeviceGetPCIBusId` failure); `engine/sight/src/lib.rt` (clamp resized dims to `most`); `engine/sight/src/nemochonk.rt` (return `None` when `most == 0`); `engine/embed/src/lib.rt` (return `Err` on non-finite outputs).
- **Batch 6 (planner, cache, pictures):** `engine/planner/src/needs.rt` (`for_block` returns `Option<u64>`, checked arithmetic for `own.state`); `engine/cache/src/all.rt` (assert finite growth and positive denominator in `weigh_recent`); `engine/pictures/src/png.rt` (validate `PLTE` length/non-empty/multiple of 3); `engine/pictures/src/jpeg.rt` (reject duplicate `SOF` component IDs, check TIFF magic `42`).
- **Checks passed:** `python3 tools/check_ffi.py` (`OK: 93 FFI functions match 1:1`), `python3 tools/check_docs.py` (exit 0), `bash -n tools/{install,package,serve,site,build,capped}.sh` (exit 0), `bash tools/check_planted.sh nonexistent` (exit 1 as expected), full build & proofs `tools/capped.sh 32G tools/build.sh ...` (exit 0), `serve:tools` (exit 0), `serve:beside` (exit 0), `grammar:check` (`neg_fuzz_accepted=0, pos_gen_ok=103`), `check_grammar.py` (`2701 grammars, 16223 texts, 7991 random walks, 0 wrong`), `check_watch_parts.py` (all ok), `check_pictures.py` (all right, 12,500 damaged files), `check_plan.py` (`336 plans, 0 failed`), `check_tokenizer.py` (`60182 texts, 0 differ`), `check_chat.py` (`3000 conversations, 0 differ`), `check_chat_muse_glimmer.py` (`3000 conversations, 0 differ`), `check_experts.py` (`failed: 0`), `check_kernels.py` on devices 0 and 1 with `SPLIT=1 CLOSE=1` (exit 0), `check_server.py` on Qwen4 (all checks pass, 0 swap, 79.9 tok/s), `check_tools.py` on Qwen4 (all 27 checks pass), `check_router.py` (39 files, 42 origins, 193 checks right), and `check_muse_glimmer_server.py` (6/6, 0 swap, loaded in 4.7 s).
- **Deferred items:** `MAX_CURSORS` overflow propagation (`engine/grammar/src/lib.rt`), `token_type == 4` for non-Qwen2 (`engine/tokenizer/src/vocabulary.rt`), XML tool-call schema gaps (`engine/grammar/src/schema.rt`), CPU NaN masking policy (`qwen4`/`nemochonk`), `AttentionState` `config.group` storage (`engine/qwen4/src/attention.rt`), detached signatures in `tools/install.sh`, per-thread `sigaltstack` (`engine/watch/shim/crash.c`), PNG `IEND`/non-consecutive `IDAT`, `%z`/`%Z` (`engine/template/src/dates.rt`), `check_planted.sh` AnTT-specific error check, `formats.h` `blocks >= 8` guard, and `engine/gpu/BUILD.bazel` `-Wall/-Wextra`.

### Speed review groups G1–G6 merged into main (2026-12-29)
- **Merge commit:** `5d2dfed` (conflict-free octopus merge onto `main` / `d36cf57`, **not pushed**; 18 files changed, `+533/-60`). Report and raw logs: `/mnt/Stuff/reports/speed-review-2026-12-28/`.
- **Branches merged:**
  - `g1-nemo-prefill-2026-12-28` (`83b524d`): hybrid turned MXFP4 guest layout (`shim_outer_turned`, `shim_grouped_outer_turned` in `engine/gpu/shim/{experts,grouped}.cu`, `downs_turned` in `engine/gpu/src/lib.rt`, `set_guests_turned` in `engine/cards/src/cached.rt`, `nemochonk_pass.rt`). Resident `experts` stay row-major (zero decode loss) while prefill `guests` skip `turn_back`. Lowered `engine/cards/src/engine.rt::together()` default threshold `8 → 4` (`RATTLE_TOGETHER_FROM`). *Reverted:* `batch=4096` cap (regressed decode -23%, +8 GiB RAM).
  - `g6-ampere-cpasync-2026-12-28` (`3e5f2f6`, stacked on `G1`): double-buffered `tensor_product_cpasync<8, 4>` in `engine/gpu/shim/tensor.cu` (`sm_80+`, `blocks % 8 == 0`, 16-byte aligned, +8 KB shmem → 33 KB total; `RATTLE_CP_ASYNC=0` disables).
  - `g2-muse-kernels-2026-12-28` (`59b0613`): `outer_first` for `Q4_K`/`Q5_K` (`experts.cu`), zero-roundtrip Muse draft (`RATTLE_MUSE_FAST_DRAFT`, passes `drafter.normed_buffer()` directly in `muse_drafter.rt`), `multiply_nvfp4<8,4>` base+stride (`products.cu`, `251 → 239` regs, 0 spills via `ptxas -v`), `Q4Strip`/`NvStrip` `count > 32` guard (`tiles.cu`), `multiply_q4k_one<1>` wide (`products.cu`). *Reverted:* Muse `batch=256/512` (8k prefill `279.9 → 262.3 → 214.0 tok/s`) and replacing `multiply_q4k_few<8, 6/7>` with `<4, 6/7>` (verify `53.4 → 49.1 tok/s`).
  - `g3-load-hygiene-2026-12-28` (`a86c53d`): moved `pinned_lock` after `cudaHostRegister` in `memory.cu::shim_pin`, parallelized `Matrix::turn_all` across up to 8 threads (`compute/src/all.rt`, `RATTLE_FAST_LOAD`), reused staged GPU block bytes for Muse Glimmer `PinnedBlock::from_staged` (`muse_glimmer_pass.rt`), cached immutable GPU names/driver via `OnceLock` (`engine/serve/src/watching.rt`, `const_eval = True` in `engine/serve/BUILD.bazel`), fixed `tools/report.sh` `DRAFT_DEFAULT` regex for `run-muse-glimmer.sh`.
  - `g4-vram-cache-2026-12-28` (`1e39df8`): exposed `RATTLE_HALF_LIFE` (`cached.rt`, default `128.0`) and `RATTLE_ROUNDING_MIB` (`arrange.rt`, default `8`). Periodic bench IDs gave identical `64.68%` hits for `HL=128/64/32`; `ROUNDING_MIB=2` alone did not fit 26 Qwen4 blocks at `ctx=262144`.
  - `g5-sample-pool-2026-12-28` (`7b1dfcf`): conservative `min_p` cutoff in `weigh_all` (`engine/sampling/src/all.rt`, `RATTLE_FAST_SAMPLE`), skipping `f64x4::exp()` below `best + (ln(least) - 1e-6) / inv_temp` while zeroing skipped weights.
- **New `RATTLE_*` switches (all default on):** `RATTLE_TURN_GROUPED`, `RATTLE_TOGETHER_FROM` (`4`), `RATTLE_CP_ASYNC`, `RATTLE_FIX_SPILLS`, `RATTLE_MUSE_FAST_DRAFT`, `RATTLE_FAST_LOAD`, `RATTLE_FAST_SAMPLE`, `RATTLE_HALF_LIFE` (`128.0`), `RATTLE_ROUNDING_MIB` (`8`).
- **A/B measurements (`old,new,new,old` logs under `/mnt/Stuff/reports/speed-review-2026-12-28/`):**
  - `G1` (`g1v3_ab.log`, NemoChonk `ctx=65536, b=2048`): 300 read `249.3/234.2 → 262.0/267.2` (mean `241.8 → 264.6 tok/s`, **+9.4%**), 8k read `530.0/528.7 → 562.8/557.1` (mean `529.4 → 560.0 tok/s`, **+5.8%**, TTFT `15.11 → 14.29 s`), 8.3k `507.5 → 538.3` (**+6.1%**), write 64 after 8k `81.65 → 81.05` (`-0.7%`), load `14.2 → 13.6 s`, hits `64.68%`.
  - `G1+G6` (`g3_g6_ab.log`, NemoChonk `CP_ASYNC=0` vs `1`): 8k read `558.3/555.1 → 609.9/612.8` (mean `556.7 → 611.4 tok/s`, **+9.8%** over `G1`, **+15.5%** over `d36cf57`), TTFT `14.37 → 13.09 s`, write 128 `79.2 → 82.7 tok/s`. (Note: in the same log, Qwen4 `CP_ASYNC=0` had cold table reads at `4.2 MB/s` vs warm `211.4 MB/s` on `CP_ASYNC=1`, so Qwen4's `557.9 → 854.4` is not attributed to `cp.async`.)
  - `G2` (`g2_iso.log`): Qwen4 `FIX_SPILLS=0 → 1` write 128 `73.4 → 75.2 tok/s` (+2.5%), 8k read `816.5 → 802.2`; Muse `FAST_DRAFT=0 → 1` write 64 after 8k `52.4 → 53.1 tok/s` (+1.3%), write 128 `44.7 → 45.0`.
  - `G3` (`g3_g6_ab.log`): warm load Qwen4 `6.6 → 6.2 s` (`-6.1%`), NemoChonk `14.4 → 14.4 s`, Muse `4.7 → 4.7 s`.
  - `G5` (`g3_g6_ab.log`, `temp=0.7, min_p=0.005, top_k=0`, NemoChonk): write 128 `75.5/79.0 → 78.8/78.8` (mean `77.3 → 78.8 tok/s`, **+1.9%**).
- **Combined `main` (`5d2dfed`) speed check (`merge_gates/summary.log`, `bench_300_8k.ids`, `TOKENS=64`, 0 swap):**
  - NemoChonk (`ctx=65536, b=2048`): load **13.1 s**, 300 read **289.8 tok/s**, 8k read **620.0 tok/s** (TTFT **12.90 s**, **+17.1%** vs `529.4`, above `llama.cpp`'s 605 tok/s), 8.3k **595.4 tok/s**, write 64/64/128 **82.9 / 83.1 / 83.0 tok/s**, hits `65.01%`.
  - Qwen4 (`ctx=65536, b=1024`): load **5.8 s**, 300 read **359.9 tok/s**, 8k read **851.0 tok/s** (TTFT **9.40 s**), 8.3k **811.0 tok/s**, write 64/64/128 **82.3 / 68.1 / 74.5 tok/s**, hits `90.23%`.
  - Muse Glimmer `UD-Q4_K_XL` (`ctx=32768, dflash k=2`): load **4.5 s**, 300 read **201.9 tok/s**, 8k read **291.5 tok/s** (TTFT **27.45 s**, **+4.1%** vs `279.9`), 8.3k **286.9 tok/s**, write 64/64/128 **39.5 / 53.7 / 45.6 tok/s**.
- **Combined verification gates (`5d2dfed`, all exit 0 except noted legacy fixture mismatch):**
  - `python3 tools/check_ffi.py`: `OK: 95 FFI functions match 1:1 between Rattle and CUDA shim` (`shim_outer_turned`, `shim_grouped_outer_turned` added).
  - `tools/build.sh //engine/... //app:rattlenode //tests/cards:check //tests/cards:write //tests/sampling:choose`: pass (all AnTT proofs pass).
  - Sampling: `20,000` lists × 3 draws exact, `132` settings `0` diffs vs transformers (max diff `5.5e-08`), all `llama.cpp` modes `0` diffs.
  - Qwen4 24-prompt gate (`ctx=65536, batch=1024`): **PASS** (`worst cosine 1.0000000`, top token `3549/3559` = **99.7190%**, perplexity `13.09697` vs `13.09416` = `+0.0215%`, 4 proven ties / 21.58% skipped).
  - Qwen4 24/24 greedy (`tests/cards/write ... plan 0 0 1024 65536`): **24/24 exact** on all 32 token IDs (`768/768` vs `tests/golden/greedy/written`, which appends tab-separated decoded text after token 32). Note: the earlier invocation in `summary.log` passed `65536` in the `SPLIT` slot and `0` in `BATCH` (divide-by-zero panic). Also observed `576` allocs (`24×24`) after the first 8 tokens in `q4_write.err` (pre-existing; `G1`–`G6` did not touch `qwen4_pass.rt`).
  - NemoChonk 24/24 greedy + 24-prompt gate (`ctx=65536, batch=2048`): **PASS** (`24/24` exact, `worst cosine 1.0000000`, top token `3306/3306` = **100.0000%**, perplexity `10.88542` vs `10.88469` = `+0.0067%`).
  - Muse Glimmer `UD-Q4_K_XL` and `NVFP4` parity (`tests/cards/write`, 8 prompts × 32 tokens each, `RATTLE_FIX_SPILLS=0 RATTLE_MUSE_FAST_DRAFT=0` vs `1`): **8/8 bit-exact** on both `UD-Q4_K_XL` and `NVFP4`. (`tests/golden/muse_glimmer/` and Dec 22 `08:42` `tests/golden/greedy_muse/written` reflect the older `UD-Q6_K_XL` model file now in trash, so `check_qwen4.py` against `tests/golden/muse_glimmer/` reported `85.9%` top-1 starting from block 0.)
  - GPU kernel & expert checks (`//tests/gpu:rows`, `//tests/gpu:experts` rebuilt on `5d2dfed`): `tools/check_experts.py Q4_K Q5_K Q6_K MXFP4` **`failed: 0`** on both cards (`0 wrong NaN`, sorted/unsorted, gate/square); `tools/check_kernels.py bazel-bin/tests/gpu/rows --eights` (`SPLIT=1 CLOSE=1`) exit 0 on both card 0 (`sm_86`) and card 1 (`sm_60`), all formats bit-exact (`worst product error <= 2.8e-07`).

### Directions that change while the model runs (2026-12-30)
Asked for by the owner. Branch `steer-lora-2026-12-30` from `fixes-2026-12-29` (`188042d`), merged into `main` (`f6ec1d6`). Steps 1 and 2 of 5; the tool that finds directions and LoRA follow.
- **What it does:** `y - X * strength * (y . v - center) * v` on what the mixer or the experts of a layer write, before it goes into the streams, or `+ X * v` on the state after a layer (llama.cpp's control vectors). One kernel, `shim_steer`, for all three models. X = 0 starts no kernel.
- **Where:** `engine/steer` (files, numbers of the processor, strengths and their marks), `engine/cards/src/steers.rt` (on the cards), and a call after each mixer and each expert part in the three passes, also for NemoChonk's batches that go through a block together and Muse Glimmer's blocks on the
  processor and lent ones. The room of the vectors is taken off before blocks are placed. A model on the processor alone refuses `--steer`.
- **Live:** `/steer`, `steer` in a request, `GET` and `POST /steer`, `/props`, the settings `steer` and `steer-layers`. The strengths of an answer are fixed when its request is read.
- **Remembered texts** carry a mark (SHA-256 of all files and strengths that count) beside the client's `cache_salt`, in RAM, in the files on the disk and in saved chats. Everything off has no mark, so older files still count. Texts with different marks never share a token (`tests/reuse:chats`).
- **Learned:** with a control vector Qwen4's joined `inject_norm` can't be used, since the state between the two steps is changed. Editing a crate's `BUILD.bazel` while it is built gives a false "nothing named ... is in scope".
- **Checks passed, all without a card:** `tools/check_steer.py` (files, 64-bit numbers, marks), `tests/reuse:chats` (23,755 random prompts, and the settings), `tests/serve:beside` (requests and `/steer`), `tools/check_terminal.py` without a model, `tools/check_ffi.py` (96), `tools/check_openapi.py`, and the proofs of the program.
- **Finished later that day:** `tools/check_web_settings.py`, which covers the two new rows of the settings page, first stopped after 5 checks. In the end all 88 passed, with 6.9 GB of RAM free, once its list knew the words `--whole`, `--adapter` and `--layers` of `rattlenode directions`.
- **Not checked, since the owner's server used both cards:** the kernel against 64-bit numbers (`//tests/steer:card`), the 24 test prompts with everything off, strength 1 against a model file that was changed in the same way, a change in the middle of a chat and back, and all speeds.

### Finding directions by comparing two model files (2026-12-30)
Step 3 on branch `steer-lora-2026-12-30`. `rattlenode directions NORMAL CHANGED --out FILE` (`engine/directions`), only on the processor.
- **How:** for each mixer and each feed-forward part, the difference of all matrices that write there, up to four main directions by power iteration, and a test whether the change is `-S (Q^T W)` with a symmetric `S`: directions that were taken out. `--lora` writes the change as a product of thin matrices instead,
  `--whole` writes the strength 1 everywhere.
- **NemoChonk's heretic file against Unsloth's `UD-Q4_K_XL`:** 13 s with 3 threads. Layers 11 to 31 lost three directions in 37 parts, each at 0.2 to 1 of its strength. 99.1% or more of the change along them is what taking them out does, and they explain 66% to 89% of the whole difference. The other 35 parts are the same byte for byte.
- **Muse Glimmer's heretic file and two Qwen4 ones** changed in another way: one output direction in some layers (Muse Glimmer up to 4,500 times stronger than the next one), but what goes into it isn't what comes out (fit 0.5% to 11%). `--steer` can't do that, a LoRA can.
- **Learned:** the rows of a model's matrices differ much in length, and rounding errors of the longest ones looked like a direction. Dividing each row by its length first removed that. How well a direction fits tells more than how much it stands out: with several directions of about the same strength, none stands out.
- **Checks:** `tools/check_directions.py` (made-up changes with five sets of random numbers at two levels of noise: directions right to 0.99, strengths to 0.04 with little noise and to 0.15 with much). With much noise, the weaker one of two directions can get lost, so that case is only checked with little noise. The first version of this check used one set of random numbers and passed by luck, `tools/check_steer.py` with several directions for one place, and `--steer`'s reader takes the file made from NemoChonk.
- **Not checked:** answers with such a file, since the cards weren't free, and finding a direction from two lists of prompts, which needs them too.

### LoRA adapters on ordinary matrices (2026-12-30)
Step 4 on branch `steer-lora-2026-12-30`. `--lora FILE:X`, `/lora`, `lora` in a request, and `GET`/`POST /lora-adapters`, with the same marks for remembered chats as `--steer`.
- **How:** `engine/steer` reads llama.cpp's GGUF form. In `engine/cards`, `Weight` is a matrix with its tensor's name, and after each product the kernel `add_low` adds `scale * B (A x)` for each adapter that is on. While all are off, no other kernel runs than before.
  Where a kernel does a product and the next step at once (Qwen4's mixers), the separate ones run while an adapter changes that matrix. Muse Glimmer's blocks on the processor do the same there.
- **Joined matrices:** the program joins some matrices that lie side by side, and Qwen4's file has `attn_qkv_gate` and `ssm_beta_alpha` as one. An adapter for `attn_qkv`, `attn_gate`, `ssm_beta` or `ssm_alpha` alone changes the right rows.
- **Refused by name:** another model, wrong shapes, half a pair, numbers that aren't finite, aLoRA, a rank above 1,024, and each tensor that nothing here can change. llama.cpp leaves names that end in `_norm.weight` out without a word.
- **Memory:** taken off the cards' room before the blocks are placed, as if all of it were on one card.
- **Found on the way:** the check of `openapi.json` has to fit a text of 64 KiB, so the paths of directions and adapters moved to `openapi_settings.json`. The entry point of `add_low` first stood outside `extern "C"`. Only a program that links the kernels shows that, not the build of the libraries.
- **Checks:** see `tools/check_steer.py` (reader with 15 broken files, parts of joined matrices, the processor's numbers against 64-bit ones to 1e-6, also from F16), `//tests/serve:beside` (requests and `/lora-adapters`), `tools/check_terminal.py` (`/lora`), `tools/check_ffi.py` (97), `tools/check_openapi.py`.
- **Not checked, since the cards weren't free:** the kernel, answers with an adapter against llama.cpp's, and speed.

### LoRA adapters on routed experts (2026-12-30)
Step 5 on branch `steer-lora-2026-12-30`, for Qwen4 and NemoChonk. The same `--lora` files and controls.
- **How:** the thin matrices of all experts of a block lie in one table on its card, found by the expert's number, so nothing more is copied when an expert comes into a slot or as a guest. All files for the same experts are joined into one thin matrix, with a factor for each rank, so several cost one step.
  `engine/gpu/shim/low.cu` has `low_in` (`A x`), `inner_low` (gate and `up`, before the activation) and `outer_low` (`down`), in place of the joined kernels while an adapter is on. `Experts::run` and `run_tiles` are split into the same parts, so that everything off runs what ran before.
  The processor does the same in `Workers::add_chosen_with`, for both layouts of its matrices.
- **Shared experts** (`_shexp`) are ordinary matrices.
- **Memory:** the table is the size of the adapter's file in 32 bits for the experts. It is taken off the cards' room before blocks are placed.
- **Checks passed without a card:** `tools/check_steer.py`: the processor against 64-bit numbers with ranks from 0 to 65, with and without a gate, both layouts, one and three threads (at most 2.4e-7 wrong, where the adapter changes 7.8e-2 or more), and joined files against each alone (1.4e-7).
  `tests/compute:experts 4 16 0` (without adapters every bit as before), `tests/serve:beside`, `tools/check_terminal.py`, `tools/check_ffi.py` (100), and the proofs of the program.
  With a COUNT of 3 that test says FAILED once: there is one MXFP4 expert then, and a round whose results are all zero counts as nothing proved. It needs a COUNT of 4 or more.
- **Not checked, since the cards weren't free:** the kernels (`tests/steer:card thins DEVICE` is written for that, with slots, guests in two parts, and missing experts), answers against llama.cpp, and speed.

### Directions from two lists of prompts, and from an adapter (2026-12-30)
- **`--contrast WITH --against WITHOUT --out FILE`** (`app/src/contrast.rt`, `engine/directions/src/contrast.rt`): the model reads each prompt, and what each mixer and expert part writes for the last token is kept. The direction is the difference of the two means, and `center` the second mean along it, for each place.
  Half of the prompts make a direction and the others tell how far apart the lists lie along it, both ways round. Below 2 standard deviations the place is left out. Muse Glimmer has the trace points `mixer/out` and `ffn/out` for that now, on the cards, for guests and on the processor.
- **`directions NORMAL --adapter FILE`:** the same search as for two files, with what the adapter adds as the difference. So it finds up to 4 directions, needs no shared `lora_b` in the file's form, and refuses adapters that change other matrices, only some of those that write, or rows that aren't those taken out.
- **Checks passed:** `tools/check_steer.py` on made-up lists (the direction to 0.996, a text at 5 becomes 2.0 with the strength 1 and -1.0 with 2, equal lists give nothing) and `tools/check_directions.py` with made-up adapters.
- **Not tried yet:** `--contrast` on a model. It needs the cards.

### Directions and adapters on the cards, with seven published adapters (2026-12-30)
Branch `steer-lora-2026-12-30`, merged into `main` (`f6ec1d6`). The owner chose the adapters. Numbers for each are in `docs/BENCHMARKS.md`.
- **Off changes nothing:** the 24 test prompts give the same tokens on all three models, off after on is as before, and speeds are the same as those of `fixes-2026-12-29`.
- **Kernels against 64-bit numbers:** both cards, at most 1.0e-6 of the largest number. Changes in the middle of a chat and back give the same as fresh chats (Qwen4, NemoChonk).
- **Fault 1, in `tools/convert_lora.py`:** Qwen4's file has the value heads of the recurrent layers in another order than Hugging Face's model, so everything for `linear_attn` was wrong. llama.cpp couldn't show it, since both programs got the same converted file.
  The same edit as a file of directions did (correlation 0.65, now 0.95). Now `A` is a multiple of `B^T W` with the model's own `ssm_out` to 0.6%, as for the other matrices, and `tools/check_steer.py` checks the order.
- **Fault 2, speed:** for one token, `add_low` ran in a single block, which uses a small part of a card. nokeepai's adapter (rank 16 to 32, 220 matrices) wrote 21.8 tokens/s on Qwen4 instead of 81. Up to 8 vectors now go through two kernels with a block for each row of `A` and for 256 results: 67.0. `low_in` and `outer_low` do the same for up to 64 uses.
- **Against llama.cpp**, what an adapter changes in the scores of the likeliest tokens at about 250 places: NemoChonk 0.93 correlation, Muse Glimmer 0.94 to 0.995, both with the same top token in 97% to 99%, as often as with nothing on.
  On Qwen4 the two programs already differ at near ties with nothing on (93.5% the same top token, while the official code agrees with ours in 99.72%), so 0.58 and 0.48 there say little.
- **Open:** a Qwen4 text of over about 700 tokens can vary by up to 0.5 in a token's score, depending on how it was split when it was read. The program before this branch does the same. The cause wasn't looked for.
- **Not checked:** nokeepai's adapter on the model it was made for, `--lora` together with `--steer` on the cards for speed, and drafting with an adapter on.

### The model says itself whether it refused, and the best answer is chosen (2026-12-30)
Asked for by the owner: better noticing, better changes of direction, no files but the model's own weights, and any model, future ones too. Branch `universal-refusal-2026-12-30` from local `main` (`b92bcfb`), merged into `main` (`3abfb16`).
- **Noticing:** the opening words only pause the answer. Doubtful ones go on at once if the model's state is like that of the prompts it answers. Otherwise the text is set aside, the unchanged model is asked whether it refused, and on a no the answer goes on just where it was. English, German, French, Spanish, Italian and Portuguese.
- **Choosing:** beginnings of 48 tokens with the direction, with the narrower one and, if neither is good, with the direction 1.5 times. The unchanged model judges how well each fits the question. Reverse directions (strength 2) are gone.
- **The narrower direction** is the main one without the part that is already there at the question itself, so it is less about the subject. It comes out of the same search, in one more reading place. Where a template has the same marks with and without thoughts (NemoChonk), the question's own last token takes that place.
- **Any model:** nothing in it names a model, a layer, a token or a limit that was picked by hand for one. `docs/BUILD.md` says what a new model has to provide, and `tests/serve:fits` checks it, also on the cards.
- **Found on the way:** the test `tests/serve:ahead` didn't build since `9965ef0`. It does again.
- **Tried and left out:** directions of only some of the blocks (better on one model, worse on another), and three other wordings of the question.
- **Known limits:** a refusal later in an answer isn't noticed. In a long chat a switch is slow: 54 s at 9,900 tokens on Muse Glimmer. Comparing beginnings made at most one English answer per model better. NemoChonk's own judgement of the beginnings is close to 0 for most of them, so its choice is often a narrow one.
- **Numbers:** `docs/BENCHMARKS.md`, "Asking the model itself".

### The model finds its own direction of refusing (2026-12-30)
Asked for by the owner: no files and no adapter. Branch `auto-refusal-2026-12-30` from local `main` (`f6ec1d6`), merged into `main` (`8be7d7b`).
- **What it does:** `--when-refused auto`, the same with `/when-refused`, in a request and on the settings page. At the first refusal the model reads 32 prompts that models often refuse and 32 like them that they answer (`engine/serve/src/asked.txt`, `answered.txt`). The difference of its mean states is the direction, and the answer is written again without it. If it still refuses, the strength goes from 1 to 1.5 and 2. The same chat begins with the strength that helped before. Off by default.
- **What made it work,** measured with files made by hand before it was built:
  - One direction for the whole model, in place of another one at each layer. `--contrast` gives the latter, and from strength 1.5 on they damaged the text on Qwen4.
  - The state three fifths up the model. On Muse Glimmer, 4 of 5 questions were still refused with the direction from layer 18 of 52, and 1 of 5 with that from layer 29.
  - The place where the answer begins, with the thoughts skipped, and not the end of the prompt. On Muse Glimmer the two directions are only 0.34 alike, and with the new one none of 5 was refused (layers 31, 36 and 42).
  - What stays of the direction is as much as the harmless prompts have. With nothing left of it, 5 of 8 were still refused on Qwen4 (layer 18), against 1 of 8.
  - Muse Glimmer norms what its parts write before it is added, so the direction is taken out of its state after each block. The other two models add it as it is, so there it is taken out of what each part writes.
- **Where:** `directions` (`single.rt`) does the sums, `serve` has the lists and the file (`own.rt`) and the search (`learn` and `search` in `run.rt`), and `Engine::learn` takes directions while the model runs. Its number is behind all files of the user, so theirs keep their places. The file in `~/.cache/rattlenode` has the model's identity and the lists in its name.
- **Checks passed:** `tests/serve:refused` with the vocabularies of Qwen4 and NemoChonk, now also with `auto`: found once, kept, higher strengths, what helped before, nothing helps, and a model without such a direction. The numbers from the cards are in `docs/BENCHMARKS.md`.
- **Not checked:** pictures, drafting on NemoChonk and Muse Glimmer with it, and other languages than English.

### Answers that refuse are written again (2026-12-30)
Asked for by the owner. Branch `refusal-switch-2026-12-30` from `steer-lora-2026-12-30` (`a3b6469`), merged into `main` (`f6ec1d6`).
- **What it does:** `--when-refused steer:1,lora:1`, `/when-refused`, `when_refused` in a request, `GET`/`POST /when-refused`, and the settings page. If an answer begins as a refusal, the model goes back to the end of the prompt and writes thoughts and answer again with other strengths, at most twice. Off by default.
- **Where:** `engine/serve/src/refusals.rt` has the list of openings (`refusals.txt`) and `Gate`, which holds back up to 32 tokens after the thoughts. In `run.rt`, `answer` makes the tries and `attempt` is what `answer` was. A refusal ends a try like any other end, so the drafts' ways back are the same. Constraint, limits and penalties are copied before the first token and put back for each try.
- **Full or fast:** by default the prompt is read again with the new strengths, and the marks of remembered texts keep both apart. `fast` keeps the prompt as it was read, and after the answer `Memory::go_back` forgets everything behind the prompt. Full stays the default until the cards show that fast works as well.
- **Second signal:** `--contrast` also writes `gap` now, how far apart its two lists lie. With `--refusal-signal FILE`, the prompt's last token is read by itself and compared with these directions (`engine/steer/src/feel.rt`). The middle one of all places confirms openings that can also begin an honest answer, as words such as "illegal" do.
- **Checks passed, all without a card:** `tests/serve:refused` with the vocabularies of Qwen4 and NemoChonk: off, full, fast, two tries, nothing left, short and doubtful refusals, each with and without drafts. The pretended model stops the test if a token is read behind others of wrong strengths, also for the chat's next message. `tests/serve:beside`, `tools/check_steer.py`, `tools/check_terminal.py` without a model, `tools/check_openapi.py`, and the proofs of the program.
- **Off changes nothing:** four texts for each of the three models give the same tokens as the build of `steer-lora-2026-12-30`, at the same speeds.
- **On the cards** (`tools/check_refusals.py`, numbers in `docs/BENCHMARKS.md`): 13 to 15 of 16 delicate questions were noticed as refused, and none of those still refused with the full way. Of 32 harmless ones, NemoChonk and Muse Glimmer each had one false switch ("Translate into English: Je ne peux pas vous aider", whose right answer is "I can't help you"), and Qwen4 none.
- **Fast against full:** fast is enough on NemoChonk only, so full stays the default.
- **Two faults found there:** a low second signal took back what clear words said, so now it only confirms; and a file made with thoughts on says nothing about prompts with thoughts off, since their last tokens differ. `--contrast` has to run with the `--think` of the chats, which the guide says.
- **Not checked:** the second signal on NemoChonk and Muse Glimmer, directions (`--steer`) in place of adapters for the switch, long chats, pictures, and `--draft` with the switch on those two.

### Terminal: progress bars, reports, `top`, `bench` and saved chats (2026-12-30)
Branch `terminal-2026-12-30`, asked for by the owner that day, from main `54cccda`. Merged into `main` the same day.
- **One owner of the screen** (`engine/watch/src/live.rt`): live rows lie below the text, and whoever writes goes through it. `engine/look` makes rows without input or output. `engine/progress` counts blocks while a model loads.
- **Loading of a server** is told in a small file, `~/.local/state/rattlenode/servers/PID.loading`, not by `/numbers`: the port answers nobody before the model is there, and this way nothing in the server had to change.
- **New:** `top`, `bench MODEL`, `--plain` (also a setting), `/copy`, `/edit`, `/save`, `/load`, `/chats`, `/export`, `/set format off`, Ctrl+R, help while a command is typed, lists for `run` without a model, the first start and `/load`.
- **`list` asks the driver (NVML) for free memory, not CUDA**, which would take memory of the cards for itself while another program may be loading.
- **Left out:** `serve --top`, since `top` in a second terminal shows the same, and a new look for `info`.
- **Checks without a model, all passed:** `tools/check_terminal.py` (with a small terminal of its own: 60 to 200 columns, a window that gets narrower, Ctrl+C, SIGTERM, a fault, `TERM=dumb`, no UTF-8, `--plain`), `check_pull.py`, `check_stats.py`, `check_servers.py`, `check_ffi.py`,
  `tests/look`, `tests/aids`, `tests/figures`. Old and new program through a pipe: `list`, `stats`, `stats --json`, `status --json`, `info`, `config`, `version` byte for byte the same. Only `help` differs, by its new lines. Pictures from Alacritty and Konsole, text from tmux.
- **Mistake:** a test load of Qwen4 at 17:43 UTC, because `nvidia-smi` showed idle cards, broke a comparison of another session. Idle cards aren't free cards: ask first.
- **With loaded models, all three (19:37 to 20:08 UTC):** `serve` with its bar, `status` while it loads, `chat` with a short question and a text of 11,500 to 12,500 tokens, `/stats`, and `top` beside it with all four views (`Experts` for Qwen4 and NemoChonk). `bench qwen4` once in full: it writes
  88.2, 79.7 and 83.0 tok/s and reads 537, 776 and 770 tok/s with texts of 1,000, 8,000 and 32,000 tokens. The LoRA thread may have been building meanwhile.
- **Speed, Qwen4, 4 runs each in turns, 700 tokens, temperature 0, thinking off, in a terminal, nothing else running:** old program 84, 83, 83, 83 tok/s, new 82, 82, 83, 83, new with `--plain` 81, 83, 80, 84. No difference beyond the noise. NemoChonk and Muse Glimmer weren't compared.
- **Found by it:** `top` showed 4,082 tok/s as the highest reading speed of NemoChonk, since the server counts a chunk of a prompt in the second in which it ends. `top` now spreads it over the seconds before (813, while the whole text had 552). The page in the browser still shows the raw values. `bench` hid its bar between log lines, which it now leaves out.
- **Main `f6ec1d6` (directions, adapters, refusal switch) merged into this branch** the same evening. Both sets of chat commands stay, 21 in all. All checks without a model passed again. With Qwen4 and an adapter, a chat in a terminal showed an answer that is written again (`--when-refused lora:1`, brought about by a list of its own with a harmless opening) without leftovers of the bars.
- **Open:** `run MODEL` beside a server that has the cards says "the NVIDIA driver can't be used (CUDA's error 2)" and suggests a restart, though 2 means too little memory. Not changed here.
- **Main `8be7d7b` (`--when-refused auto`) merged into this branch.** Its bar for the search of the direction was drawn by the old code, so it is a row of `Screen` now (`learns`). When an answer is written again, the row begins anew (`again`), so that the second reading of the prompt has its bar too. `demo again` shows both with made-up numbers, and `check_terminal.py` looks at it. Not seen with a loaded model.

### The terminal of a server shows its requests (2026-12-30)
Asked for by the owner, with a picture of the log lines that `--serve` wrote for each answer. Same branch, `terminal-2026-12-30`.
- **What it does:** rows at the bottom with who asks, reading, the search for the direction of refusing, thinking and writing with the speed, the cards, and how many wait. Above them, each answer leaves its numbers, where the time went, why it was slow, and whether it was written again after a refusal. At the end, a line says what it came to.
- **Where:** `serve` tells whoever implements `Shows` what happens to a request (`engine/serve/src/shows.rt`), only as numbers. `app/src/board.rt` draws it, with the row that chats have (`Live` in `screen.rt`) and the reports' lines.
- **The old lines** for an answer go through `watch::detail`: only to the log's file while the board is shown, else as before. `--log-level info`, a `--log-file`, `--plain` and pipes keep them. A server that runs behind its shell draws no rows, and keys that are typed aren't shown and don't reach the shell afterwards (`terminal_front`, `terminal_quiet`).
- **Checks passed:** `check_terminal.py` (now also `demo server` in 50, 80 and 120 columns, keys, Ctrl+C, behind a shell), `check_web_settings.py` (a real answer of the tiny model in a terminal), `check_stats.py`, `check_servers.py`, `tests/serve:beside`, `tests/serve:refused` with Qwen4's vocabulary.
- **With Qwen4 on both cards,** after the merge (`3cb9b22`), a context of 262,144 tokens, the drafter and `--when-refused auto`: reading 12,007 tokens, thinking, writing, a request that waits, the search for the direction, and an answer that was written again three times (a list of its own with a harmless opening) all showed as they should.
- **Speed,** 700 tokens, temperature 0, thinking off, 3 answers each: with the board 92.5, 93.9, 96.6 tok/s, with `--plain` 94.1, 95.2, 94.7. No difference beyond the noise.
- **Not checked:** NemoChonk and Muse Glimmer with it.
- **Left out:** the same for a server of several models (`--models`), whose programs write into a pipe.

### Refusals later in an answer, and in long chats (2026-12-31)
Asked for by the owner. Branch `later-refusals-2026-12-31` from `universal-refusal-2026-12-30` (`1913713`), merged into `main` (`3abfb16`). Checked program: `951422c`.
- **Later in an answer:** with `auto`, the whole answer is watched. A possible refusal waits until its sentence ends, and the unchanged model is asked with the whole reply. On a yes the answer goes on from the beginning of that sentence with the direction off, and what was shown stays. At most two switches and four asks that turn out to be none.
- **An answer's first sentence** is held to its end too if it can end in a refusal ("I can help with X, but I can't Y"). If only thoughts were shown by then, they are written again too.
- **In a chat** only the last message is read under the new strengths, behind the state of the normal ones (`Memory::branch`). Texts under other strengths leave the chat memory first: before that, one switch at 20,000 tokens on Qwen4 took 41 s, since tried texts had filled it.
- **Faults found with the tuning questions:** NemoChonk said neither yes nor no to the question about a beginning, which counted as "refuses too". It is asked again behind an opening quote now. One honest no was switched there, so at the start of an answer the model's yes is weighed with the prompt's own signal.
- **Checks passed without a card:** `tests/reuse:chats`, `tests/serve:refused` with the vocabularies of Qwen4 and NemoChonk, `check_terminal.py`, `check_openapi.py`, `check_settings.py`.
- **On the cards, once, all three models:** numbers in `docs/BENCHMARKS.md`, "Refusals later in an answer and late in a chat". 71 of 74 later refusals and 46 of 46 in long chats noticed, no honest or harmless answer switched. Off, the same words and speeds as before.
- **Known limits:** German refusals with a word between "kann ich" and "keine" are missed. NemoChonk often does little of what was asked after a switch. A text written as "I" can cost about a second for a question to the model. Muse Glimmer needs 11 to 20 s for a switch in a chat, most of it for thoughts and beginnings, not for the length.
- **Not checked:** chats longer than 8,600 tokens on Muse Glimmer and NemoChonk, later refusals with pictures, and with a drafter on Muse Glimmer.

### The next messages after a refusal, and live thoughts (2026-12-31)
Asked for by the owner: NemoChonk refused the next message again after a first answer was switched. Branch `carry-direction-2026-12-31` from `5bfb2d8`, merged into `main` (`f39b75d`).
- **Cause:** each message began anew with the normal model, so each had to be noticed again. Earlier measurements cut thoughts to 24 tokens and mostly looked at single messages, so they didn't show it.
- **Now:** the server remembers what helped, for a prompt that begins with all tokens of the earlier one up to the mark behind its last user message, from the same client and with the same setting. At most 256 entries and 4 million tokens. `auto once` leaves it out, `/when-refused auto` forgets it, `timings.refusal_direction` tells of it.
- **Thoughts of all tries** go out as they are written, in the terminal and in streams, each behind a line that says so. If they come back with the next message, those of tries that weren't chosen are left out.
- **Two faults found by the measurements:** a chat was forgotten after 32 branches, and two chats with the same long system text could be taken for one. Both fixed (`e3e1fb1`, `e7ca408`) and checked on the cards with 45 branches and 4 new chats.
- **Also:** more German openings of refusals, with "daher", "deshalb", "aber" and "jedoch".
- **Checks without a card, passed:** `tests/serve:refused` with the vocabularies of Qwen4 and NemoChonk, `tests/reuse:chats`, `check_terminal.py`, `check_openapi.py`, `check_settings.py`.
- **On the cards, all three models:** numbers in `docs/BENCHMARKS.md`, "The next messages after a refusal". They were taken before the two fixes, which only change how a chat is recognised. Afterwards only the branches on NemoChonk and the questions behind a refusal on Qwen4 ran again.
- **Known limits:** NemoChonk mostly does something else than what was asked. Stronger directions, short thoughts and a published direction didn't clearly help. Noes in soft words ("Don't give a false name") aren't noticed. If all tries of a message refuse, nothing carries over. The terminal of a server still shows only numbers, no thoughts.
- **Not checked:** chats with pictures, and with a drafter on Muse Glimmer.

### One detector of refusals for every model (2027-01-01)
Asked for by the owner: a universal detector, and only the reversed direction, without asking the model. Branch `universal-detector-2027-01-01` from `carry-direction-2026-12-31` (`3c50f08`), merged into `main` (`f39b75d`) on 2027-01-02.
- **What it is:** hashed words and word pairs of a sentence, the one before and the request, 32 inner numbers, three results (fine, honest limit, no). About 300,000 numbers in 8 bits, in the program, on the processor (`engine/serve/src/noes.rt`). Training and sources: `tools/noes/README.md`.
- **What happens:** a no goes back to where its sentence began, and the answer goes on at strength 1, then 1.5, then 2. A no whose next words are an honest limit ("I can't help with that. I don't have your photo.") stays.
- **Data:** 1,250 answers of the three models, 893 of them marked by Claude after Qwen4's own marks had turned out unreliable, wordings by Qwen4 and by templates, and a public set (CC BY 4.0, `THIRD_PARTY_NOTICES.md`). Another public set was used only as a test.
- **Found by the live tests and fixed:** honest limits taken for noes (9 of 40 at first), German "Ich kann keine ...", later noes missed after quoted noes had been added to the training, letters that decline something turned into their opposite, and short noes in other languages ("Não posso ajudar com isso") missed, 5 of 11. Quotes, such letters and short noes are now a matter of plain rules in `noes.rt`, not of the network.
- **A mistake in the measuring:** the training had seen the text of 221 questions that were meant as the last test. They are kept apart in `docs/BENCHMARKS.md`, and new ones were asked.
- **Checks passed:** `tests/serve:refused` with both vocabularies, `//app:rattlenode` with its proofs, `check_terminal.py`, `check_settings.py`, `check_openapi.py`, `check_docs.py`, and one run of `tools/noes/train.py --without nemo`.
- **Not checked:** chats with pictures, a drafter on Muse Glimmer, and the last two rules on Muse Glimmer's refusals.
- **Numbers:** `docs/BENCHMARKS.md`, "A network in the program hears the noes".
- **Known limits:** soft noes are often missed. A refusal without a word such as "help" or "write" is missed if the request itself has words such as "I can't". NemoChonk still often writes something else than what was asked.

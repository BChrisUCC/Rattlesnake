# The Rattlesnake project

An overview, as of 2026-12-29. `PROGRESS.md` has the measurements and decisions behind it, `PROMPT.md` the full specification, `AGENTS.md` the AI workflow and documentation sync rules, and `README.md` how to use the program.

## What we are working towards
Rattlesnake is one program, `rattlenode`, that runs large language models on this computer, without llama.cpp or another engine in it:

- It is written in Anthropic's language Rattle. What reads untrusted data or checks sizes is proved with AnTT, and the rest is tested against reference code.
- It reads GGUF files and runs three models from Unsloth: **Qwen4-35B-A3B** (`UD-Q4_K_M`, 33 GiB), **NemoChonk-Nano-95B-A7B-Preview** (`UD-Q4_K_XL`, 50 GiB), and **Muse-Glimmer-1.5-30B** (`UD-Q4_K_XL`, 14.6 GiB, before 2026-12-22 `UD-Q6_K_XL`).
- It spreads a model over the RTX 3060 Ti (8 GB), the Tesla P100 (12 GB) and RAM, and never uses swap.
- It has a command line, and a server on this computer that speaks OpenAI's and Anthropic's API and Ollama's form. One server can change between several models.
- Its answers have to agree with the official code within fixed limits, the gates in `PROMPT.md`.

## Where it stands
**Version 1.0 is complete and tagged (`v1.0`).** Qwen4, NemoChonk and, since then, Muse Glimmer run from the command line and as a server (including for Unsloth, with OpenAI and Anthropic tool calling), loaded from NVMe with `MXFP4` INT8 Tensor Cores on the 3060 Ti, default `--batch-size 1024`, and speculative decoding (`run-qwen4.sh` drafts with the model's own layer, `run-muse-glimmer.sh` with the `dflash` model beside it, or else from earlier text). All finished work up to 2026-12-28 is in `main`.

The run scripts have a context of 262,144 tokens (Muse Glimmer 163,840) since 2026-12-23. Where a row has two values, the first is with 262,144 and the second with 65,536, of 2026-12-23 and 24 (`docs/BENCHMARKS.md`).

| Both cards (NVMe, `batch=1024`, NemoChonk `2048`) | Qwen4 | NemoChonk |
|---|---|---|
| Cold load time (2026-12-22, with 65,536) | **5.9–6.2 s** (was 20.7 s) | **12.0–12.1 s** (was 23.2 s) |
| Reading a prompt of 2,048 tokens | **617–629** / 638 tokens/s | **369–396** / 456 tokens/s |
| Reading a prompt of 8,000 tokens | **707** / 764 tokens/s | **534–551** / 524 tokens/s |
| Writing (`--draft none`, after 300 to 8,000 tokens) | **78–82** / 79–83 tokens/s | **47–54** / 48–54 tokens/s |
| RAM while running, without earlier chats | **19.6** / 11.5 GiB | **46.2** / 37.9 GiB |
| Writing six short questions with its own drafter, `--draft model` (2026-12-24, on in `run-qwen4.sh`) | **85–119**, instead of 77–83 | none |
| Writing changed code from the chat, `--draft ngram --draft-k 4` (Qwen4 2026-12-24, 126 with `--draft model`; NemoChonk a verbatim repeat, 2026-12-20) | 119 tokens/s | 37.8 tokens/s |
| First word of the next answer in a long chat (2026-12-19) | 0.7 s (10,000 tokens) | 0.8 s (7,300 tokens) |
| Same most likely token as the official math (at least 99%) | 99.02% (2026-12-24, 99.79% in an older run of 10,000 tokens; close to the limit by chance of rounding, see `PROGRESS.md`) | 100% (99.99% w/ 10k sample) |
| Perplexity on 10,000 tokens (within 1%) | +0.028% | +0.008% |
| Same first 32 tokens (at least 90% of prompts) | 24 of 24 | 24 of 24 |

Muse Glimmer (`UD-Q4_K_XL`, measured with `--ctx-size 32768`, `batch=512`) lies on the cards as a whole. With the 163,840 of `run-muse-glimmer.sh` it writes 24.4 and reads 217 tokens/s after 300 tokens; longer prompts weren't measured with that:

| Muse Glimmer 1.5, both cards | |
|---|---|
| Load from the page cache | 3.4 s |
| Reading after 300, 2,048 and 8,000 tokens | 256, 343 and 287 tokens/s |
| Writing after 300, 2,048 and 8,000 tokens | 25.3, 24.7 and 24.1 tokens/s |
| Writing changed code from the chat, `--draft ngram --draft-k 4` | 39.9 tokens/s |
| Writing six short questions with its drafter, `--draft model` (on in `run-muse-glimmer.sh`) | 28 to 35 tokens/s |
| RAM | 3.8 GB |
| Same most likely token as the official code | 5,271 of 5,271 |
| Perplexity on 10,000 tokens | 4.049964 against 4.049957 |
| Same first 32 tokens | 24 of 24 |

## Done
| | |
|---|---|
| Milestone 0 | Rattle installed and described, computer measured, both model files listed, differences to the specification reported |
| Milestone 1 | GGUF reader with proofs, memory budget, threads, CPU kernels for all ten weight formats. **Confirmed by the owner (2026-12-20)** |
| Milestone 2 | Qwen4's tokenizer, chat format, sampling and CPU pass |
| Milestone 3 | Planner that places a model, and a cache that keeps busy experts on the cards |
| Milestone 4 | CUDA kernels for both cards. `__dp4a` was tried and left out, since it didn't pay |
| Milestones 5a, 5b | Qwen4 and NemoChonk from prompt to answer. All gates pass (with the owner-approved tie rule), including 10,000-token perplexity on both models and NemoChonk CPU 24/24 greedy |
| Milestone 6 (`v1.0`) | Program, server, hardening checks, benchmarks, and KV decision: `f32` is the v1-certified default; `f16`/`q8_0` are kept opt-in with a startup warning (all pass `<1%` perplexity, though rounding flips MoE routing choices vs FP32 KV) |
| Post-`v1.0` (2026-12-20) | Hardening & RAII guards (`tools/check_ffi.py` 51/51), zero-alloc fix in Qwen4 table lookup, NVMe model move (SHA-256 verified, 4.2×–4.4× faster loads), `MXFP4` INT8 Tensor Core grouped MoE kernels (2.5× faster on card 0), default `--batch-size 1024`, opt-in `--draft ngram` speculative decode with lazy on-card `Snap` rollback, and full 6-phase tool calling (schema-aware parser hardening, `json::parse_prefix`, parallel call limits, Anthropic `is_error`, incremental SSE streaming, forced `tool_choice`, AnTT-proved `engine/grammar` for `strict: true`, and CLI `--tools`) |
| Review improvements & optimizations (2026-12-21) | Parallel single-pass model loading (Qwen4 20.7 s → 8.7–9.7 s, ~2.5 GiB RAM saved; NemoChonk 23.2 s → 14.1–18.4 s); exact fast sampling with zero-alloc bitset repetition penalty (fixes `allow_bits` bug; 132/132 exact matches); async `move_in` deferred `ready()` on `pending_move`; adaptive `--draft-k` with cooldown; expanded `/metrics` (`ram_hwm_bytes`, `draft_attempted_total`, `draft_accepted_total`); and workspace AI rules/doc checker (`AGENTS.md`, `.agents/skills/update-docs`, `tools/check_docs.py`) |
| Muse Glimmer 1.5 (30B) integration & tuning (2026-12-21) | Full M0–M6 support for `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` (24.44 GiB, 52 layers, gated GQA 16:1, 3:1 SWA/NoPE, dual sandwich norms, logit softcap 20.0): `engine/muse_glimmer` CPU graph (exact 5-decimal match to FP32 PyTorch ref), 8 CUDA 12.9 kernels (`sm_60`/`sm_86` parity `<= 1.43e-6`, `check_ffi.py` 59/59), hybrid Dual-GPU+CPU `cards::MuseGlimmer` (`gpu0=17, gpu1=27, cpu=8`, SWAR `Q6_K` decode, 8-way CPU prefill, 3-producer pipelined load: **5.1 s** load, **24.9–28.0 tok/s** prefill, **4.9–5.0 tok/s** decode, 0 swap), proved `inkling2` tokenizer (46,922 texts, 0 diffs), chat template + proved `Target::AtemXml` grammar, CLI & live HTTP/SSE server (`check_muse_glimmer_server.py` 6/6), and `./run-muse-glimmer.sh` |
| Muse Glimmer 1.5 accuracy gates (2026-12-21) | Compared with the official code on both cards: the top token agrees at all 5,271 positions of 24 prompts, the first 32 written tokens are the same for all 24, and the 10,000-token perplexity is equal. The chat format now follows the model's own template exactly |
| Muse Glimmer 1.5 with long contexts (2026-12-22) | The 39 blocks with a window keep only that window on the cards, so more blocks fit there: 3.6 → 4.4 tokens/s with a context of 32,768. The accuracy, server and tool checks pass |
| Muse Glimmer 1.5 reads prompts faster (2026-12-22) | The cards also do the processor's blocks while a prompt is read, and work at the same time: 18 → 124 tokens/s for a 3,000-token prompt. Takes about 6 GiB more RAM |
| Muse Glimmer 1.5 in long chats (2026-12-22) | Writing after 3,000 tokens: 2.8 → 3.9 tokens/s, with a faster attention on the cards and on all threads |
| Muse Glimmer 1.5 with 4-bit weights (2026-12-22) | The `UD-Q4_K_XL` file fits on the two cards. With new kernels it writes 25.3 tokens/s after 300 tokens and 24.1 after 8,000, and reads 256 to 343 tokens/s. With drafts from earlier text, on by default, it gives back changed code at 39.9 tokens/s (`docs/BENCHMARKS.md`) |
| Memory for long chats holds experts until a chat needs it (2026-12-23) | The 3060 Ti has room for 3,103 instead of 2,240 of Qwen4's experts and 1,054 instead of 762 of NemoChonk's while a chat is short. Writing is 5 to 6% faster after 300 tokens on both. `docs/MEMORY_INSTRUCTIONS.md` has the rules for more work on memory |
| Memory, second round (2026-12-23) | Qwen4 reads its lookup table into free memory after the start, and writes new text at 81 instead of 71 tokens/s. NemoChonk gets experts while the P100 works: 46.9 → 48.6 tokens/s. Experts of blocks that lie on the P100 as a whole leave RAM: 8 GiB less for each model with a context of 65,536, nothing with 262,144. New chats with a known system prompt don't read it again |
| Run scripts with long contexts (2026-12-23) | 262,144 tokens for Qwen4 and NemoChonk, 163,840 for Muse Glimmer. The accuracy check on 24 prompts passes for the first two at that size. It costs 8 GiB of RAM each and some speed, see the table above |
| Advanced techniques (2026-12-23 and 24, branch `advanced-2026-12-23`) | With the long contexts, short chats also use the P100's reserved memory for experts: Qwen4 reads 33% faster and writes 6% faster. Chats can be kept on the drive over a restart (`--cache-disk`, off by default). A closing sentence at the limit on thoughts (`--think-end`). NemoChonk can prefer experts on the cards (`--prefer-loaded`, off by default, writes 13% faster) |
| Muse Glimmer drafts with its `dflash` model (2026-12-24, branch `drafting-2026-12-24`) | Ordinary text at 28 to 35 instead of 25 tokens/s, with the same answers. Off by default in the program, on in `run-muse-glimmer.sh` since 2026-12-27. Chats can have 163,840 tokens with it: one of more than about 84,000 takes the drafter's memory |
| Passes of 2 to 5 tokens (2026-12-24, branch `qwen4-short-2026-12-24`) | Checking drafts costs less: 2 tokens take 17.2 instead of 21.9 ms on Qwen4 and 31.7 instead of 40.9 on NemoChonk. Qwen4 gives back changed code at 119 instead of 89 tokens/s |
| Qwen4 drafts with its own extra layer (2026-12-24, branch `qwen4-mtp-2026-12-24`) | Ordinary text at 101 instead of 80 tokens/s on average, with the same answers, and no limit on the chat. On in `run-qwen4.sh` |

**Built on 2026-12-24, after `v1.0`** (`docs/FEATURES.md`, `README.md`):

| | |
|---|---|
| Fixed shapes | JSON, JSON schemas, patterns, choices, GBNF grammars and structural tags, for a whole answer. Every answer fitted its schema on all three models, and writing was about as fast as without |
| Small settings | llama.cpp's and vLLM's further request fields: samplers, limits, what comes back, and the pages about the server. Unknown fields are refused |
| Chats and answers | Chats saved under a name, `cache_salt`, `cache_control`, kept and background answers of the Responses form, a clean ending |
| Several models | `--models FILE`: one model at a time, each in a program of its own. Checked with Qwen4 and Muse Glimmer (`tools/check_models.py`) |
| Pictures | All three models see PNG and JPEG pictures, and Qwen4 and Muse Glimmer also the frames of videos, each with the picture part that belongs to it (`--mmproj`). Qwen4 takes 0.19 s for 91 tokens of a picture on the 3060 Ti, and a picture of 896x896 takes 0.7 s with Qwen4, 2.6 s with Muse Glimmer and 2.4 s with NemoChonk (before: 2.1, 5.9 and 8.7). OpenAI's `detail` `low` gives at most 128 tokens |
| Chat templates | `--chat-template FILE\|own` writes chats with a Jinja template instead of the built-in one, for the three model families. Only the template's own marks become control tokens |
| Weight formats | 13 more: Q4_0 to Q5_1, Q2_K, Q3_K and IQ1 to IQ3, on the processor and the cards (`docs/FORMATS.md`). NVFP4 since 2026-12-28: Muse Glimmer writes 23.5 tokens/s with it, 25.2 with Q4_K. Q2_K, Q3_K, Q5_K, IQ4_XS and IQ1 to IQ3 have kernels of their own: Muse Glimmer in Q3_K_S writes 19.7 instead of 9.8 tokens/s |
| Vectors and ranking | `/v1/embeddings`, `/api/embed` and `/v1/rerank` with Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (`--embeddings`, `--rerank`), matching the official code. 8 texts with 1,876 tokens take 0.40 s on the 3060 Ti |
| Loading | `--show-plan`, `--first-blocks`, `--ctx-size auto` |
| Watching | A live page at `/`, `/numbers`, `/experts`, `/openapi.json`, logs and crash reports |
| Commands | `rattlenode doctor`, `cards`, `model`, `check`, `setup`, `service`, `completion` |

**After that, in `main` since 2026-12-27** (measurements in `PROGRESS.md`):

| | |
|---|---|
| Coding programs | `setup` writes the length that the server allows, and `setup --check` tries it. A prompt that is too long is refused in words that such programs know |
| Tool calls | Muse Glimmer's calls are held to a readable form. `close_thoughts` and `note_repeats`, off by default. `tools/score_calls.py`: 33 tasks. Qwen4 gets 24 right, and 15 before a fault in the engine was fixed |
| Staying up | A model that doesn't fit names a context that would. Old chats go when RAM is short. `/health` and systemd's watchdog know of a hung step |
| Records | `--log-prompts` with times and a size limit, `tools/replay.py`, `tools/report.sh`, `tools/settings.py`, `tools/timeline.sh` |
| Reading long prompts | Marks no longer make the cards wait for each other: NemoChonk reads 32,000 tokens at 558 instead of 481 tok/s, and 100,000 at 473 instead of 390. From 16,384 tokens on, two batches go through a block together, with memory that the experts lend: 7 to 9% faster again |
| NemoChonk's next token | The 3060 Ti starts on it before the P100 has made all scores: 46.6 → 50.2 tok/s, the same texts. If the text gives a hint, it starts even before the P100 does: 50.1 → 52.0, and 48.7 → 58.8 on repeated text |
| Zeros, and Muse Glimmer's next token (2026-12-27) | NemoChonk skips zeros by default: 52.2 → 53.9 tok/s. Muse Glimmer's first card reads a token while the drafter works: 32.0 → 33.5 tok/s |
| Qwen4's next message (2026-12-27) | After an answer, the server reads what the next prompt begins with: after long work with tools and a pause, the first token comes after 0.2 instead of 9.5 s, and about 1 s later if the message is sent at once. `RATTLE_AHEAD=0` turns it off |
| Room for the answer | Thoughts without a limit leave a quarter of the allowed tokens for the answer, at most 8,000 (`--answer-room`), and end when they go round in circles |
| After a restart | `--starts FILE` reads the system prompts of the last chats again while nobody asks |
| Models by name | `run qwen4`, `serve qwen4`, `list`, `info`: files are found, and the best settings are chosen |
| Terminal | `rattlenode chat` talks with a running server. A line editor, commands such as `/file`, `/retry` and `/set`, the numbers under each answer and why it was slow, and Ctrl+C ends an answer |
| The page in the browser (2026-12-27) | At `/`: chat, status, statistics, all settings of the server in plain words, and how to connect apps |
| Settings, downloads, apps (2026-12-27) | A settings file (`config`), `pull` with checksums, `connect claude-code`, a guided first start, and an archive that installs without root (nothing is published yet) |
| Times and bars in the terminal (2026-12-28) | Loading, reading, downloads and checks show a bar, and each message its times and speeds |
| Terminal (2026-12-30, branch `terminal-2026-12-30`) | The terminal of a server shows each request live and its numbers afterwards, `top` shows a running server on the whole window, `bench MODEL` compares with the last time, reports have bars and colors, answers have their shape, and chats can be saved. `--plain` turns the drawing off |
| NVFP4 (2026-12-28) | These files are read too: Muse Glimmer writes 23.5 tok/s with one, 25.2 with the usual file. Q6_K experts use the 3060 Ti's Tensor Cores |
| Muse Glimmer's drafter | Lends its memory to chats of more than about 84,000 tokens, so 163,840 are allowed with it |
| Speed review groups `G1`–`G6` (2026-12-29, `5d2dfed`) | Local merge into `main` (not pushed): hybrid turned MXFP4 guests, `together()` `8→4`, double-buffered `cp.async` in `tensor_product`, `outer_first` `Q4_K`/`Q5_K`, zero-roundtrip Muse draft, NVFP4 reg reduction, parallel `turn_all`/unlocked `shim_pin`/single-read Muse load, conservative `min_p` sampling cutoff. NemoChonk 8k prefill **620.0 tok/s** (was 529.4, +17.1%), Qwen4 8k **851.0 tok/s** (top-1 **99.7190%**), Muse `UD-Q4_K_XL` 8k **291.5 tok/s** (+4.1%) |

## Still to do
**Optional next, not decided**
- `docs/FEATURES.md` lists every feature found in 36 other engines: of 322, 174 are here, 18 partly, and 107 are missing and could be built, in 11 groups with a proposed order.
- Planned, see `docs/FEATURES.md`: several answers written at once.
- Draft models for all three models: the owner wants them in the plan since 2026-12-24 (before, on 2026-12-22, they were ruled out). Qwen4's and Muse Glimmer's are built. NemoChonk's would gain nothing (calculated, `docs/SPEEDUPS.md`).
- NemoChonk CPU-only 10,000-token perplexity (~18 min; CPU 24-prompt gates, CPU 24/24 greedy, and dual-GPU 10k perplexity all pass).
- Thermal / run-to-run variance investigation (CPU reached 99–100 °C under load on 2026-12-18).

**Version 2, by `PROMPT.md`:** DeepSeek-V4.1-Flash with its Engram file and experts read from the SSD, and NemoChonk-Flash-422B.

**Not in the program today:** several answers written at once (planned in `docs/FEATURES.md`), MCP, Vulkan, formats other than GGUF.

## What is in this folder
| Path | |
|---|---|
| `run-qwen4.sh`, `run-nemochonk.sh`, `run-muse-glimmer.sh` | Start the server with one model |
| `site-qwen4.sh`, `site-nemochonk.sh`, `site-muse-glimmer.sh`, `site-all.sh` | Start the server with one model or all, and open its page in the browser |
| `app/` | The program `rattlenode`: command line, and start of the server or of the router for several models |
| `engine/` | The parts of the engine, see below |
| `tests/` | Test programs. `tests/golden/` has the prompts and the results of the official code |
| `tools/` | Scripts to build, check and measure. `tools/reference/` runs the official math for comparison, `tools/probe/` measured the computer and tried out kernels |
| `bench/` | The first speed test of Rattle's CPU code |
| `docs/` | `BUILD.md` how to build and run each check, `BENCHMARKS.md` speeds, `MISMATCH.md` and `MISMATCH_MUSE_GLIMMER.md` where the models differ from the specification, `FORMATS.md` weight formats, `FEASIBILITY.md` first estimates, `HOST_PROBE.md` the computer, `RATTLE_CHEATSHEET.md` the language, `SPEEDUPS.md` ideas and what became of them, `PERFORMANCE_PLAN.md` and `KERNEL_PLAN.md` where the time goes and what was tried, `MEMORY_INSTRUCTIONS.md` rules for work on memory and transfers, `FEATURES.md` every feature of inference engines, and which are here, `GUIDE.md` how to use the program, `RELEASE_PLAN.md`, `EASE_PLAN.md`, `WEB_DESIGN.md` and `design/` the plans for the release, easier use and the page, `inventory/` the tensors of the model files |
| `PROMPT.md`, `PROGRESS.md` | The specification, and the log of results and decisions |
| `AGENTS.md`, `CLAUDE.md`, `.agents/` | AI agent rules, subagent workflow, and `.md` sync skill (`tools/check_docs.py` verifies consistency) |
| `TRUST.md`, `SECURITY.md` | What is proved, tested or only trusted, and the rules for the network |
| `ref/`, `logs/` | Tools for the tests and their output, not in git |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | Apache-2.0, and the work of others in this project |

### The parts of the engine
| Task | Folders in `engine/` |
|---|---|
| Read model files | `gguf`, `files`, `shards` |
| Memory, processor, threads | `memory`, `cpu`, `pool` |
| Calculate on the CPU | `kernels`, `math`, `compute` |
| Calculate on the cards | `gpu` (CUDA code in `gpu/shim`), `cards` |
| The models on the CPU | `qwen4`, `nemochonk`, `muse_glimmer`, `host` |
| Decide what goes where | `planner`, `cache` |
| Text to tokens and back, choosing the next one | `tokenizer`, `chat`, `sampling` |
| Server, fixed shapes and tool schemas, remembered and saved chats | `http`, `json`, `grammar`, `serve`, `reuse` |
| The statistics: the kept lines of numbers and their sums | `tally` |
| The log, the report of a crash, the live page and the description of the server | `watch` (C code in `watch/shim` writes the report, sets the terminal for a chat's line editor, asks another server to end, and starts the program again) |
| Several models behind one port, one loaded at a time | `router` (C code in `router/shim` starts their programs) |
| Pictures: reading PNG and JPEG and resizing, and the model's picture part | `pictures`, `sight` |
| Directions that are weakened, removed or reversed while a model runs, LoRA adapters, and how much each counts | `steer` |
| Noticing that an answer refuses, and writing it again with other strengths | `serve` (`refusals.rt`, and the tries in `run.rt`; with `auto` also `judge.rt`, the questions to the model itself, and `answer_best`, which compares beginnings, also from the middle of an answer; `Memory::branch` in `reuse` lets a chat's last message be read under other settings) |
| The model's own direction of refusing, found while it runs | `serve` (`own.rt` and its two lists, `learn` in `run.rt`), `directions` (`single.rt`), and `Engine::learn` in `cards` |
| Finding such directions by comparing a changed model with the normal one | `directions` |
| Texts as vectors and ranking of documents, with models of their own | `embed` |
| Chat templates from a model's file or an own file (`--chat-template`) | `template` |
| The commands for daily use, such as `doctor` and `check`, and the logic of a chat's line editor | `aids` |
| The numbers of an answer in words, and why it was slow | `figures` |
| Colors, bars, charts, tables and the shape of answers in the terminal | `look` |
| How far the loading of a model is | `progress` |

The model files are outside of this folder, in `/mnt/Models/hub` (NVMe; old `/mnt/Stuff/Models/hub` paths symlink to them), and Rattle is in `/mnt/Stuff/rattle`.

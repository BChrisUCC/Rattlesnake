# The Rattlesnake project

An overview, as of 2026-12-20. `PROGRESS.md` has the measurements and decisions behind it, `PROMPT.md` the full specification, and `README.md` how to use the program.

## What we are working towards
Rattlesnake is one program, `rattlenode`, that runs large language models on this computer, without llama.cpp or another engine in it:

- It is written in Anthropic's language Rattle. What reads untrusted data or checks sizes is proved with AnTT, and the rest is tested against reference code.
- It reads GGUF files and runs two models from Unsloth: **Qwen4-35B-A3B** (`UD-Q4_K_M`, 33 GiB) and **NemoChonk-Nano-95B-A7B-Preview** (`UD-Q4_K_XL`, 50 GiB).
- It spreads a model over the RTX 3060 Ti (8 GB), the Tesla P100 (12 GB) and RAM, and never uses swap.
- It has a command line, and a server on this computer that speaks OpenAI's and Anthropic's API.
- Its answers have to agree with the official code within fixed limits, the gates in `PROMPT.md`.

## Where it stands
**Both models run and can be used**, from the command line and as a server, for example for Unsloth. One part of the specification for version 1 is open: smaller KV caches.

| Both cards | Qwen4 | NemoChonk |
|---|---|---|
| Reading a prompt of 2,200 tokens | 401 to 428 tokens/s | 247 to 249 tokens/s |
| Writing, after short prompts | 57 tokens/s | 36 tokens/s |
| First word of the next answer in a long chat | 0.7 s (10,000 tokens) | 0.8 s (7,300 tokens) |
| Same most likely token as the official math (at least 99%) | 99.27% | 100% |
| Same first 32 tokens (at least 90% of prompts) | 24 of 24 | 24 of 24 |

## Done
| | |
|---|---|
| Milestone 0 | Rattle installed and described, computer measured, both model files listed, differences to the specification reported |
| Milestone 1 | GGUF reader with proofs, memory budget, threads, CPU kernels for all ten weight formats. **Finished, but the owner's confirmation isn't recorded yet** |
| Milestone 2 | Qwen4's tokenizer, chat format, sampling and CPU pass |
| Milestone 3 | Planner that places a model, and a cache that keeps busy experts on the cards |
| Milestone 4 | CUDA kernels for both cards. `__dp4a` was tried and left out, since it didn't pay |
| Milestones 5a, 5b | Qwen4 and NemoChonk from prompt to answer. The gates pass, with one relaxed on the owner's OK: after a proven tie between two experts, states aren't compared |
| Milestone 6, except for the KV cache | Program, server, tests with damaged files and requests, benchmarks |
| Afterwards | Prompts are read about three times as fast, run scripts for Unsloth, earlier chats are remembered in RAM |

## Still to do
**For version 1**
1. KV cache in 16 and 8 bits (`f16`, `q8_0`): it works but fails the accuracy gates for both models, so only `f32` is recommended. Either find a form that passes, or drop it from version 1, which is the owner's decision.
2. Run the checks that are missing on the latest version: perplexity on 10,000 tokens, and all model gates once more after prompt caching. On the CPU alone, NemoChonk's fixed texts and 10,000 tokens never ran.
3. The owner's confirmation of Milestone 1.

**Possible next, not decided**
- Tool calls in the server. It refuses them now, so Unsloth's tools, such as web search, have to stay off.
- Faster reading: 8-bit Tensor Core products for the experts on the 3060 Ti, and batches of 1,024. In one run those gave NemoChonk 295 instead of 248 tokens/s, and Qwen4 about the same as now.
- Faster writing by drafting tokens ahead, for example with Qwen4's own extra block. `PROMPT.md` leaves this out of version 1. `docs/SPEEDUPS.md` describes these ideas, which are untested. Its first one, remembering chats, is done.
- Moving the model files to the faster drive `/mnt/Models`, so that loading takes less time. Only with the owner's OK.

**Version 2, by `PROMPT.md`:** DeepSeek-V4.1-Flash with its Engram file and experts read from the SSD, and NemoChonk-Flash-422B.

**Not planned for version 1:** images, LoRA, forced JSON, MCP, a chat cache on disk, several answers at once, Vulkan, formats other than GGUF.

## What is in this folder
| Path | |
|---|---|
| `run-qwen4.sh`, `run-nemochonk.sh` | Start the server with one model |
| `app/` | The program `rattlenode`: command line and start of the server |
| `engine/` | The parts of the engine, see below |
| `tests/` | Test programs. `tests/golden/` has the prompts and the results of the official code |
| `tools/` | Scripts to build, check and measure. `tools/reference/` runs the official math for comparison, `tools/probe/` measured the computer |
| `bench/` | The first speed test of Rattle's CPU code |
| `docs/` | `BUILD.md` how to build and run each check, `BENCHMARKS.md` speeds, `MISMATCH.md` where the models differ from the specification, `FORMATS.md` weight formats, `FEASIBILITY.md` first estimates, `HOST_PROBE.md` the computer, `RATTLE_CHEATSHEET.md` the language, `SPEEDUPS.md` ideas, `inventory/` the tensors of both files |
| `PROMPT.md`, `PROGRESS.md` | The specification, and the log of results and decisions |
| `TRUST.md`, `SECURITY.md` | What is proved, tested or only trusted, and the rules for the network |
| `ref/`, `logs/` | Tools for the tests and their output, not in git |
| `*.bak-*` | Earlier versions of the specification and the log |

### The parts of the engine
| Task | Folders in `engine/` |
|---|---|
| Read model files | `gguf`, `files`, `shards` |
| Memory, processor, threads | `memory`, `cpu`, `pool` |
| Calculate on the CPU | `kernels`, `math`, `compute` |
| Calculate on the cards | `gpu` (CUDA code in `gpu/shim`), `cards` |
| The models on the CPU | `qwen4`, `nemochonk`, `host` |
| Decide what goes where | `planner`, `cache` |
| Text to tokens and back, choosing the next one | `tokenizer`, `chat`, `sampling` |
| Server and remembered chats | `http`, `json`, `serve`, `reuse` |

The model files are outside of this folder, in `/mnt/Models/hub` (NVMe copy; old SATA copy in `/mnt/Stuff/Models/hub`), and Rattle is in `/mnt/Stuff/rattle`.

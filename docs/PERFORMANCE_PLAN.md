# Performance plan (2026-12-22)

**Finished.** The card kernels went on in `docs/KERNEL_PLAN.md`, and the newest speeds are in `docs/BENCHMARKS.md`. Muse Glimmer's numbers here are for its older `UD-Q6_K_XL` file.
Its `UD-Q4_K_XL` file is on the NVMe drive (idea 9) and fits on the cards. Idea 17 was built in another form on 2026-12-23: a mark where a prompt parts from an earlier one
(`docs/SPEEDUPS.md`, 39). "The run scripts' settings" are those of that day, with the contexts in the table below.

Where the time goes in each model, how fast it could be on this computer, and what to try, best value first. "Measured" means on this
computer. "Estimate" is worked out from those measurements. Claims from papers are theirs, on their hardware.
Baseline: commit `d637c16`, `tools/speed.sh MODEL LABEL` (greedy, no drafts, the run scripts' settings).

## Baseline (measured)

The median, and in brackets the lowest and highest, of the runs after the first answer. The first answer is listed apart.

| | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| Settings: context, batch, threads | 65,536, 1,024, 8 | 65,536, 2,048, 8 | 32,768, 512, 16 |
| Load | 9.2 s | 15.8 s | 44.4 s from the SATA SSD, 5.1 s from the page cache |
| Writing after 300 tokens, first answer | 44.5 tok/s | 35.3 | 4.5 |
| Writing after 300 tokens | 50.1 (42.3 to 56.3) | 34.4 (31.0 to 36.5) | 4.2 |
| Writing after 2,048 | 49.8, 48.6 | 37.9, 37.2 | 4.0, 4.1 |
| Writing after 8,000 | 39.8, 47.0 | 33.8, 32.0 | 3.8 |
| Reading 300 tokens | 309.5 tok/s, first token after 0.97 s | about 200, 1.5 s | 113, 2.65 s |
| Reading 2,048 | 433.8 and 623.5, 4.7 and 3.3 s | 420 and 430, 4.8 s | 137, 14.9 s |
| Reading 8,000 | 732 and 627 | 511 and 525, 15.5 s | 107.6, 74 s |
| Hottest CPU sensor | 88 °C | 96 °C | 100 °C |

No run used swap. The Muse Glimmer runs were slightly disturbed by a build.

## Where a written token's time goes (measured with nsys)

| | Qwen4, 18.1 ms | NemoChonk, about 30 ms | Muse Glimmer, about 238 ms |
|---|---|---|---|
| Card 0 (3060 Ti) busy | 6.4 ms, and 0.9 between kernels | 10.7 ms, and 1.0 | 14 ms |
| Card 1 (P100) busy | 8.8 ms, and 0.35 | 9.0 ms | 47 ms |
| Cards wait for the CPU | 1.6 ms | 9.1 ms | about 176 ms |
| Experts on a card while writing | 88 to 90% of those on card 0, all on card 1 | 47 to 50%, all on card 1 | none |
| **Critical path** | the cards' kernels one after another | the CPU's experts, block by block | the CPU's blocks |

- **The CPU's experts:** a NemoChonk expert (3.34 MB) takes 0.10 ms, so 32.6 GB/s, and a token misses about 120. That is 12.3 ms.
- **RAM:** 4 x 16 GB DDR4-3200 on two channels can move 51.2 GB/s. Plain read loops stop at 37 to 39.5 GB/s for any number of threads from
  2 on, with small and huge pages. With the 3060 Ti copying at the same time, both together get 44.6 GB/s, so part of the gap is what the
  cores can ask for, and not the RAM.
- **Heat:** the CPU reaches 97 to 100 °C with 8 threads and slows down to 4.7 to 4.9 GHz. It has spent 3.3 hours throttled since the start.
  The slow cores beside the fast ones bring nothing (66 to 68 billion MXFP4 weights/s either way).
- **Cards:** they read their memory at 561 and 436 GB/s. `Q8_0` products reach 465 and 344 GB/s. The experts' kernels reached 168 and 113.

## Where a prompt batch's time goes (measured, ms)

`tests/cards:write ... read`, second text of 300 tokens and one of 2,048. The timer waits for the card after each part, so nothing overlaps here:
the same 300 tokens take about 1,180 ms (NemoChonk) and 900 ms (Qwen4) without it.

| | NemoChonk, 300 | 2,048 | Qwen4, 300 | 2,048 |
|---|---|---|---|---|
| Card 0: experts, with their copies from RAM | 520 | 1,105 | 128 | 481 |
| The CPU's experts | 481 | 933 | 109 | 576 |
| Card 0: recurrent and attention | 192 | 1,431 | 86 | 714 |
| Card 0: everything else | 73 | 692 | 116 | 776 |
| Card 1: experts | 153 | 343 | 309 | 918 |
| Card 1: recurrent and attention | 110 | 763 | 101 | 859 |
| Card 1: everything else | 53 | 289 | 99 | 527 |

- **Short prompts:** NemoChonk's critical path is card 0's missing experts, which card and CPU now share. Qwen4's is card 1's experts, which are all in its memory.
- **2,048 tokens:** the recurrent blocks are the largest part of NemoChonk's time outside the experts.

## Where loading time goes (measured, files out of the page cache)

| | NemoChonk | Qwen4 |
|---|---|---|
| Load, two runs | 14.8 s, 13.8 s with the file partly cached | 9.0 s, 9.3 s |
| Bytes read (from the headers) | about 52.5 GB | about 23.6 GB |
| Rate while it reads | 2 to 5.5 GB/s, 2 to 3.4 cores busy inside Linux | 2 to 4.2 GB/s, 1.5 to 2.9 cores |

- **The drive isn't the limit.** 4 readers get 5.9 GB/s through the page cache and 6.55 with direct reads, and 8 get no more. So 52.5 GB could
  take 8 to 9 s. Direct reads alone would save about 1 s, and Rattle refuses them on purpose.
- **What was in the way:** the P100's blocks came last, so its 10 to 12 GB went over the x4 link (3.3 GB/s) while the drive waited. The weights lay in
  4 KiB pages (1.7 GB of huge pages in the whole system, 14 to 16 GB now), so there were millions of page faults and pages to pin.
- **Muse Glimmer** reads its file from the SATA SSD, which is the limit there.

## Ceilings (estimates)

The bytes that a token needs, at the measured reading speeds, with nothing else taking time. "Realistic" takes 80% of the cards' speed and
adds the small kernels, the starts of kernels and the choices sent to the CPU.

| | Bytes a token | Only reading | Realistic | What limits it |
|---|---|---|---|---|
| Qwen4 | 1.23 GB dense on card 0, 0.83 + 0.54 on card 1, 0.65 of experts | 7 ms, 147 tok/s | about 80 tok/s | The cards' memory, then some 1,100 kernel starts |
| NemoChonk | 2.86 GB on card 0, 0.87 + 0.86 on card 1, 0.94 of experts | 19.5 ms, 51 tok/s | about 42 tok/s, 50 with more experts on the cards | RAM |
| Muse Glimmer | 24.8 GB, of which about 6.6 in RAM | 211 ms, 4.7 tok/s | about 4.6 tok/s | RAM. Each block more on a card saves about 11 ms |

The old ceilings (89 for Qwen4 and 36 for NemoChonk) didn't come from these measurements. NemoChonk has passed its old one.

## Ideas, by expected time saved per effort

| # | Idea | Model | Removes | Expected gain | Effort | Risk to accuracy | Source | Result |
|---|---|---|---|---|---|---|---|---|
| 1 | Expert kernels that unpack two runs of weights per thread | Qwen4, NemoChonk | Card time | 1.5 to 2.5 ms, 0.6 ms | Small | None, the same bits | Own probe, `tools/probe/expertprobe.cu` | **Kept.** Qwen4 about 4% over four rounds |
| 2 | Helper threads stay awake between blocks | Both | Wake-ups | 10 to 50 us a block | Tiny | None | Own recording | **Kept** |
| 3 | The recurrent memory in registers for single tokens | Both | Card time | 0.5 ms | Tiny | None | Own probe, `tools/probe/deltaprobe.cu` | **Kept** |
| 4 | The card fetches some missing experts while the CPU computes the others | NemoChonk, Qwen4 | Waiting for the CPU | 2 to 3 ms, 0.3 ms | Medium | Rounding only | [HybriMoE](https://arxiv.org/abs/2504.05897), [Apto](https://arxiv.org/abs/2611.01859) | **Kept.** NemoChonk 37.1 to 38.6 tok/s, Qwen4 60.0 to 62.3 |
| 5 | Memory that only long prompts need holds experts while writing | NemoChonk, Qwen4 | Missing experts | 2 to 3.5 ms, 0.6 ms | Large | Rounding only | [Unified GPU memory](https://neurips.cc/virtual/2026/178971), own probe `vmmprobe.cu`  | **Dropped before building.** With a batch of 512, card 0 has 268 slots more and NemoChonk writes at 39.7 instead of 39.4 tok/s. The larger share, memory for the keys and values of long chats, was built on 2026-12-23: `docs/SPEEDUPS.md`, item 35 |
| 6 | Faster product kernels on the CPU, in Rattle | NemoChonk, Qwen4 | CPU time and heat | up to 1.8 ms, 0.7 ms | Medium | None to small | [2-bit CPU kernels](https://arxiv.org/abs/2508.06753), [KTransformers](https://dl.acm.org/doi/10.1145/3731569.3764843)  | **Partly.** The loops would gain under 1%, as RAM is the limit. The waiting between threads around them is gone (idea 12) |
| 7 | One start for many kernels (CUDA graphs), or joined small kernels | Qwen4 | Gaps of 1.25 ms | 0.5 to 1 ms | Large | None | [Launch overhead](https://arxiv.org/abs/2605.30571), [Ostinato](https://arxiv.org/abs/2611.11533), [llama.cpp 17621](https://github.com/ggml-org/llama.cpp/discussions/17621)  | **Kept** for Qwen4: 259 of 1,149 starts joined by hand, 58.8 to 60.9 tok/s, the same bits. CUDA graphs were not tried |
| 8 | One block more of Muse Glimmer on the cards | Muse Glimmer | RAM reads | 11 ms, 5% | Medium | None | Own estimate  | **Dropped** earlier: no block more fits (`docs/SPEEDUPS.md`, 18) |
| 9 | Muse Glimmer's file on the NVMe drive | Muse Glimmer | Cold load | 44 to about 6 s | None | None | `docs/HOST_PROBE.md` | Needs the owner |
| 10 | The CPU computes the missing experts with the fewest uses while a prompt is read | NemoChonk, Qwen4 | Copies to card 0 | 0.3 s for 300 tokens | Small | Rounding only | [HeteroMoE](https://arxiv.org/abs/2611.40668) | **Kept.** 300 tokens: NemoChonk 202 to 247 tok/s, Qwen4 316 to 330 |
| 11 | Huge pages, 8 loading threads, both cards filled at once | All | Loading | 3 to 4 s | Small | None | Own recording, [ServerlessLLM](https://arxiv.org/html/2401.14351) | **Kept.** Qwen4 8.8 to 6.2 s, NemoChonk 14.0 to 12.9 s |
| 12 | No common lock at the start and end of a CPU job, whole copies of results | NemoChonk, Qwen4 | Waiting between threads | 0.5 to 1 ms | Small | None | Own analysis | **Kept.** The step alone is 5 to 8% faster, within the noise for whole models |
| 13 | Copy the experts that the next block will probably need one block early | NemoChonk | Waiting for the CPU | 5 to 8% | Medium | Rounding only | [Speculating Experts](https://arxiv.org/abs/2603.19289) | **Dropped:** 38.5 instead of 39.2 tok/s |
| 14 | The CPU helpers start before the card's kernels are started | NemoChonk | Waiting for the CPU | 0.4 to 0.6 ms | Small | None | Own recording | **Dropped:** 39.2 instead of 39.4 tok/s |
| 15 | 6 instead of 8 threads | NemoChonk, Qwen4 | Heat | -2 to 2% | None | None | Own analysis | **Dropped:** 36.7 instead of 39.3 and 58.9 instead of 65.3 tok/s |
| 16 | Choose the token on the P100 | Qwen4, NemoChonk | A copy of all scores | 0.3 ms, 1.1 to 1.8% | Medium | None | [llama.cpp 17004](https://github.com/ggml-org/llama.cpp/pull/17004) | Not built, under 3% |
| 17 | A mark at the end of the system prompt | Qwen4, NemoChonk | Reading it again in each new chat | 6 to 9 s for a start of 5,000 tokens | Small | None | [FrontierReplay](https://arxiv.org/abs/2611.26020) | Not built. Marks closer together would stop the two cards from overlapping, so the place has to come from the chat format |

## What others report

Their claims, on their hardware. "Here" is an estimate from the measurements above. Each page was opened on 2026-12-22.

| Source | Their claim and hardware | Here |
|---|---|---|
| [Ostinato](https://arxiv.org/abs/2611.11533) | 4 x RTX 4090D: CUDA graphs save 1.9 of 29.4 ms | Idea 7 |
| [Tideway](https://arxiv.org/abs/2611.14848) | RTX 5090: graphs 1.36x, all changes 2.28x | Ideas 5 and 7 |
| [Launch overhead](https://arxiv.org/abs/2605.30571) | Graphs 1.26x on an H100, 1.03x on an L4 | Idea 7: the slower the card, the smaller the gain |
| [HybriMoE](https://arxiv.org/abs/2504.05897) | RTX A6000: 1.33x reading, 1.70x writing | Idea 4 |
| [Apto](https://arxiv.org/abs/2611.01859) | RTX 5080: up to 2.96x and 1.52x | Idea 4 |
| [Apex](https://arxiv.org/abs/2610.23006) | RTX A6000: 33% and 39% more | Idea 4 |
| [KTransformers](https://dl.acm.org/doi/10.1145/3731569.3764843) | 1.25 to 4.09x, with AMX or AVX-512 | This CPU has neither. Its split of work is already here |
| [llama.cpp 12332](https://github.com/ggml-org/llama.cpp/pull/12332) | `Q4_K` in interleaved blocks on AVX2: prompts from 46 to 71 tok/s. One user saw a slowdown and long loading | Idea 6. It needs repacked weights in RAM |
| [vLLM 38256](https://github.com/vllm-project/vllm/issues/38256) | Proposal: a cache of experts scored by use and age, 30 tok/s on an 8 GB laptop card | The cache here already scores by use with a half-life |
| [vLLM 33869](https://github.com/vllm-project/vllm/issues/33869) | Proposal for experts on the CPU, closed | Nothing new |
| [Cascade](https://arxiv.org/abs/2506.20675) | Drafts from the text itself can slow an MoE model by up to 1.5x | `--draft` stays a choice |
| [fastsafetensors](https://arxiv.org/abs/2505.23072) | Loading 4.8 to 7.5x faster | The Muse Glimmer file's SATA drive is the limit, not the reader |
| [HeteroMoE](https://arxiv.org/abs/2611.40668) | Threadripper + RTX A6000, EPYC + H100: 1.16 to 4.40x on large batches | Idea 10: experts with few uses go to the CPU while a prompt is read |
| [CPU-GPU collaboration](https://arxiv.org/abs/2512.16473) | Ryzen 7960X + RTX 4090: up to 4.4x for Mixtral 8x7B | The same split as here while writing |
| [ServerlessLLM](https://arxiv.org/html/2401.14351), [Run:ai Model Streamer](https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer) | Pipelined loading 1.5x; 16 readers 47.6 to 14.3 s on a cloud SSD | Idea 11 |
| [llama.cpp 33698](https://github.com/ggml-org/llama.cpp/pull/33698) | DGX Spark: direct reads into pinned rings, a first answer from about 150 to 9.4 s | About 1 s here, and Rattle refuses direct reads |
| [llama.cpp 17004](https://github.com/ggml-org/llama.cpp/pull/17004) | Choosing the token on the card. No speed given | 0.3 ms a token: Qwen4 1.5 to 1.8%, NemoChonk 1.1% |
| [FrontierReplay](https://arxiv.org/abs/2611.26020) | A800: first token 16 to 89% sooner by reusing starts of prompts | Marks at the end of the system prompt: a new chat with the same 5,000-token start 6 to 9 s sooner |
| [SAM Decoding](https://arxiv.org/abs/2411.10666), [llama.cpp 19164](https://github.com/ggml-org/llama.cpp/pull/19164) | RTX A6000: 18% over other lookup methods. MoE models need long drafts | Qwen4 on copied text 91 to at most about 120 tok/s, nothing on new text |
| [Golden Cove test](https://chipsandcheese.com/p/popping-the-hood-on-golden-cove) | Alder Lake with DDR5-6200 reads at 97% of its peak | 77% here with DDR4. The reason is still open |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | Experts on the CPU with AVX2, no speeds given. Needs Turing or newer | Not for the P100 |

TensorRT-LLM: nothing found on experts kept in RAM. No source explains the 37 to 39.5 GB/s, and Intel's optimization manual could not be opened (403).
`docs/` has only the best rows; ideas that were estimated under 1% or change the results (rebuilding recurrent states) are left out.

### Draft models (estimates only, nothing built)

The owner decided against draft models on 2026-12-22, and for them on 2026-12-24. Since then Qwen4's and Muse Glimmer's are built (`docs/SPEEDUPS.md`).

- **Qwen4's built-in MTP:** each checked token brings its own experts, so an MoE model gains less than a dense one. Reports differ:
  a [16 GB RTX 4080](https://dev.to/rosgluk/qwen-36-27b-and-35b-mtp-vs-standard-on-16gb-gpu-42jd) lost with a 35B MoE model in practice, and an
  [MLX test](https://huggingface.co/KaedeTai/mlx-mtp-graft) gained nothing at 59% accepted. None of them kept experts in RAM.
- **Muse Glimmer's DFlash:** a token reads about 6.6 GB from RAM whether 1 or 4 tokens are checked, so this model would gain the most.
  How many drafts it accepts is unknown.

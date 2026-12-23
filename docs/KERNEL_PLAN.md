# Plan for faster card kernels (2026-12-22)

What the cards' kernels take while a model writes one token, how fast they could be, and what to build, in order.
"Measured" is from this computer today. "Estimate" is worked out from measurements. Results are added under each idea as they come.

## 1. Baseline (measured)

- Commit `17a4850`, program `logs/resume/final` in `Engine-speed`. Speeds without recording, from `docs/BENCHMARKS.md`:

| Writing, tok/s (ms a token) | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| After 300 tokens | 63.9 (15.6) | 39.4 (25.4) | 4.7 (213) |
| After 2,048 | 64.4 | 43.1 | 4.4 |
| After 8,000 | 54.1 | 38.4 | not run |

- Commands: `BIN=... IDS=... TOKENS=128 tools/speed.sh qwen4|nemochonk LABEL`, for Muse Glimmer `TOKENS=32 tools/speed.sh muse LABEL`. They use
  `--temp 0 --draft none` and contexts of 65,536, 65,536 and 32,768.
- Kernel times: `nsys profile -t cuda -s none`, 300 tokens read twice, 96 written (Muse Glimmer 24). The last 60 (20) tokens count.
  While recording, a token takes 16.57, 26.13 and 238.6 ms, so the shares below are of these times.
- Clocks under load: 3060 Ti 1,920 to 1,935 MHz, P100 1,328 MHz (its highest). 61 to 67 and 51 to 53 degrees. No throttling seen on the cards.
- Plain reads of the cards' memory, the "possible" rate below: 561 GB/s (3060 Ti) and 436 GB/s (P100), measured earlier.

## 2. Where the time goes (measured)

Only one card works at a time for a single token, so each millisecond saved on either card is one saved for the token. The exception is
NemoChonk's experts on card 0, which partly overlap with the CPU's.

### Qwen4, 16.57 ms

| Kernel, card | ms | Share | Bytes a call | Rate, GB/s | Of the possible | Limit |
|---|---|---|---|---|---|---|
| `multiply_q80split`, P100 | 3.64 | 22.0% | | | | |
| - scores, 248,320 x 2,048 | 1.43 | | 540 MB | 379 | 87% | memory |
| - 12,288 x 2,048 | 0.97 | | 26.7 MB | 330 | 76% | loading `x` for each row, latency |
| - 8,192 x 256 and x 2,048 | 0.65 | | 2.2 and 17.8 MB | 192 (small) | 44% | latency |
| - 2,048 x 4,096 | 0.54 | | 8.9 MB | 257 | 59% | latency: 36 warps for each SM |
| `multiply_q80split`, 3060 Ti | 2.12 | 12.8% | the same shapes | 528, 348, 354 | 94, 62, 63% | memory for the large one, else latency |
| Experts' `inner_pairs`, `outer_pairs`, P100 | 1.40 | 8.4% | 9.4 and 5.8 to 6.9 MB | 193, 157 to 168 | 36 to 44% | compute (unpacking) |
| The same, 3060 Ti | 1.29 | 7.8% | the same | about 330 | 59% | compute and latency |
| `match` and `collect`, both cards | 0.74 | 4.5% | 0.8 MB each | 29 to 31, 14 to 17 | 3 to 6% | **latency: 12 blocks on 38 and 56 SMs, loads one after another** |
| Shared expert's `inner`, `outer`, both | 0.70 | 4.2% | 2.2 and 1.1 MB | 320, 163 | 37 to 57% | latency |
| `mix_down`, both | 0.69 | 4.2% | 2.3 MB | 310, 220 | 50 to 55% | latency |
| `inject_norm` and `mix_sum`, both | 0.68 | 4.1% | under 0.1 MB | | | latency |
| `route` and the router's product, both | 0.59 | 3.6% | 2.1 MB | 390, 263 | 60 to 70% | latency |
| Copies to card 0 (experts that come in) | 0.60 | 3.6% | 0.6 to 0.7 MB | 22 | | PCIe, partly beside other work |
| Gaps between kernels, both | 1.22 | 7.3% | 967 gaps | | | starting kernels |

`delta_reg` (2.3%), the copy of all scores from the P100 (0.30 ms, 1.8%) and the rest are under 3% each.

### NemoChonk, 26.13 ms

| Kernel, card | ms | Share | Rate, GB/s | Of the possible | Limit |
|---|---|---|---|---|---|
| Copies to card 0 (missing experts) | 5.79 | 22.1% | 17 | | PCIe, beside the CPU's experts |
| `multiply_q80split`, 3060 Ti | 6.04 | 23.1% | 535 (large), 439 to 499 | 78 to 95% | memory, latency for the small ones |
| `multiply_q80split`, P100 | 5.60 | 21.4% | 370 (scores), 308 to 326, 217 | 50 to 85% | loading `x` for each row, latency |
| Experts, 3060 Ti | 3.12 | 11.9% | about 265 to 390 | 47 to 70% | compute, latency |
| Experts, P100 | 1.00 | 3.8% | 160 to 175 | 37 to 40% | compute (unpacking) |
| `match` and `collect`, both | 0.88 | 3.4% | 5 to 15 | 1 to 3% | latency |
| Gaps, both | 1.31 | 5.0% | | | starting kernels |

### Muse Glimmer, 238.6 ms

| Kernel, card | ms | Share | Rate, GB/s | Of the possible | Limit |
|---|---|---|---|---|---|
| The CPU's blocks | about 177 | 74% | | | RAM. No card kernel helps |
| `multiply_q6k_decode`, P100 | 22.6 | 9.5% | 273 | 63% | compute (unpacking) and loads of 2 bytes |
| `multiply_q80split`, P100 | 17.1 | 7.2% | 314 to 341 | 72 to 78% | loading `x` for each row |
| `multiply_q6k_decode`, 3060 Ti | 7.4 | 3.1% | 541 | 96% | memory: done |

## 3. Best possible gain (estimates)

"Best" is the plain-read rate for everything, which no kernel reaches. "Expected" is what I plan with.

| Kernel | Qwen4 best, expected | NemoChonk | Muse Glimmer |
|---|---|---|---|
| Q8_0 products, P100 | 1.0, **0.6 ms** | 1.7, **1.0 ms** | 4, **2.5 ms** |
| Q8_0 products, 3060 Ti | 0.5, 0.2 | 1.3, 0.5 | under 1 |
| `match`, `collect` | 0.7, **0.5** | 0.8, **0.6** | has its own kernel |
| Experts, P100 | 0.8, 0.4 | 0.6, 0.25 | none |
| Experts, 3060 Ti | 0.5, 0.2 | 1.5, 0.3 (partly beside the CPU) | none |
| Mixers: `up` with `mix_sum` in one kernel | 0.4, 0.3 | small | none |
| Shared expert beside other work | 0.5, 0.3 | 0.5, 0.2 | none |
| `inject_norm`, `mix_down`, `delta_reg`, `read_streams` | 0.6, 0.2 | 0.4, 0.15 | under 1 |
| Q6_K products, P100 | none | none | 8.5, **5 ms** |
| All expected | **2.7 of 15.6 ms: about 77 tok/s** | **3.0 of 25.4 ms: about 44.6** | **7.5 of 213 ms: about 4.9** |

Dropped here, as they can't reach 1%: `convolve`, `turn`, `soften`, `gather`, `store`, `choose`, `norm`, `table_gate`.

## 4. Ideas, by expected time saved for the effort

| # | Idea | Kernel, card | What it uses | Expected | Effort | Risk | Tried before? |
|---|---|---|---|---|---|---|---|
| 1 | **Many small blocks and loads side by side** in attention: a warp for each key, and `collect` loads its 64 values before it adds them in the same order | `match`, `collect`, both | Loads that don't wait for each other overlap; 12 blocks leave most SMs idle [D1] | Qwen4 +2.1 tok/s, NemoChonk +1.0, more with long texts | Small | None, the same order | Reading each key once was (row 22). The block shape wasn't |
| 2 | **2 to 8 rows for each warp** with one vector, and the next parts of a row loaded ahead | `multiply_q80split`, both, first the P100 | `x` takes 4 times the bytes of the weights. More rows for each load of `x` spare the P100's 24 KB L1 [D1] | Qwen4 +3.4, NemoChonk +2.4, Muse +0.05 | Small: the kernel for 2 to 16 vectors exists | None, the same order for each lane | For Q6_K and for 2 to 16 vectors. Never for Q8_0 with one vector |
| 3 | **`up` and `mix_sum` in one kernel**: a warp has the 4 rows whose results are added | New `mix_up`, both, Qwen4 | One start less, `x` loaded once for 4 rows | +1.2 | Small | None | Estimated earlier at under 0.3 ms, not built |
| 4 | **Bytes to floats without conversions**: put the bits into a float's mantissa and take the offset away in a fused multiply-add | Experts and Q6_K, both | Both cards convert only 16 integers to floats a clock and SM [D2], against 64 and 128 float operations. The step is exact, so the bits stay | Qwen4 +1.6, NemoChonk +0.4, Muse +0.1 | Medium | None if exact, tested over all codes | No. `MXFP4` has a similar trick already |
| 5 | Q6_K with 4-byte loads that are aligned, and the next block loaded ahead | `multiply_q6k_decode`, P100 | Two loads of 2 bytes take two instructions and two cache lookups | Muse +0.05 | Medium | None | KROWS was, loads ahead weren't |
| 6 | The shared expert's first product in the same start as the router's | `inner<Q80>` with `multiply<F32>`, Qwen4 | Neither fills the card, so blocks of both run side by side | +1.2 | Medium | None | No |
| 7 | Loads ahead in the small kernels | `inject_norm`, `mix_down`, `delta_reg`, `read_streams` | As in 1 | Qwen4 +0.8, NemoChonk +0.2 | Small | None | No |
| 8 | Choose the token on the P100, or send only the best scores | New kernel | 1 MB less over a 3.3 GB/s link | Qwen4 +1.0, NemoChonk +0.5 | Medium | None for greedy; sampling needs its candidates | Estimated at under 3%, not built |

Not planned: `mma.sync` for one vector (every shape has 8 columns, so 7 of 8 products would be wasted [D3], and the large products reach 94%),
CUDA graphs (starting them again is only cheap from Ampere on [D4], card 0 waits for the CPU in each block, and the gaps on the P100 are only 0.3 ms),
kernels that keep running and wait for a flag (NVIDIA doesn't guarantee that others start meanwhile), `__dp4a` (measured slower), half floats for `x` (other results).

Documentation, opened today:
- [D1] [Pascal tuning guide](https://docs.nvidia.com/cuda/pascal-tuning-guide/index.html): the P100 keeps global loads in its L1, 32 bytes at a time.
  [Programming guide 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html), 18.5: 24 KB of L1 for each SM.
- [D2] The same guide's table of arithmetic throughput. Compiled for `sm_60`, `__dp4a` is an error: it needs `sm_61`.
- [D3] [PTX manual 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html), `mma`. The P100 has none.
- [D4] [NVIDIA on graph launches](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/).
- Not confirmed by any document: the rates of `prmt` and `bfe` on the P100, and the size of its L2 (3 or 4 MB). The tests decide.

## 5. Test for each idea, with its rule

Each prototype runs beside the current kernel on real shapes, 200 warm calls, median and spread, times from kernel start to a finished
synchronization, on both cards. "Same bits" means every result, compared as integers, also with rows that don't fill a tile.

| # | Smallest test | Keep | Drop |
|---|---|---|---|
| 1 | 396 and 2,048 tokens, 2 x 8 heads of 256 (Qwen4) and 1 x 16 (NemoChonk), floats | Same bits, both kernels together 30% faster on both cards | Under 15% |
| 2 | `multiply_q80split_rows<1, 1/2/4/8>` as it is, on the seven shapes above | Same bits, 5% faster for a shape on a card. Chosen for each shape and card | Under 3% |
| 3 | 8,192 x 256 with `mix_sum` behind it | Same bits, 25% faster than both together | Under 10% |
| 4 | Q5_K, Q4_K, Q6_K experts in `tools/probe/expertprobe.cu`, all codes checked | Same bits, 8% faster on the P100 | Under 4% |
| 5 | 19,968 x 6,656 on the P100 | Same bits, 8% faster | Under 4% |
| 6 | Router and shared expert's product in one start | Same bits, saves 4 us a block | Under 2 us |
| 7 | Each kernel alone | Same bits, 15% faster | Under 7% |
| 8 | Greedy only, with the time of the copy | 0.2 ms less a token | Under 0.1 ms |

In the engine: the same bits of the scores as the baseline (a text of 300 tokens and 128 written), then baseline and new program in the order A B B A.
Keep if the kernels' time in a recording falls by at least half of what the prototype promised, and the speed doesn't fall. A single step of 1 to 3%
is within the noise of whole runs, so the total is judged by all kept steps together.

## 6. Order of work

1. Idea 1 (`layers.cu`) and idea 2 (`products.cu`) don't touch the same files. They are prototyped at the same time.
2. Idea 3 follows 2, since it uses the same loop. Then a new recording.
3. Idea 4 (`experts.cu`, `pairs.h`), then 5 (`products.cu`) with what 4 shows.
4. Ideas 6 and 7, then 8 if it is still worth 1%.

- Subagents write prototypes and read SASS. Only the main thread uses the cards. Builds stop during measurements.
- Ideas 2 and 5 both change how products are started, so not at the same time.
- 3 replaces the 8,192 x 256 case of 2, so their gains must not be added.
- Work stops when the ideas that are left can't bring about 3% together.

## 7. Decisions for Chris

None that block the work. All ideas keep the same bits and the same precision. Later: merging this branch and `speed-2026-12-22` into `main`.

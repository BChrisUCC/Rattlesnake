# Plan for faster card kernels (2026-12-22, finished 2026-12-23)

What the cards' kernels take while a model writes one token, how fast they could be, and what to build, in order.
"Measured" is from this computer today. "Estimate" is worked out from measurements. **Sections 0 to 0e have the results.** Sections 1 to 7 are the plan
as it was written before the first kernel.

## 0. Results (2026-12-22, measured)

Branch `kernels-2026-12-23`, on top of `17a4850`, both in `main` since 2026-12-23. All kept kernels give the same bits as those they replace.

| Writing, tok/s | Qwen4 before | after | NemoChonk before | after | Muse Glimmer before | after |
|---|---|---|---|---|---|---|
| After 300 tokens | 65.2 (63.1 to 66.4) | **77.2** (73.0 to 79.7) | 39.4 (38.2 to 39.9) | **45.0** (43.0 to 45.8) | 4.5 (4.4 to 4.5) | 4.6 (4.5 to 4.6) |
| Expected by section 3 | | about 77 | | about 44.6 | | about 4.9 |
| After 2,048, one run | 62.9 | **75.5** | 42.2 | **49.4** | not run | |
| After 8,000, one run | 55.1 | **69.7** | 36.4 | **44.1** | not run | |

Muse Glimmer stayed below the expectation, since most of that was idea 5, and the prototypes showed that its loads don't pay on the P100.

### What became of each idea

"Alone" is the prototype beside the old kernel on real shapes, 200 warm calls, median, start and synchronization included. Each prototype is in
`tools/probe/`, compares every bit, and has a size that doesn't fill a tile where the kernel allows one.

| # | Idea | Alone: 3060 Ti, P100 | Decision |
|---|---|---|---|
| 1 | A warp for each key, and `collect` loads 16 of its 64 values at a time (`match_one`, `collect_one`) | After 397 tokens `match` 80 to 88%, 86 to 93% less and `collect` 77%, 66 to 70% less. After 2,203 tokens 51 to 74%, 64 to 79% and 59 to 67%, 65 to 71% | **Kept** |
| 2 | More rows for each warp or loads ahead, for one vector (`multiply_q80split_one`) | 3060 Ti: 19% less for 4,096 columns, 3 to 7% for the others, nothing for the scores. P100: 12% for the scores (378 to 428 GB/s), 13 to 40% for the others. The best size differs by card and row length | **Kept** |
| 3 | `up` and `mix_sum` in one kernel (`mix_up`), all loads first | 18%, 21% less | **Kept**, although the rule asked for 25%: it is one kernel start less in each of 80 places |
| 4 | Bytes to floats without conversions, for the experts | On its own nothing: 0 to 16% less for single cases, others slower | First **dropped**. With 4b it pays for two formats |
| 4b | New: all loads of a step before all arithmetic, and `prmt` tables that unpack 4 weights at once (`readers.h`, `inner_first`, `outer_first`) | MXFP4 inner 15%, 17% and outer 55%, 25% less. Q4_K inner 2%, 12 to 14% less | **Kept** for MXFP4, and for Q4_K and Q5_K inner. Q6_K and IQ4_XS and the other outer products got up to 25% slower on the P100, so they keep the old kernels |
| 5 | Q6_K with aligned loads, on the P100, for Muse Glimmer | Not built | **Dropped** by the stop rule: the kernel is 22.6 of 238 ms, so 8 to 15% less is under 1.5%. The same loads made the Q6_K experts slower on the P100 |
| 6 | Shared expert beside the router's product | Not built as one start. Instead each kernel got faster: `outer_q80` 40%, 25% less, `inner_q80` 25% less on the P100 only | **Kept**, `inner` stays on the 3060 Ti (1 to 3%) |
| 6b | New: choose the experts with one warp that keeps its codes in registers (`route_warp`) | 29%, 33% less | **Kept** for Qwen4. The same for NemoChonk's 512 experts was 4% faster to 8% slower: **dropped** |
| 6c | New: floats of the router in loads of 16 bytes | 4%, 14 to 35% less in the prototype, but only 2 to 6% in the engine: the prototype's copy of the old kernel was slower than the engine's | **Dropped** after measuring it in the engine |
| 7 | Loads ahead in the small kernels | `mix_down` 17%, 14% less, `inject_norm` 25%, 26%, NemoChonk's `read_streams` 38%, 40% | **Kept**. `read_streams_ahead` was first built for 4 streams and never ran, since NemoChonk has 3. A recording showed it. `delta_reg` **dropped** unbuilt: 2 MB in and out take 60 to 75% of its time at the cards' full rate |
| 8 | Choose the token on the P100 | Not built. Instead the scores are copied in 8 parts while the rest is computed, and the CPU finds the best one 32 at a time: from the end of the output product to the next token 578 before, about 100 us now | **Kept** |
| 9 | New: the experts' choices are copied while the shared expert runs | The card no longer waits for the copy | **Kept** |
| 10 | New: other kinds of pinned memory for the copies to the 3060 Ti | All give 23 GB/s. In the engine it is 18 GB/s, since the CPU's experts read the same RAM | **Dropped** |

**What was learned:** a card waits for a load that comes after arithmetic on the load before, so moving all loads of a step to its start
often gave more than fewer instructions did. More rows or more loads ahead also take registers, so fewer warps fit: each kernel has a best size
that has to be measured on each card.

**Left out by the stop rule** (together about 2% for Qwen4 and NemoChonk, under 1.5% for Muse Glimmer): idea 5, `delta_product_reg`, `convolve`,
BF16 products, and NemoChonk's expert choice. What NemoChonk waits for now are the experts on the CPU and the copies to the 3060 Ti, not kernels.

### Kernel times in recordings, ms a token

| | Qwen4, 3060 Ti | Qwen4, P100 | NemoChonk, 3060 Ti | NemoChonk, P100 |
|---|---|---|---|---|
| Q8_0 products | 2.12 → 1.66 | 3.64 → 2.87 | 6.04 → 5.66 | 5.60 → 4.59 |
| Attention (match, collect) | 0.33 → 0.07 | 0.41 → 0.14 | 0.52 → 0.10 | 0.36 → 0.09 |
| Experts inner | 0.71 → 0.69 | 0.77 → 0.71 | 1.15 → 0.86 | 0.48 → 0.40 |
| Experts outer | 0.58 → 0.58 | 0.63 → 0.64 | 1.96 → 1.10 | 0.52 → 0.39 |
| Shared expert | 0.34 → 0.26 | 0.36 → 0.27 | – | – |
| `mix_down` | 0.35 → 0.31 | 0.34 → 0.32 | – | – |
| `mix_sum`, now `mix_up`* | 0.12 → 0.34 | 0.12 → 0.37 | – | – |
| `inject_norm` | 0.20 → 0.11 | 0.24 → 0.17 | – | – |
| Choice of experts | 0.15 → 0.09 | 0.18 → 0.12 | 0.19 → 0.19 | 0.07 → 0.08 |
| Router's product | 0.13 → 0.13 | 0.13 → 0.13 | 0.32 → 0.32 | 0.09 → 0.09 |
| `read_streams` | – | – | 0.42 → 0.20 | 0.21 → 0.12 |
| Recurrent memory (`delta`) | 0.18 → 0.18 | 0.20 → 0.23 | 0.25 → 0.25 | 0.14 → 0.15 |
| Copies to the card | 0.60 → 0.60 | 0.01 → 0.01 | 5.79 → 5.58 | 0.01 → 0.01 |
| Copies from the card | 0.05 → 0.08 | 0.30 → 0.30 | 0.07 → 0.08 | 0.32 → 0.32 |
| The rest | 0.31 → 0.32 | 0.25 → 0.28 | 0.59 → 0.60 | 0.29 → 0.30 |
| **All** | 6.17 → 5.41 | 7.59 → 6.56 | 17.29 → 14.94 | 8.09 → 6.54 |

\* The matrix of the old `up` was a Q8_0 product, so it counts there on the left side. A whole token while recording: Qwen4 16.57 → 13.03 ms, NemoChonk 26.13 → 22.95 ms.
The largest product, the scores on the P100, went from 379 to 418 GB/s in the recordings, of 436 possible.

### Risks and limits of the new kernels

- Each says in a comment what it uses and what would break it. The choice of size is by card (`has_tensor`), measured on these two cards only.
- `readers.h` needs rows that start at multiples of 16 bytes (Q4_K, Q5_K) or 8 (MXFP4), and `outer_q80` a multiple of 4 blocks. The shim checks both
  and takes the old kernel otherwise. MXFP4 scale bytes above 250 (weights near 2^123 and more) would give
  wrong weights, where the old kernel was right. NemoChonk's are 61 to 125 (`tools/probe/mxfp4_scales.py`), and a file with such weights would be damaged.
- Not measured alone: `multiply_q80split_one` for 12,288 columns and for 4,096 to 6,656 columns on the 3060 Ti.
- The early copies (`shim_early_...`) depend on the order of the calls in `engine/cards/src/room.rt` and `pass.rt`: nothing may write to a buffer
  that is still being copied. That is tested through whole-model runs and was read through by a second reviewer, not proved.

## 0b. Muse Glimmer's 4-bit file (2026-12-22 and 2026-12-23, measured)

The owner replaced Muse Glimmer's `UD-Q6_K_XL` file by `UD-Q4_K_XL` (14.61 GiB). All its matrices are `Q4_K` and it fits on the two cards, so the
plan's numbers for this model no longer apply. `Q4_K` had no kernels of its own for one or many vectors. `tools/speed.sh muse`, `--ctx-size 32768`,
nothing else running, 0 bytes in swap:

| After | Reading before | after | Writing before | after |
|---|---|---|---|---|
| 300 tokens | 85 tok/s | **256** | 9.2 tok/s | **25.3** |
| 2,048 | 81 | **343** | 7.6 | **24.7** |
| 8,000 | 68 | **287** | 6.7 | **24.1** |

| What | Alone: 3060 Ti, P100 | Decision |
|---|---|---|
| `multiply_q4k_one`: a warp for 2 rows (3060 Ti), 4 or 8 (P100), all loads of two blocks at once, a nibble put into a float with one `prmt` | 36 to 45%, 50 to 64% less | **Kept**, other rounding, error against FP64 the same or lower. A version with the same bits gave 31%, 51% |
| `tensor_q4k`: Tensor Cores, weights as whole numbers from 0 to 15, inputs of 24 bits | 62 to 86% less, not on the P100 | **Kept**, error 2.0e-7 to 5.7e-7 against 1.7e-7 to 4.3e-7 |
| `ahead_tiles`: each thread loads the next strip before it computes with this one, for `Q4_K` and `Q8_0` | P100, against the better of the two old sizes: 3 to 50% less for `Q4_K` with 20 to 512 vectors, 11 to 21% for `Q8_0` with more than 32 | **Kept** on the P100, the same bits. For `Q8_0` and up to 32 vectors the old kernel is faster and stays. Without the loads it would only be 5% faster still |
| `attn_tiles`, `attn_join`: 32 questions and 32 keys at a time, so that 16 heads share the loads of their keys. One token's keys are split into up to 38 or 28 parts | 128 tokens: 81 to 82%, 81 to 84% less. One token after 2,100: 94%, 89%, after 8,000: 96%, 94% | **Kept**, error 1.0e-6 to 1.8e-6 against 0.9e-6. The old kernel stays for up to 7 tokens with up to 64 keys. For 2 to 7 tokens with more keys it stayed until 2026-12-23, see the later table |
| `norm_ahead`: both norms load all their numbers at once | 50%, 62% less for one token | **Kept**, the same bits |
| The output matrix on the last card instead of the processor | a token's last step 37.8 to 2.6 ms | **Kept** when it fits beside the blocks |
| Both cards at once while reading, also without guests | a text of 3,300 tokens 159 to 223 tok/s | **Kept**, the same bits (`RATTLE_OVERLAP=0` turns it off) |
| The 3060 Ti does 9 of the P100's blocks while 64 tokens or more are read, with their weights from RAM | reading 195 to 256, 231 to 343, 206 to 287 tok/s | **Kept**, other rounding (`RATTLE_GUESTS=0` turns it off) |

Checked on the final kernels: the official code's top token at all 5,271 positions, the same scores for 3,300 tokens with the cards at once and in
turns, and the same scores as before for Qwen4 and NemoChonk. The official code's written text: the same first 32 tokens
for 24 of 24 prompts, and perplexity 4.049964 against 4.049957 for 10,000 tokens (the same with the borrowed blocks).

**The borrowed blocks** (`Guests`, `Visit` in `engine/cards/src/muse_glimmer_pass.rt`). In a recording the 3060 Ti was busy for 36% of the reading time and
else waited for the P100. A block costs the P100 about 21.6 ms for 128 tokens and the 3060 Ti 9.1, plus 11.7 ms to copy its weights beside the
block before. The first version gave 294 tok/s for 2,400 tokens, since a card's copies in one direction run one after another, in the order of the calls:
- The next guest's keys and values (3 MB) waited for the weights of the guest after it (272 MB), so a guest cost 21 ms. They now go first: 321 tok/s.
- The next batch's hidden states (3.4 MB) waited for the four lent blocks on their way back (1.1 GB), 47 ms a batch. They now go first: 344 tok/s.

With 9 blocks both cards are about equally busy.

**Passes of 2 to 16 tokens** (short messages, and checking drafted tokens) still used the general `multiply` for `Q4_K` and the old attention. Milliseconds in the whole
model, after 256 tokens:

| Tokens | 1 | 2 | 3 | 5 | 9 | 16 |
|---|---|---|---|---|---|---|
| before | 39 | 110 | 143 | 175 | 302 | 445 |
| after | 39 | **47** | **58** | **87** | **161** | **216** |

| What | Alone: 3060 Ti, P100, 6,656 columns and 19,968 rows | Decision |
|---|---|---|
| `multiply_q4k_few`: `multiply_q4k_one` for 2 to 8 vectors, weights loaded and turned into floats once | 2 vectors: 356 to 170 us, 715 to 228. 5: 743 to 292, 1,359 to 472. 8: 1,114 to 478 (Tensor Cores 418), 2,031 to 738 | **Kept**, the bits of `multiply_q4k_one` for each vector (`tools/probe/fewprobe.cu`). On the P100 for up to 24 vectors, on the 3060 Ti for up to 7 |
| The same without branches for rows past the end, and with addresses computed once | 7 to 14% less again | **Kept**, the same bits |
| `__ldg` for the inputs, or 8 rows for all | no gain, or slower from 8 vectors on (255 registers) | **Dropped** |
| That kernel for a single vector | within 3% of `multiply_q4k_one` | **Dropped**, the cards' memory is the limit |
| Attention for 2 to 7 tokens: `attn_tiles` with parts, one token after another | after 8,000 tokens about 44 to 10 ms for 5 tokens in all blocks | **Kept**, each token has the bits it would have alone, if the pass starts after token 64. Before that the old kernel stays, and also with a batch size under about 45, for want of room |
| The drafter's attention over 2,048 tokens: keys loaded once for the 4 heads that share them, in 8 parts (`draft_parts`, `draft_join`) | the drafter's blocks 17.4 to 11.0 ms on the P100, 2 drafted tokens | **Kept** |

The limit is arithmetic, not loading: with all loads left out it takes nearly as long. Of 775 instructions for 4 rows and 4 vectors, 328 are the products themselves.

**What is left:** a written token takes about 39 ms, and the large products run at 85 to 96% of the cards' memory speed. More lent blocks would let guests
arrive before they are needed, so that a guest costs 9.1 instead of 11.7 ms: an estimated 5% for reading, 1.2 GB more RAM, and less than 3% for a
question of 2,000 tokens with an answer of 300. That isn't built.

## 0c. Passes of a few tokens for Qwen4 and NemoChonk (2026-12-24, measured)

A pass of 2 tokens took 1.7 times as long as one of 1 on Qwen4 and 1.9 times on NemoChonk. The kernels and the paths made for a single token weren't used.

| Tried | Result | |
|---|---|---|
| `Q8_0` products of 2 to 5 vectors with the number known to the compiler (`multiply_q80split_few`) | scores of 2 vectors on the P100 1,884 to 1,285 us, one vector 1,269. 5 vectors on the 3060 Ti 1.1 ms, with Tensor Cores 5.0 | **Kept**, the bits of one vector |
| The card fetches some of the missing experts, as for one token | with the row above, 21.9 to 18.6 ms for 2 tokens | **Kept** |
| Joined mixers and the shared expert's kernels for a few tokens, attention one token after another up to 3 | 18.6 to 18.1 ms | **Kept**, the same bits |
| Scores copied while the card makes the others | 18.1 to 17.2 ms | **Kept**, the same bits |
| Experts grouped as for 64 tokens | 45 ms | **Dropped** |

**What is left** of the 4.5 ms that a second token costs: about 2.1 ms are its experts on the cards, and 1 ms those on the processor. A wrong draft costs no second pass on Qwen4 since the same day (`docs/SPEEDUPS.md`, section 2).

## 0d. Kernels for the small formats (2026-12-24, measured)

Every format but Q4_K, Q6_K and Q8_0 used one general kernel. Speeds before and after: `docs/BENCHMARKS.md`.

| Tried | Result | |
|---|---|---|
| Kernels for 1 to 16 vectors for Q2_K, Q3_K, Q5_K, IQ4_XS, IQ1_S, IQ1_M and IQ2_XXS to IQ3_S (`gpu/shim/lanes.h`, `tensor_runs`) | one vector with Q3_K 346 to 765 billion products/s on the 3060 Ti, 198 to 513 on the P100 | **Kept** |
| Tensor Cores from 5 vectors on for all of these but IQ1_M, IQ2_XS and IQ2_S, with exact whole-number products | 64 vectors on the 3060 Ti: Q3_K 2,952 to 8,776 | **Kept** |
| Q3_K read with fewer 8-byte loads | P100 14% more for one vector, the 3060 Ti 8% slower, the P100 29% slower for four | **Dropped** |

## 0e. Large pictures (2026-12-24, measured)

A picture of 896x896 took 8.7 s with NemoChonk and 5.9 s with Muse Glimmer on the 3060 Ti.

| Found | Changed | |
|---|---|---|
| About half to two thirds of the time was attention with one read of the keys for 16 queries | 32 queries share the keys in shared memory (`sight_attend`, `gpu/shim/sight.cu`) | **Kept** |
| Most of the rest was FP32 tiles for BF16 and F16 matrices | `tensor_halves` (`gpu/shim/tensor.cu`) uses the Tensor Cores: an input is the sum of three BF16 or two F16 numbers, so nothing of it is lost. 4.4 against 2.1 thousand billion products/s | **Kept** |

After both, the P100 still needed 7.4, 5.9 and 2.5 s (from 8.9, 8.0 and 3.1), at 123 ms for each of NemoChonk's attentions. Its threads copied keys and values to the shared memory one number after another, and waited for the card's memory each time. With all loads before the first store it is 54 ms. Loading four columns at once from the shared memory brought nothing.

Now, on the 3060 Ti: NemoChonk 2.4 s, Muse Glimmer 2.6, Qwen4 0.7 (from 2.1). On the P100: 5.4, 5.0 and 2.1 s. There 46% of NemoChonk's time is matrix products, 31% attention and 19% copying weights to the card.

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

## 8. Post-review kernel updates (G1, G2, G6 — 2026-12-29)

Merged locally into `main` (`5d2dfed`, not pushed):
- **Turned MXFP4 guest layout (`G1`, `shim_outer_turned` / `shim_grouped_outer_turned`, `RATTLE_TURN_GROUPED`):** keeps resident `experts` row-major (avoids the decode regression seen when turning resident experts: 45.6–72.0 vs 81.8 tok/s) while keeping prefill `guests` in turned layout to skip all `turn_back` calls. With `RATTLE_TOGETHER_FROM=4` (down from 8), NemoChonk 8k prefill rose `529.4 → 560.0 tok/s` (+5.8%) and 300-token prefill `241.8 → 264.6 tok/s` (+9.4%).
- **Double-buffered `cp.async.cg.shared.global` (`G6`, `tensor_product_cpasync<8, 4>` in `engine/gpu/shim/tensor.cu`, `RATTLE_CP_ASYNC`):** on `sm_80+` with `blocks % 8 == 0` (16-byte aligned Q8_0 rows; MXFP4 rows are 17-byte blocks so skipped), pipelines 32×16-byte copies per warp (+8 KB shmem → 33 KB total). NemoChonk 8k prefill rose `556.7 → 611.4 tok/s` (+9.8% over `G1`; **620.0 tok/s** combined on `main`).
- **`G2` kernel & register fixes (`RATTLE_FIX_SPILLS`, `RATTLE_MUSE_FAST_DRAFT`):** `outer_first` for `Q4_K`/`Q5_K` (`experts.cu`, Qwen4 write 128 `73.4 → 75.2 tok/s`), `multiply_nvfp4<8,4>` base+stride (`products.cu`, `251 → 239` regs, 0 spills via `ptxas -v`), `Q4Strip`/`NvStrip` `count > 32` guard (`tiles.cu`), and `multiply_q4k_one<1>` for `wide` (`products.cu`).
- **Dropped in `G2`:** replacing `multiply_q4k_few<8, 6/7>` with `<4, 6/7>` regressed Muse 8k verify passes `53.4 → 49.1 tok/s` (-8.1%) because `<8, 6/7>` loads `x` once for 8 rows; reverted.

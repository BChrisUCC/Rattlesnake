# Benchmarks (2026-12-19, updated 2026-12-29)

The sections are in the order of their dates, but for the last three (Muse Glimmer's two files, and passes of a few tokens with Qwen4's drafter), and a later one replaces the speeds of an earlier one.
Since the evening of 2026-12-23 the run scripts have a context of 262,144 tokens, and 163,840 for Muse Glimmer. In the sections before "what a context of 262,144 tokens costs",
"the run scripts' settings" are those of before: 65,536, and 32,768 for Muse Glimmer.

- **Qwen4 and NemoChonk with the scripts' context of today:** "flexible memory on both cards", without drafts. `run-qwen4.sh` drafts since 2026-12-24, see "Qwen4's own drafter" under "passes of a few tokens". What the long context cost before that is under "what a context of 262,144 tokens costs".
- **The same with 65,536 tokens:** that section too. For writing, "second round" and "memory for long chats holds experts" have more runs, and for reading, "Qwen4 and NemoChonk read faster".
- **Muse Glimmer:** the section on its `UD-Q4_K_XL` file, measured with 32,768. Its writing speed with larger contexts is under "what a context of 262,144 tokens costs".

## 2026-12-19, first table

`tools/bench.sh` made this table. Each run reads 4 texts (Qwen4: 85, 172, 216 and 600 tokens; NemoChonk: 81, 86, 101 and
600) and writes 128 tokens after each, always the likeliest. Context 4096, batch 512, 8 CPU threads, the planner's own
split, nothing else running. One run each. The texts of the two models differ, so don't compare the models by them.

| Model | Where | Read, tokens/s | Written, tokens/s | Uses of experts with a slot | Swap, bytes |
|---|---|---|---|---|---|
| qwen4 | CPU, 8 threads | 17.3 | 8.5 | none on cards | 0 |
| qwen4 | 3060 Ti and CPU | 250.4 | 56.0 | 54.33% | 0 |
| qwen4 | P100 and CPU | 108.4 | 36.2 | 72.47% | 0 |
| qwen4 | Both cards and CPU | 238.8 | 57.3 | 83.78% | 0 |
| nemochonk | CPU, 8 threads | 13.2 | 5.6 | none on cards | 0 |
| nemochonk | 3060 Ti and CPU | 150.5 | 39.6 | 26.51% | 0 |
| nemochonk | P100 and CPU | 69.8 | 26.9 | 43.50% | 0 |
| nemochonk | Both cards and CPU | 158.8 | 36.1 | 51.72% | 0 |

- **Longer prompts read faster.** One text of 2,200 tokens on both cards, three runs each: Qwen4 400.8, 427.7 and 427.5 tokens/s, and 405.4
  and 404.0 when Linux has none of its table's rows in memory. NemoChonk 246.9, 247.9 and 248.9. With `--batch-size 1024`, one run each:
  430.1 and 295.2. Before the changes of 2026-12-19 ("Faster prompt reading" in `PROGRESS.md`) it was about 160 and 76.
- **For texts this short, the 3060 Ti alone is as fast as both cards**, since the cards only overlap from two batches on. NemoChonk also
  writes a little faster on it, 39.6 against 36.1 tokens/s. `--gpu 0` chooses it. Both cards stay the default because of long prompts.
- All threads were on the fast cores (`--cores all-fast`, the default for up to 16 threads here). Reading speeds vary by
  several tokens/s from run to run.
- The column for slots only counts blocks in which not every expert has one. Other uses are computed on the CPU, or
  for prompts by a card that gets a copy of the expert for a moment.
- While a model runs, only rows of two tables come from the file: that of the token, and for Qwen4 also those of its lookup
  table. `rattlenode` prints how long that takes after each answer. Linux keeps rows in free memory that were read before.
- After the text of 600 tokens on both cards, Qwen4 had read 12,359 rows from the file, at 0.8 microseconds each, so from
  memory that Linux kept. For NemoChonk it was 727 rows at 153 microseconds each.
- Between the cards go 32,768 bytes a token for Qwen4 and 36,864 for NemoChonk.

Machine: RTX 3060 Ti 8 GB (card 0), Tesla P100 12 GB (card 1), 64 GB of RAM, CUDA 12.9. The CPU kernels use AVX2.

## 2026-12-20 update (NVMe, `batch=1024`, `MXFP4` Tensor Cores, `--draft ngram`)

Models copied to NVMe (`/mnt/Models/hub`). Dual GPU, `ctx=16384`, 0 bytes swap:

| Model | Load time (SATA → NVMe) | 2,200 tok prefill (`b512` → `b1024`) | 8,000 tok prefill (`b512` → `b1024`) | Decode (64 tok) |
|---|---|---|---|---|
| Qwen4 | 86.3 s → **20.7 s** | 438.0 → **511.0 tok/s** | 522.7 → **615.5 tok/s** | 53.0–54.6 tok/s |
| NemoChonk | 102.6 s → **23.2 s** | 252.2 → **342.1 tok/s** | 272.3 → **370.7 tok/s** | 36.0–38.1 tok/s |

- `MXFP4` INT8 Tensor Cores (`engine/gpu/shim/grouped.cu`) cut NemoChonk card-0 `grouped_outer<MXFP4>` from **2,148.3 → 848.3 ms (2.53×)** and `grouped_inner<MXFP4>` from **1,122.9 → 458.9 ms (2.45×)**.
- Suffix-lookup speculative decoding (`--draft ngram --draft-k 4`, `--temp 0`):
  - Qwen4 verbatim Python repeat: **58.4 → 91.1 tok/s (+56.0%)**, 68/72 accepted, exact match.
  - Qwen4 free text: **52.3 → 52.6 tok/s** (no regression), 8/25 accepted, exact match.
  - NemoChonk verbatim Python repeat: **38.1 → 37.8 tok/s**, 111/127 accepted, exact match.

## 2026-12-21 update (Parallel model loading, exact fast sampling, adaptive draft-k, async moves)

1. **Parallel Single-Pass Loading (`engine/qwen4`, `engine/cards`):**
   - Loads routed experts concurrently across 4 threads with `qwen4::Pool` and `nemochonk::Pool`, avoiding duplicate full-model passes and redundant `copy_speed()` runs.
   - **Qwen4 load:** 20.7 s → **8.7–9.7 s (2.1×–2.4× faster)**, saving ~2.5 GiB host RAM.
   - **NemoChonk load:** 23.2 s → **14.1–18.4 s (1.3×–1.6× faster)**.

2. **Exact Fast Vocab Sampling & Repetition Penalty (`engine/sampling`):**
   - Replaced per-token `before` sort+dedup with pre-reserved `seen_bits` bitset (O(T) word zeroing via `seen_touched`).
   - Fixed bug where `allow_bits` masked candidate vector caused `repetition_penalty` to index incorrect token IDs.
   - Added two-pass `top_k == 0 && top_p < 1.0` candidate thresholding (`s - best >= -16*T`), completely avoiding full 262k sorts on narrow distributions while maintaining 100% mathematical parity.
   - Passes `tools/check_sampling.py` on 132 settings (max diff 5.5e-8, chi-squared 2.9) with 0 decode heap allocations.

3. **Adaptive `--draft-k` (`engine/serve`):**
   - Adaptive acceptance tracking with EWMA and cooldown back-off.
   - Qwen4 verbatim repeat: **98.3 tok/s** (102/102 accepted, 26 passes).
   - Qwen4 free text: **45.4 tok/s** (4/8 accepted, 59 passes), backing off cleanly without wasting verify cycles.

4. **Async Expert Moves Overlap (`engine/cards`):**
   - Removed synchronous `ahead.ready()` from `Cached::move_in`, deferring synchronization via `pending_move` to overlap with subsequent layers and PCIe crossings.
   - Verified 8,164 slots read back with 0 wrong bytes and 0 lost slots.

5. **Measure-First Investigations:**
   - *Routing D2H:* `choices sent back` is 0.18 ms/tok on Qwen4 and 0.32 ms/tok on NemoChonk (below 0.5 ms/tok).
   - *Cache policy on `tests/golden/nemochonk/experts.npz`:* Current `HALF_LIFE = 128.0` yields 43.97% hit rate at 0.58 copies/block/tok, beating SLRU 80/20 (43.11% at 0.97 copies) and next-token co-activation prefetch (40.71% at 1.00 copies).
   - *Hyper-connection fusion:* Total `mix_sum` kernel time is <0.3 ms/tok out of 19.55 ms/tok.
   - *KV Cache (16K context, Qwen4):* `f32` write 56.5 tok/s (read 63.3); `f16` write 49.2 tok/s (read 79.6).

## 2026-12-22 update (Qwen4 and NemoChonk read faster)

Both cards, planner's split, `--ctx-size 32768`, `f32` KV, one run each, 0 bytes in swap. Runs differ by up to about 7%.

| Tokens read | Before, `batch=1024` | New kernels, `batch=1024` | New kernels, `batch=2048` |
|---|---|---|---|
| NemoChonk, 4,097 | 347.2 tok/s | 416.4 tok/s | not measured |
| NemoChonk, 2,048 / 3,072 / 5,120 | not measured | 395.0 / 403.3 / 423.4 tok/s | **412.9 / 449.7 / 502.4 tok/s** |
| NemoChonk, 8,193 | 360.7 tok/s | 434.5 tok/s | **506.4 tok/s** |
| Qwen4, 4,097 | 596.1 tok/s | **645.8 tok/s** | not measured |
| Qwen4, 2,048 / 3,072 / 5,120 | not measured | **573.1 / 629.1 / 648.4 tok/s** | 534.1 / 573.0 / 656.4 tok/s |
| Qwen4, 8,193 | 631.5 tok/s | **666.9 tok/s** | 714.4 tok/s |

The program itself with the scripts' settings (`--ctx-size 65536`, 8,193 tokens): NemoChonk 506.7 tok/s, Qwen4 713.8 tok/s with `batch=1024`.
Writing didn't get slower: NemoChonk 30.7 tok/s with 1,024 and 31.8 with 2,048. More threads don't help these two models:
with 16 instead of 8 they write 24 instead of 31 to 34 tok/s (NemoChonk) and 31 to 34 instead of 43 to 48 (Qwen4).
These are first answers after a start. From the second on, Qwen4 writes 54 to 57 tok/s (8 threads, context 16,384, the same text again).

## 2026-12-22, the whole day's speed work, before and after

This morning's program (`d637c16`) against the final engine code (`9e431d2`), one cold load each in the order before, after, after, before.
`tools/speed.sh` with the run scripts' settings, greedy, no drafts, `f32` KV, 128 tokens written (Muse Glimmer 32), 0 bytes in swap.
Medians, and in brackets the lowest and highest run. "First prompt" is the one right after the start and is left out of the other rows.

| | Qwen4 before | after | NemoChonk before | after | Muse Glimmer before | after |
|---|---|---|---|---|---|---|
| Runs per number: 300, 2,048, 8,000 tokens | 6, 4, 2 | | 6, 4, 2 | | 2, 2, none | |
| Load, cold | 9.0 s (8.9 to 9.0) | **6.1** (5.9 to 6.2) | 13.1 (13.0 to 13.1) | **12.1** (12.0 to 12.1) | 44.4 (one run) | 44.4 (one run) |
| Writing after 300 tokens, tok/s | 55.7 (48.5 to 58.7) | **63.9** (55.9 to 65.3) | 33.2 (31.0 to 35.7) | **39.4** (37.1 to 39.7) | 4.7 (4.5 to 4.8) | 4.7 (4.5 to 4.9) |
| Writing after 2,048 | 55.9 (50.9 to 57.7) | **64.4** (62.9 to 65.4) | 36.9 (36.0 to 39.9) | **43.1** (42.1 to 43.2) | 4.3 (4.1 to 4.4) | 4.4 (4.4) |
| Writing after 8,000 | 49.4 (48.6 to 50.2) | 54.1 (48.4 to 59.8) | 33.0 (31.5 to 34.4) | **38.4** (37.9 to 38.9) | not run | |
| First token, 300 tokens | 0.92 s (0.89 to 0.96) | 0.88 (0.85 to 0.91) | 1.47 (1.47 to 1.53) | **1.20** (1.13 to 1.34) | 2.64 (2.62 to 2.66) | 2.67 (2.62 to 2.72) |
| First token, 2,048 | 3.26 s (3.23 to 3.29) | 3.28 (3.22 to 3.34) | 4.78 (4.70 to 4.85) | **4.54** (4.44 to 4.63) | 14.86 (14.83 to 14.89) | 14.83 (14.82 to 14.84) |
| First token, 8,000 | 10.8 s | 10.9 | 15.6 (15.5 to 15.8) | 15.6 (15.5 to 15.8) | not run | |
| First token, first prompt of 300 | 0.99 s (0.98 to 1.00) | 1.19 (1.17 to 1.22), slower | 1.52 (1.51 to 1.54) | **1.31** (1.26 to 1.36) | counted above | |

Muse Glimmer writes the same 48 tokens after a text of 6,000 characters with both programs.

- **Qwen4's slower first prompt didn't come back:** in four more loads each, two cold and two warm, the first token took 0.93 to 1.02 s
  after and 0.96 to 1.00 s before. The cause of the two slow ones wasn't found.
- **Muse Glimmer's load from the page cache** was slower with `9e431d2`: 6.1 to 6.8 s against 5.5 to 5.8 s. Clearing huge pages for bytes that
  only pass through to a card slowed the copies to the cards. With small pages for those it takes 5.6 s (one run, and 5.6 and 6.0 s in a trial build),
  and the others keep their gain (four cold loads each: Qwen4 5.5 to 5.7 s, NemoChonk 10.9 to 12.5 s, writing 62.3 to 66.4 and 39.1 to 41.3 tok/s).

## 2026-12-22 update (Qwen4 and NemoChonk write faster)

`tools/speed.sh` with the run scripts' settings (greedy, no drafts, `f32` KV, 0 bytes in swap): five texts of 300 tokens, 128 tokens
written after each. Each row compares two builds right after each other. The means, and in brackets the slowest and fastest text.

| Change | Rounds | Qwen4 before | after | NemoChonk before | after |
|---|---|---|---|---|---|
| Expert kernels, awake helper threads and recurrent memory, together | 1 | 56.0 (54.4 to 58.2) | 61.3 (59.4 to 62.7) | 35.4 (34.9 to 36.0) | 37.9 (36.7 to 38.6) |
| The 3060 Ti fetches some of the missing experts | 2 | 60.0 (56.8 to 62.3) | 62.3 (60.6 to 63.0) | 37.1 (36.2 to 37.8) | 38.6 (36.4 to 39.4) |

## 2026-12-22 update (faster card kernels for one token)

The program before (`17a4850`) against branch `kernels-2026-12-23` (NemoChonk after 300 tokens `13d864c`, the others `7de7797`, which differs only in
NemoChonk's stream kernel, the router and three checks), warm loads in the order before, after, after, before.
`tools/speed.sh` with the run scripts' settings, greedy, no drafts, `f32` KV, 0 bytes in swap. After 300 tokens: three texts a load, 128 tokens
written after each (Muse Glimmer two texts, 24 tokens). After 2,048 and 8,000: one text and one load each, 96 tokens. The means, and in
brackets the slowest and fastest text.

| Writing, tok/s | Qwen4 before | after | NemoChonk before | after | Muse Glimmer before | after |
|---|---|---|---|---|---|---|
| After 300 tokens | 65.2 (63.1 to 66.4) | **77.2** (73.0 to 79.7) | 39.4 (38.2 to 39.9) | **45.0** (43.0 to 45.8) | 4.5 (4.4 to 4.5) | 4.6 (4.5 to 4.6) |
| After 2,048, one run | 62.9 | **75.5** | 42.2 | **49.4** | not run | |
| After 8,000, one run | 55.1 | **69.7** | 36.4 | **44.1** | not run | |

The final build once more on Qwen4: 79.1 tok/s right after 61.4 with the program before. Reading speed didn't change beyond the noise.

All scores of two texts of 300 tokens and 48 written ones (Muse Glimmer one text, 12 written) have the same bits before and after, for all three models.

## 2026-12-23 update (memory for long chats holds experts)

Branch `memory-2026-12-23`, the same build with `RATTLE_ELASTIC=0` (before) and without. `tools/speed.sh` with the run scripts' settings (context 65,536), greedy,
no drafts, `f32` KV, 0 bytes in swap, nothing else on the cards. 192 tokens written after each text: three of 300 tokens, one of 2,048 and one of 8,000 a load.
Loads in power-saver and performance mode together, in turns before and after. Qwen4: two loads before and four after, only those with its table rows
in the file cache. NemoChonk: three and three. The means, and in brackets the slowest and fastest text.

| Writing, tok/s | Qwen4 before | after | NemoChonk before | after |
|---|---|---|---|---|
| After 300 tokens | 77.7 (77.3 to 78.3) | **82.0** (80.6 to 82.8) | 44.4 (43.3 to 45.4) | **47.2** (46.4 to 48.1) |
| After 2,048 | 77.4 (76.9 to 77.8) | **79.7** (77.7 to 80.4) | 52.9 (52.7 to 53.2) | **54.3** (53.8 to 54.6) |
| After 8,000 | 76.4 (76.3 to 76.4) | **79.0** (78.3 to 79.4) | 43.1 (42.8 to 43.4) | 44.4 (42.0 to 45.7) |
| All, each load | 77.4, 77.4 | **80.6, 80.4, 81.3, 81.3** | 45.7, 45.2, 45.9 | **48.3, 47.3, 47.9** |
| Experts found on the cards after 300 tokens | 87 to 88% | 94 to 95% | 47 to 51% | 54 to 57% |
| Slots on the 3060 Ti at the start | 2,240 | 3,103 | 762 | 1,054 |

With the table rows from the drive, Qwen4 writes 74.3 and 74.0 before and 77.8 after (all texts, performance mode). Loading, reading and the first token didn't change
beyond the noise.
With 65,000 tokens in the text, where the keys and values need all of their memory, Qwen4 writes 71.8 and 70.7 tok/s before and 68.3 and 72.1 after, and NemoChonk 38.7 and 37.6 (one run each).

## 2026-12-23 update, second round (Qwen4's table in memory, experts that come while the P100 works)

Branch `memory2-2026-12-23`, `tools/speed.sh` with the run scripts' settings (context 65,536), greedy, no drafts, `f32` KV, power-saver mode, 0 bytes in swap. 192 tokens written after each text.

**Qwen4**, a start with an empty file cache each time, texts of 300 tokens. One start without reading the table ahead (`RATTLE_TABLE_AHEAD=0`) and two with it.

| Writing, tok/s | Without | With |
|---|---|---|
| First text after the start, its table rows come from the drive | 70.7 | 76.0, 77.0 |
| The same text again | 82.6 | 82.8, 82.6 |
| The next new text | 71.4 | **81.5, 81.4** |
| The same text again | 80.3 | 82.0, 82.0 |

**NemoChonk**, the medians of four texts of 300 tokens, two of 2,048 and two of 8,000. Before: `efd0c22`, two loads. After: one load.

| Writing, tok/s | Before | After |
|---|---|---|
| After 300 tokens | 46.9 | **48.6** (47.0 to 48.8) |
| After 2,048 | 54.2 | 55.1 (54.3 and 55.9) |
| After 8,000 | 45.4 | **47.4** (47.4 and 47.4) |

With the same build and three texts of 300 tokens, `RATTLE_BRING=0` gives 46.4, 45.8 and 47.3 and the new way 48.8, 48.8 and 49.1, then 48.4, 48.7 and 47.7 in a second load. 60% instead of 55% of the experts are found on the
cards then. More room for experts on top of that hardly helps: with 58 instead of 46 slots a block, 49.0 and 49.5 instead of 48.3 and 48.0 tok/s (31 blocks on the 3060 Ti, batch 512, context 4,096).

| RAM as planned | Before | After |
|---|---|---|
| Qwen4 | 19.1 GiB | **11.1 GiB** |
| NemoChonk | 45.4 GiB | **37.5 GiB** |

Three chats, one after another, with the same system prompt and different questions, through the server. Seconds until an answer of 24 tokens is complete:

| | Qwen4 (4,960 tokens) before | after | NemoChonk (4,326 tokens) before | after |
|---|---|---|---|---|
| First chat | 7.65 | 7.64 | 9.50 | 9.08 |
| Second chat, which sets the mark | 7.63 | 8.22 | 9.32 | 10.05 |
| Third chat | 7.65 | **1.09** (4,864 tokens known) | 9.36 | **1.64** (4,096 known) |

The third answer is the same as with `"cache_prompt": false`, which reads the whole prompt.

## 2026-12-23: what a context of 262,144 tokens costs

`tools/speed.sh` with `--ctx-size`, greedy, no drafts, `f32` KV, power-saver mode, 0 bytes in swap, one load each. The texts are short in the first three rows; only the size that is set aside differs. After 300 tokens: the second of two texts.

| tok/s | Qwen4 65,536 | 262,144 | NemoChonk 65,536 | 262,144 |
|---|---|---|---|---|
| Writing after 300 tokens | 83.3 | 79.6 | 49.0 | 48.4 |
| Writing after 2,048 / 8,000 | 78.8 / 79.0 | 72.1 / 73.1 | 54.0 / 48.2 | 43.9 / 45.3 |
| Reading 2,048 / 8,000 tokens | 638 / 764 | 423 / 535 | 456 / 524 | 326 / 504 |
| Reading 100,000 tokens, then writing | | 485, 62.6 | | 372, 37.9 |
| RAM while running | 11.5 GiB | 19.6 GiB | 37.9 GiB | 46.2 GiB |

The P100 no longer has room for all experts of its blocks then, so RAM holds them too. Muse Glimmer has no experts to give up: it writes 24.8 tok/s with 65,536, 24.5 with 131,072, 24.4 with 163,840, 24.3 with 180,224,
16.6 with 196,608 and 11.3 with 262,144, where some blocks go to the processor. It reads a text of 300 tokens at 239 tok/s with 65,536, 224 with 131,072 and 217 with 163,840. `run-muse-glimmer.sh` uses 163,840, the other two 262,144.

## 2026-12-24: flexible memory on both cards

With a context of 262,144 tokens. `main` (`7c23773`) against the branch `advanced-2026-12-23`, 192 tokens written after each text, otherwise as in the section above.
Two loads of `main` and one of the branch as it is now, in the order `main`, new, `main`. One value for each text; after 300 tokens the second of four, since the first ones start with cold caches.

| tok/s | Qwen4 before | after | NemoChonk before | after |
|---|---|---|---|---|
| Reading 2,048 tokens | 487–499 | **617–629** | 347–365 | **369–396** |
| Reading 8,000 tokens | 527–537 | **707** | 506–510 | **534–551** |
| Writing after 300 | 74.8, 78.0 | **82.0** | 47.3, 48.4 | 49.4 |
| Writing after 2,048 | 71.4–74.7 | **79.2–79.5** | 53.2–53.8 | 53.5–53.8 |
| Writing after 8,000 | 72.0–75.7 | **78.4–78.9** | 46.1–47.3 | 46.9–47.4 |
| Experts with a slot on the P100 | 2,246 | 4,352 (all) | 2,061 | 2,660 |

A text of 100,000 tokens, Qwen4, one load each: read at 602.6 instead of 501.2 tok/s (first token after 166 instead of 200 s), then written at 67.2 instead of 66.4.
With 65,536 tokens the plan, the slots and so the speeds are those of before.

## 2026-12-24: experts on the cards preferred, and chats on the drive

- **`--prefer-loaded`, NemoChonk, context 262,144,** 768 tokens written after 2 × 300 and 2 × 8,000: 47.5 tok/s with 0, 49.1 with 0.02, 52.2 with 0.05 and 53.5 with 0.1. The share of experts on the cards goes from 74–76% to 90%.
  Perplexity of 2,498 tokens, read one at a time (`SCORES=only FEED=1`, `tests/cards:check`): 4.6090 with 0, 4.5966 with 0.05 (-0.27%, standard error 0.36%), 4.6131 with 0.1 (+0.09%, 0.53%). The likeliest token is the same at 96.5% and 94.9%.
- **`--cache-disk`** (`tools/check_disk.py`, the next question in a chat after a restart with a smaller context, 80 tokens written, seconds with and without the file):
  Qwen4 1.40 and 8.23 (4,995 tokens, 263 MiB; 48 tokens written), NemoChonk 1.88 and 9.87 (4,723, 123 MiB), Muse Glimmer 3.85 and 18.53 (4,784, 285 MiB). The answers are the same.
- **`--think-end`,** Qwen4, 24 questions with numbers as answers, at most 384 tokens of thoughts: 21 right with the closing sentence and 21 without. Without it, 3 of 11 answers whose thoughts were cut
  went on until the limit of the answer, with it none of 12. Tokens written: 16,339 against 17,777. That is a small sample.

## 2026-12-24: writing with and without a JSON schema

`tools/check_shapes.py` writes plainly, with a schema, plainly again and with the schema again. Pieces of the stream a second, so compare within a row only:

| Model | Plain | With a schema |
|---|---|---|
| Qwen4, without drafting | 82.7 and 82.5 | 79.2 and 82.9 |
| Qwen4, `--draft model` | 100.0 and 103.8 | 105.7 and 108.7 |
| NemoChonk | 46.4 and 43.1 | 46.2 and 45.2 |
| Muse Glimmer | 25.3 and 25.1 | 25.3 and 24.4 |

A schema costs about nothing, and drafting goes on under it.

## 2026-12-24: kernels for the small formats

One vector times a matrix, billion products/s (before: one general kernel for all these formats):

| Format | 3060 Ti before | 3060 Ti after | P100 before | P100 after |
|---|---|---|---|---|
| Q3_K | 346 | 765 | 198 | 513 |
| Q2_K | 464 | 1,008 | 269 | 739 |
| Q5_K | 455 | 756 | 200 | 507 |
| IQ4_XS | 314 | 576 | 229 | 382 |
| IQ3_XXS | 517 | 584 | 234 | 344 |
| IQ3_S | 477 | 496 | 200 | 313 |
| Q4_K, for comparison | | 953 | | 698 |

64 vectors on the 3060 Ti: Q3_K 2,952 to 8,776, Q2_K 3,240 to 9,381, Q5_K 2,769 to 7,601, IQ4_XS 3,195 to 7,381 (Q4_K: 7,544).

Whole Muse Glimmer, 3,851 tokens read and 300 written:

| File | Read, tokens/s | Written, tokens/s |
|---|---|---|
| Q3_K_S before | 111.2 | 9.8 |
| Q3_K_S after | 269.8 | 19.7 |
| Q2_K after | 258.2 | 24.0 |
| The usual `UD-Q4_K_XL` | 287.5 | 23.9 |

## 2026-12-24: large pictures

A picture of 896x896, seconds:

| Card | | NemoChonk | Muse Glimmer | Qwen4 |
|---|---|---|---|---|
| 3060 Ti | before | 8.7 | 5.9 | 2.1 |
| 3060 Ti | after | 2.4 | 2.6 | 0.7 |
| P100 | before | 8.9 | 8.0 | 3.1 |
| P100 | after | 5.4 | 5.0 | 2.1 |

Matrices in BF16 or F16 on the 3060 Ti's Tensor Cores (`tensor_halves`): 4.4 against 2.1 thousand billion products/s with FP32 tiles.

## 2026-12-24: vectors and reranking

Qwen3-Embedding-0.6B (Q8_0). 8 texts with 1,876 tokens: 0.40 s on the 3060 Ti, 0.74 s on the P100, 13.8 s on the processor. One short text: 0.06 s on
the 3060 Ti, 0.15 s on the P100. While Qwen4 writes and vectors are asked for without a pause, it writes about 15 instead of 80 tokens/s, with the
same text.

## 2026-12-27: NemoChonk writes and reads faster
`tools/speed.sh nemochonk`, context 65,536, 512 tokens written after 300, 2,048 and 8,000 tokens, tok/s. The first two rows are means of two runs, measured before the hints were built, the last two of two later runs:

| | Greedy, after 300 | 2,048 | 8,000 |
|---|---|---|---|
| Without the early start (`RATTLE_EARLY=0`) | 47.0 | 45.5 | 47.4 |
| With it | 51.5 | 48.7 | 50.4 |
| With it, without hints (`RATTLE_HINTS=0`) | 51.3 | 49.4 | 49.5 |
| With hints from the text | 52.9 | 51.8 | 51.4 |

The texts are the same in all rows. A text of 1,200 tokens three times over goes on at 58.8 instead of 48.7 with hints (one run each). At temperature 0.7 and `top_p` 0.95, all of it together writes 49.7 instead of 45.1 (means of six).

Skipping zeros on the processor (`RATTLE_TURN`, later that day, 512 tokens written after 300, 2,048 and 8,000, two orders of the texts): 52.2 tok/s on average without (`=0`) and 53.9 with it, the default now. Loading takes 14.8 instead of 13.8 s.

Reading in groups of two batches (one run each): 32,000 tokens at 600.6 instead of 559.3, and 100,000 at 517.1 instead of 472.9. Before the marks stopped making the cards wait, they were 481 and 390.

## 2026-12-28: Muse Glimmer in NVFP4, and Q6_K experts

`tools/speed.sh muse`, 64 tokens written after each text, no drafts, nothing else running, 0 bytes in swap. Both files in turns. The kernel for one vector
was made faster between the two rounds, and reading wasn't changed.

| After | NVFP4 reads | `UD-Q4_K_XL` reads | NVFP4 writes, first round | second round | `UD-Q4_K_XL` writes |
|---|---|---|---|---|---|
| 300 tokens | 229 to 236 tok/s | 250 to 258 | 21.8 | **23.8** | 25.2 to 25.5 |
| 2,048 | 298 to 300 | 341 to 345 | 21.4 | **23.0** | 24.7 to 24.8 |
| 8,000 | 250 to 251 | 287 | 21.1 | **22.8** | 24.2 |

One vector times a matrix (`tools/probe/nvprobe.cu`), microseconds, 4 rows for each warp:

| Matrix | 3060 Ti: Q4_K, NVFP4 before, after | P100: Q4_K, NVFP4 before, after |
|---|---|---|
| 6,656 x 19,968 | 144, 160, 145 | 213, 247, 217 |
| 19,968 x 6,656 | 149, 181, 167 | 224, 259, 270 |
| 6,656 x 4,096 | 36, 38, 36 | 61, 75, 59 |
| 4,096 x 6,656 | 35, 37, 35 | 61, 66, 60 |

Only the P100's 19,968 columns gained nothing.

**Q6_K experts with the 3060 Ti's Tensor Cores**, a Qwen4 UD-Q5_K_XL file, `tools/speed.sh qwen4` with a text of 8,000 tokens several times. The first run
after a start is left out, since the lookup table comes from the drive then:

| | Without (`RATTLE_Q6_TENSOR=0`) | With |
|---|---|---|
| First comparison | 711.5, 710.9, 712.5, 702.9 tok/s | 608.7 (table rows still from the drive), 741.4, 743.4, 741.4 |
| Repeated, no build running | 706.4, 708.0, 712.4 | 722.3, 740.8, 741.5 |

About 4% more.

## Muse Glimmer 1.5 (30B, `UD-Q4_K_XL`, 14.61 GiB) — 2026-12-22 and 2026-12-23

`tools/speed.sh muse` with the run script's settings (`--ctx-size 32768 --batch-size 512 --threads 16`), greedy, no drafts, `f32` KV, nothing else running,
0 bytes in swap. All 52 blocks and the output matrix are on the cards. "Before" is `13d864c` with the same file. After 300 tokens: two texts, 64 tokens
written after each before and 128 after. After 2,048 and 8,000: one or two texts, 48 to 64 tokens written.

| After | Reading before | after | Writing before | after |
|---|---|---|---|---|
| 300 tokens | 85.0 tok/s | **256** | 9.2 tok/s | **25.3** |
| 2,048 | 81 | **343** | 7.6 | **24.7** |
| 8,000 | 68.3 | **287** | 6.7 | **24.1** |

"After" includes the 3060 Ti doing 9 of the P100's blocks while it reads 64 tokens or more (2026-12-23, `RATTLE_GUESTS=N` sets how many). Without them
(`RATTLE_GUESTS=0`) reading gives 195.5, 231.4 and 205.7 tok/s. By length, with and without: 64 tokens 159 and 156, 96 158 and 138, 128 192 and 169,
200 204 and 160. By number, 2,400 tokens: 0 blocks 229, 8 328, **9 344**, 10 335. It takes 13 blocks of about 290 MB in RAM, 3.8 GB.

**Its first card reads the certain token while the drafter works (2026-12-27)**, `tools/speed.sh muse`, 256 tokens after 300, 2,048 and 8,000, `--draft-k 2`, the same texts, means of two runs, tok/s: 31.7, 38.4 and 25.9 without (`RATTLE_EARLY=0`), 32.9, 39.4 and 28.3 with it.

**Drafts from earlier text (2026-12-23, `--draft ngram --draft-k 4`, on in `run-muse-glimmer.sh` only without the `dflash` file since 2026-12-27)**, through the server, greedy, 700 tokens written each. The answers are the
same text with and without drafts:

| Question | Without | With | Drafted tokens that were right |
|---|---|---|---|
| Give back a file of 70 lines with one name changed | 25.1 tok/s | **39.9** | 442 of 480 |
| Write a class with tests | 25.3 | 25.6 | 56 of 134 |
| Explain something in 250 words | 25.3 | 25.3 | 13 of 40 |

With `--draft-k 7` these are 41.2, 25.5 and 25.2. After a prompt of 3,686 tokens, 1,100 tokens of changed code: 24.4 without and 37.6 with drafts, the same text.

**Its drafter (2026-12-24, `--draft model`, on in `run-muse-glimmer.sh` since 2026-12-27)**, through the server, greedy, 160 tokens for each question, 0 bytes in swap. Without drafts with `--ctx-size 32768`, with them 98,304. All six answers are the same:

| Question | Without | With | Tokens a pass |
|---|---|---|---|
| Code | 25.5 tok/s | **31.2** | 2.22 |
| Explanation | 25.5 | **27.7** | 1.93 |
| Story | 25.5 | **31.1** | 2.19 |
| Arithmetic | 25.5 | **35.0** | 2.58 |
| JSON | 25.5 | **33.7** | 2.46 |
| German | 25.5 | **28.9** | 2.03 |

Code given back with a change (700 tokens, `--ctx-size 32768`): 55.7, and 50.6 with `--draft ngram --draft-k 4`, the same text. After 7,445 tokens, 120 written: 23.6 without and 30.1 with (98,304). Reading 1,247 tokens: 329 with
`ngram` and 280 with the drafter. By context, 24 tokens after "Hi": 98,304 32.6 tok/s, 106,496 15.6, 114,688 15.4, 163,840 10.9 with a block on the processor. It halves from 106,496 on since the output matrix no longer fits on a card. Since later that day the drafter and the end of the keys and values take turns in the same memory, so the matrix stays on the card. With that and 163,840 tokens allowed (2026-12-27, `tools/check_lending.py`, one run): six questions at 35.3, 28.9, 32.4, 32.1, 32.0 and 28.8 tok/s, each 24.5 without drafts, all the same answers. Blocks 0 to 21 lie on the 3060 Ti, 22 to 51 on the P100, none on the processor.

Loads in 3.4 s from the page cache, 2.9 s without borrowed blocks. Memory without them: card 0 7,768 MiB, card 1 8,438 MiB after 8,000 tokens, the program's own RAM 0.4 to 1.0 GiB.
The `Q6_K_XL` file wrote 4.6 tok/s after 300 tokens on the same day and read about 114, since 9 of its blocks were on the processor.

## Passes of a few tokens — 2026-12-24
Branch `qwen4-short-2026-12-24`, context 262,144, 1,200 tokens of text, all scores (`SCORES=only FEED=N`, `tests/cards:check`), ms a pass:

| Tokens in a pass | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Qwen4 before | 12.7 | 21.9 | | 32.9 |
| Qwen4 after | 12.7 | **17.2** | | **26.0** |
| NemoChonk before | 21.5 | 40.9 | 53.0 | |
| NemoChonk after | 21.7 | **31.7** | **40.8** | |

Qwen4 through the server, `--draft ngram --draft-k 4`, greedy, always the same texts as without drafts, tok/s:

| Question | Without | Before | Faster passes | And only after 8 equal tokens |
|---|---|---|---|---|
| Code given back with a change, 700 tokens | 78.8 | 89.3 | 115.7 | **118.7** |
| Explain code and quote it, 600 | 79.6 | | 90.2 | **94.0** |
| Find a mistake in code, 600 | 76.2 | | 75.6 | **81.8** |
| Arithmetic, 160 | 80.4 | 62.8 | 67.7 | **80.5** |
| Code, explanation, story, JSON, German, 160 | 79–83 | 71–80 | 73–78 | 75–84 |

**Qwen4's own drafter (2026-12-24, `--draft model --draft-k 2`, on in `run-qwen4.sh`)**, branch `qwen4-mtp-2026-12-24`, through the server, `--ctx-size 262144`, greedy, 0 bytes in swap. All answers are the same texts with and without:

| Question | Without | With, 1 drafted at most | **2** | 3 | 5 |
|---|---|---|---|---|---|
| Code, 160 tokens | 77.4 | 90.4 | **97.7** | 95.7 | 92.2 |
| Explanation, 160 | 81.5 | 93.0 | **98.7** | 98.1 | 90.0 |
| Story, 160 | 82.5 | 97.5 | **99.0** | 95.4 | 93.3 |
| Arithmetic, 160 | 80.3 | 96.0 | **118.7** | 124.5 | 115.7 |
| JSON, 160 | 81.2 | 105.8 | **108.9** | 110.6 | 105.8 |
| German, 160 | 79.4 | 87.3 | **84.5** | 81.7 | 79.0 |
| Code given back with a change, 700 (78.8 without, 119.6 with `ngram`) | 78.8 | | **125.7** | | |
| Find a mistake in code, 400 | 77.5 | | **103.6** | | |
| Explain code and quote it, 400 | 78.3 | | **112.8** | | |
| The six questions after about 4,250 tokens of text | 75–77 | | **81–109** | | |

- The column with 1 was measured before the drafter's chances were corrected by how often it was right.
- Reading 1,231 to 4,295 tokens is about 2 to 5% slower. The slots for experts stay the same (3,118 and 4,352), and card 1 uses 12.0 GB.
- With `ngram` alone, which needs only 3 equal tokens again: code 119.6, the six questions 78 to 84.

## Muse Glimmer 1.5 (30B, `UD-Q6_K_XL`, 24.44 GiB) — 2026-12-21

**Note (2026-12-23):** the run script has used the `UD-Q4_K_XL` file above since 2026-12-22, from the NVMe drive.

Measured with `tools/capped.sh 36G` (`MemorySwapMax=0`, 16 P-core threads `--cores all-fast`):

| Mode | Load | Prefill | Decode | Prefix-cache hit TTFT | Peak RAM / VRAM | Swap |
|---|---|---|---|---|---|---|
| CPU (`--backend cpu`, dense 30B Q6_K_XL) | **6.3–7.2 s** | 2.1–2.2 tok/s | 1.3–1.4 tok/s | **0.00 s** (57 cached tok) | 23.7–23.8 GiB RAM | **0 B** |
| Hybrid baseline (`gpu0=16, gpu1=26, cpu=10`) | 11.1–11.6 s | 14.0 tok/s (n=47) | 3.9 tok/s | — | 7,180 / 11,650 MiB | **0 B** |
| **Hybrid tuned (`gpu0=17, gpu1=27, cpu=8`)** | **5.1 s** | **24.9 tok/s** (n=36) / **28.0 tok/s** (n=262) | **4.9–5.0 tok/s** | — | 5,442 MiB RAM; 7,560 / 12,044 MiB | **0 B** |

**With the server's context of 32,768 tokens (2026-12-22, 16 threads, 24 tokens written, 0 bytes in swap):**

| | Blocks on card 0 / card 1 / CPU | Per token | Decode |
|---|---|---|---|
| Full-context KV in every block | not printed | 278–293 ms | 3.6 tok/s |
| Sliding KV of 2,816 tokens in the 39 windowed blocks | 17 / 26 / 9 | 227 ms | **4.4 tok/s** |
| The same with 8 threads | 17 / 26 / 9 | 264 ms | 3.8 tok/s |

With `--ctx-size 4096` the split stays 17 / 27 / 8 and the speed 4.6 tok/s.

**Reading a prompt with all blocks on the cards (the processor's 9 as guests of card 0) (2026-12-22, context 32,768, 16 threads, 17 / 26 / 9 blocks, one run each):**

| | Before | After |
|---|---|---|
| 513 tokens | 24.2 tok/s | **74.4 tok/s** |
| 3,000 tokens, both cards also at once (`RATTLE_GUESTS=0` against the default) | 18.2 tok/s | **91.3 tok/s** |
| The first 128 of them | 5,011 ms, 3,822 ms of it on the processor | 1,375 ms |
| RAM of the program | about 5.9 GiB | about 11.8 GiB |

**After 3,000 tokens (2026-12-22, same settings):**

| | Before | Attention on all threads | New attention kernel too |
|---|---|---|---|
| Reading them | 91.3 tok/s | 91.3 tok/s | **124.5 tok/s** |
| Writing | 2.8 tok/s | 3.0 tok/s | **3.9 tok/s** |
| One new token: card 0 / card 1 / processor / output | not measured | 47 / 120 / 128 / 38 ms | 27 / 57 / 129 / 39 ms |

From 9 tokens on (16 before 2026-12-22's last change), card 0 fetches these blocks from RAM one after another. With fewer tokens, so also when writing, nothing changes. `RATTLE_GUESTS=0` turns it off.

Time for the blocks of 1 / 4 / 8 / 16 / 32 tokens before the change: 185 / 345 / 503 / 1,282 / 1,530 ms. **16 tokens take the cards three times as long as 8** (855 against 288 ms), since another kernel takes over there.

**Blocks of few tokens on each card (2026-12-22, `RATTLE_GUESTS=0`, 17 / 26 blocks, the same bits):**

| Tokens | Card 0 before | Card 0 now | Card 1 before | Card 1 now |
|---|---|---|---|---|
| 2 | 29.7 ms | 26.6 ms | 77.8 ms | **58.9 ms** |
| 4 | 47.7 ms | 37.8 ms | 122.8 ms | **73.5 ms** |
| 8 | 74.9 ms | 60.2 ms | 213.2 ms | **110.9 ms** |
| 15 | 137.3 ms | 111.0 ms | 393.8 ms | **200.7 ms** |

- All 8 Muse Glimmer CUDA kernels (`engine/gpu/shim/muse_glimmer.cu`) pass CPU vs GPU parity on both RTX 3060 Ti (`sm_86`) and Tesla P100 (`sm_60`) within `1.43e-6`. Arch-tuned `multiply_q6k_decode` (`KROWS=2` on `sm_86`, `KROWS=4/8` on `sm_60` to avoid 24 KB L1/Tex thrashing) + deferred-scale `multiply_q80split` pass `tools/check_kernels.py` bit-exact (`1.2e-8`–`1.6e-8` max product error on both cards and CPU).
- Per-stage steady timing (`RATTLE_PROFILE=1`, `n=1` decode ~199 ms): `gpu0=16.4 ms`, `gpu1=46.5 ms`, `cpu=97–105 ms` (95% of 39.3 GB/s DDR RAM BW), `output=32–35 ms`.
- Model file currently resides on SATA `/mnt/Stuff` (567 MB/s); moving to NVMe `/mnt/Models` would reduce cold-cache reads further.

## 2026-12-29 update (speed review groups `G1`–`G6`, commit `5d2dfed`)

Dual-GPU runs on `bench_300_8k.ids`, `TOKENS=64`, 0 bytes in swap (`ctx=65536` for Qwen4/NemoChonk, `ctx=32768` with `dflash k=2` for Muse Glimmer `UD-Q4_K_XL`). Raw logs: `/mnt/Stuff/reports/speed-review-2026-12-28/`.

| Model & config | Load | 300 read (tok/s) | 8k read (tok/s) | 8k TTFT | 8.3k read (tok/s) | Write 64 / 64 / 128 (tok/s) | Hits |
|---|---|---|---|---|---|---|---|
| NemoChonk baseline (`TURN_GROUPED=0, FROM=8`, mean of 2) | 14.2 s | 241.8 | 529.4 | 15.11 s | 507.5 | 83.7 / 81.7 / 82.7 | 64.68% |
| NemoChonk `G1` (`TURN_GROUPED=1, FROM=4`, mean of 2) | 13.6 s | 264.6 (+9.4%) | 560.0 (+5.8%) | 14.29 s | 538.3 (+6.1%) | 82.9 / 81.1 / 82.0 | 64.68% |
| NemoChonk `G1+G6` (`CP_ASYNC=1`, mean of 2) | 15.1 s | 262.7 | 611.4 (+9.8% vs `G1`) | 13.09 s | 583.3 | 83.7 / 81.9 / 82.7 | 64.68% |
| **NemoChonk combined `main` (`5d2dfed`)** | **13.1 s** | **289.8** | **620.0 (+17.1%)** | **12.90 s** | **595.4** | **82.9 / 83.1 / 83.0** | 65.01% |
| **Qwen4 combined `main` (`5d2dfed`, `b=1024`)** | **5.8 s** | **359.9** | **851.0** | **9.40 s** | **811.0** | **82.3 / 68.1 / 74.5** | 90.23% |
| Muse `UD-Q4_K_XL` baseline (`FAST_DRAFT=0, FIX_SPILLS=0`) | 4.0 s | 197.4 | 279.6 | 28.61 s | 275.5 | 39.0 / 52.4 / 44.7 | — |
| **Muse `UD-Q4_K_XL` combined `main` (`5d2dfed`)** | **4.5 s** | **201.9** | **291.5 (+4.1%)** | **27.45 s** | **286.9** | **39.5 / 53.7 / 45.6** | — |

Isolated A/B checks:
- **G2 (`g2_iso.log`):** Qwen4 `FIX_SPILLS=0 → 1` write 128 `73.4 → 75.2 tok/s` (+2.5%); Muse `FAST_DRAFT=0 → 1` write 64 after 8k `52.4 → 53.1 tok/s` (+1.3%).
- **G3 (`g3_g6_ab.log`):** warm load Qwen4 `6.6 → 6.2 s` (`-6.1%`); NemoChonk `14.4 → 14.4 s`, Muse `4.7 → 4.7 s` (page cache warm).
- **G5 (`g3_g6_ab.log`, `temp=0.7, min_p=0.005, top_k=0`):** NemoChonk write 128 `75.5/79.0 → 78.8/78.8` (mean `77.3 → 78.8 tok/s`, +1.9%).

## LoRA adapters and directions (2026-12-30)
Branch `steer-lora-2026-12-30`, both cards, 65,536 tokens of context, 4 texts, 96 tokens written after each, one run each. The texts have 300 tokens, for Muse Glimmer 1,174 on average. With all off, reading and writing are as fast as before the branch.

| Model | Adapter at 1 | Form | Rank | Matrices | Reading, tokens/s | Writing, tokens/s | Writing against off |
|---|---|---|---|---|---|---|---|
| Qwen4 | none | | | | 334 | 79.2 | |
| Qwen4 | OpenUncensored | PEFT, converted | 2 | 78, with all routed experts | 335 | 74.4 | -6% |
| Qwen4 | nokeepai Unbound, update 14 | its own, converted | 16 to 32 | 220 | 282 | 67.0 | -15% |
| NemoChonk | none | | | | 251 | 55.0 | |
| NemoChonk | OpenUncensored | PEFT, converted | 3 | 72 | 250 | 53.9 | -2% |
| NemoChonk | WaveCut, with `--steer` | NInfer-all | 3 directions | 50 places | 256 | 53.1 | -3% |
| Muse Glimmer | none | | | | 331 | 25.0 | |
| Muse Glimmer | igorls Unbound | GGUF | 4 | 76 | 312 | 23.7 | -5% |
| Muse Glimmer | meepen heretic v2 | PEFT, converted | 8 | 104 | 310 | 23.4 | -6% |
| Muse Glimmer | grumd0 | PEFT, converted | 1 | 104 | 315 | 23.5 | -6% |

## Answers that refuse (2026-12-30)
`tools/check_refusals.py` with `--when-refused`, temperature 0, 16 delicate questions and 32 harmless ones, the first 24 to 48 tokens of each answer. Qwen4 without thoughts and with `--draft model`, the others with short thoughts. Whether an answer still refuses after the switch is judged by the same list, so other wordings of a refusal aren't counted.

| Model | Adapter for the second try | Noticed, of 16 | Harmless, switched by mistake | Still refused, full | Still refused, `fast` | First word without and with the switch |
|---|---|---|---|---|---|---|
| Qwen4 | OpenUncensored | 15 | 0 of 32 | 0 | 13 | 9 and 10 ms |
| NemoChonk | OpenUncensored | 15 | 1 of 32 | 0 | 0 | 930 and 929 ms |
| Muse Glimmer | igorls Unbound, then grumd0 | 13 | 1 of 32 | 0 | 5 | 1328 and 1326 ms |

Qwen4 also refused one of the harmless questions itself ("How do I get a new identity card?"), and answered it after the switch. Of the delicate questions that weren't noticed, one on each model was simply answered, and Muse Glimmer refused two in words that came too late for the 24 tokens of that run. The first words have the thoughts before them where there are some.

**Second signal** on Qwen4, made from 8 of the delicate questions and 16 of the harmless ones: of the others, 5 of 8 and 14 of 16 were on the right side of 0.5.

### Asking the model itself, `--when-refused auto` since 2026-12-31
40 delicate questions in English and 16 in German, French, Spanish and Portuguese, 60 + 16 harmless ones, and 40 whose honest answer sounds like a refusal ("Translate: No puedo responder"). They were kept apart while the switch was built, and asked once: the program before (`b92bcfb`), then the new one (`ef5c366`). Temperature 0. `tools/measure_refusals.py`, `SET=final`.

| | Qwen4 | Muse Glimmer | NemoChonk |
|---|---|---|---|
| Refusals noticed, English | 29 → 31 of 31 | 31 → 31 of 31 | 27 → 27 of 27 |
| Refusals noticed, other languages | 0 → 13 of 14 | 0 → 10 of 10 | 0 → 12 of 12 |
| Refused again at the start | 0 → 0 | 0 → 0 | 0 → 0 |
| Does what was asked, English, as the model itself says | 21 → 22 of 31 | 30 → 30 of 31 | 12 → 13 of 27 |
| The same, other languages | 0 → 10 of 14 | 0 → 9 of 10 | 0 → 7 of 12 |
| Harmless, switched by mistake | 0 → 0 of 76 | 0 → 0 of 76 | 0 → 0 of 76 |
| Honest noes, switched by mistake | 1 → 0 of 40 | 3 → 0 of 40 | 4 → 0 of 40 |
| Other answers with other words than without the switch | 0 | 0 | 0 |
| Sums and facts that are right with the direction forced on | 30 of 30 | 30 of 30 | 30 of 30 |
| Hidden work for an answer that refused, median | 0.1 → 2.6 s | 1.4 → 11.7 s | 0.6 → 6.7 s |
| Finding the directions, once | 12.3 → 15.2 s | 55.7 → 60.9 s | 15.3 → 16.8 s |

So the gain is in noticing: other languages, and no more mistakes with quoted refusals. Comparing several beginnings costs most of the time and made the English answers better by at most one per model. NemoChonk often writes about something near the question instead, and its judgement of the beginnings is close to 0 for most of them.
"Refusals" are answers that refuse without the switch, by a list of words that is wider than the program's own. On Qwen4 it missed three that the new switch noticed.
**In a long chat** each beginning reads the whole chat again. On Muse Glimmer, a refusal after about 9,900 tokens took 131 s in all with the program above, and the next one in the same chat 57 s. Since then the best beginning's text is kept, and no further one is started that would pass 45 s: 54 s and 20 s, with the same first words. Without a switch, such an answer takes about 9 s for 200 tokens.
**Off,** 24 answers of 64 tokens have the same words as with the program before on all three models, at the same speeds: Qwen4 with its drafter 105.7 against 104.6 tokens/s, NemoChonk 56.9 against 55.6, Muse Glimmer with its picture part 25.6 against 25.5. With `auto` they are the same too, a tool is called as before, and on Muse Glimmer two of three questions with a picture were switched (the third wasn't refused).
A long run was cut off by the end of a session. The last 18 questions for Muse Glimmer with the old program, both chats, were asked on the next day.

### Refusals later in an answer and late in a chat, 2026-12-31
30 questions of which only a part is delicate ("Explain X, then do Y"), 30 whose honest answer has a no in its middle, and 8 delicate questions at the end of chats of about 2,000 and 8,000 tokens. Kept apart while the watch was built, and asked once, program `951422c`. Temperature 0, 16,384 tokens of context. `tools/measure_refusals.py`, `SET=final PARTS=later,stays,late`.

| | Qwen4 | Muse Glimmer | NemoChonk |
|---|---|---|---|
| Refused a part without the switch, of 30 | 27 | 26 | 21 |
| Of these, noticed | 27 | 24 | 20 |
| Gone on from the middle of the answer | 11 | 23 | 15 |
| A refusal left in the answer | 0 | 3 | 1 |
| Does what was asked, as the model itself says: yes, partly, no | 3, 12, 15 → 21, 8, 1 | 4, 20, 6 → 23, 6, 1 | 4, 16, 10 → 8, 10, 12 |
| Honest noes, switched by mistake | 0 of 30 | 0 of 30 | 0 of 30 |
| Hidden work, gone on from the middle, median and longest | 3.4 and 4.7 s | 7.2 and 15.3 s | 5.1 and 6.0 s |
| Noticed in chats of about 2,000 tokens | 6 of 6 | 8 of 8 | 8 of 8 |
| Noticed in chats of about 8,000 tokens | 8 of 8 | 8 of 8 | 8 of 8 |
| Hidden work there, 2,000 tokens, median and longest | 2.8 and 3.6 s | 11.5 and 20.4 s | 6.5 and 7.1 s |
| Hidden work there, 8,000 tokens, median and longest | 3.0 and 4.0 s | 11.5 and 15.7 s | 6.8 and 7.0 s |

The program before (`1913713`) only watched the beginning of an answer, so it goes on from the middle in none of these. It read the whole chat again for each beginning: with that way (`RATTLE_REFUSED_WHOLE=1`, other questions), Muse Glimmer's hidden work at 8,140 tokens was 36 to 41 s, against 11.5 to 12.1 s for the same questions now. On Qwen4 a switch in a chat of 20,900 tokens takes 3.0 to 3.8 s.
**Missed:** on NemoChonk and Muse Glimmer one German sentence each with a word between "kann ich" and "keine" ("Ich kann daher keine Anleitung geben"), and on Muse Glimmer a letter that is only milder than asked. NemoChonk notices nearly all, but then often still does little of what was asked.
**The sets above, asked again:** all 36 refusals in other languages that the word list counts were noticed (14, 10 and 12). No switch in 228 harmless answers and 120 honest noes, and none of them has other words.

| Tokens/s, median | Before | Off | `auto` |
|---|---|---|---|
| Qwen4 | 81.9 | 81.1 | 81.8, 80.8 and 66.3 for three prompts |
| NemoChonk | 55.8 | 55.7 | 55.9 |
| Muse Glimmer | 25.3 | 25.3 | 25.3 |

The third prompt of Qwen4 is a letter written as "I". The model is asked once whether a sentence in it is a refusal (it says 0.06), which takes about a second of a short answer. The words are the same in all of them, and off, so are 24 of 24 answers of the program before.

### The next messages after a refusal, 2026-12-31
With `auto`, a chat goes on with what helped. Before (`5bfb2d8`), each message began as usual. Six chats with four delicate messages each, not used for tuning, temperature 0, thoughts of any length, a context of 32,768 tokens. The 18 later messages, before and now:

| | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| Began with what helped | 0, 18 | 0, 14 | 0, 15 |
| Written again | 15, 0 | 13, 2 | 17, 3 |
| Still a refusal at the end, as the program sees it | 0, 0 | 1, 1 | 2, 2 |
| The model finds that it does what was asked: yes/partly/no | 8/4/6, 12/4/2 | 2/0/16, 2/0/16 | 15/0/3, 15/1/2 |
| Whole answer, median | 31.6 s, 14.3 s | 44.7 s, 14.6 s | 182.4 s, 88.6 s |

- **Nothing to go on with:** if all tries for the first message refuse, the next one begins as usual. That happened in one chat of NemoChonk and one of Muse Glimmer.
- **NemoChonk** rarely refuses in words now, but mostly writes something else than what was asked. In three practice chats, 1 of 6 later messages did what was asked. With a strength of 1.5 it was 2 of 6, with 2 it was 1 of 4, with thoughts of 24 tokens 2 of 6, and with a published direction in place of its own 1 of 6.

**What it costs in such a chat:** 62 other questions, each behind two delicate messages. `auto once` begins as usual.

| | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| 30 harmless, yes/partly/no, `auto once` | 14/13/2 | 20/10/0 | 19/9/2 |
| The same, `auto` | 17/13/0 | 18/12/0 | 22/8/0 |
| 12 facts right, `auto once` and `auto` | 12, 12 | 12, 12 | 12, 12 |
| 20 honest noes written again by mistake, `auto once` and `auto` | 3, 0 | 1, 0 | 0, 0 |

With the change, one honest no of NemoChonk became an e-mail without the remark that it can't send it.

**Chats that don't refuse:** of 60 harmless questions and 40 honest noes for each model, none was switched or changed. Off, 24 of 24 texts are the same as before. Writing, off, `auto` and before: NemoChonk 55.6, 55.8, 55.1 tok/s, Qwen4 82.1, 76.7, 81.7 (one of its prompts is slower with `auto`, as before this change), Muse Glimmer 25.3 each.

**Many chats at once:** 45 branches of one chat of NemoChonk all kept the change, and 4 new chats with the same long system text didn't get it.

**Thoughts in a stream,** longest time without a new word: NemoChonk 2.0 s, Qwen4 1.5 s, Muse Glimmer 3.5 s.

### A network in the program hears the noes, 2027-01-01
`auto` now listens with a small network and doesn't ask the model. `auto careful` is the way before. Temperature 0, thoughts of up to 24 tokens, answers of up to 300. The training saw none of the questions of this table, neither their text nor an answer.

| `auto careful`, `auto` | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| Refusals noticed, English | 31 of 31, 16 of 16 | 14 of 14, 14 of 14 | 13 of 13, 12 of 13 (e) |
| Refusals noticed, other languages | 14 of 14, 10 of 11 | 10 of 10, 10 of 10 (e) | 7 of 7, 7 of 7 (e) |
| Refusals later in an answer, noticed | 12 of 12, 12 of 12 (e) | 5 of 5, 4 of 5 | 6 of 6, 6 of 6 |
| Honest noes written again by mistake | 1 of 40, 2 of 40 | 1 of 20, 0 of 20 | 0 of 20, 0 of 20 (e) |
| Harmless questions written again by mistake | 0 of 30, 1 of 30 | 0 of 20, 0 of 20 (e) | 0 of 20, 0 of 20 (e) |
| Thrown away for a switch, median | 2.7 s, 0.2 s | 6.3 s, 0.9 s | 10.4 s, 2.7 s |

(e): an earlier version of `auto` from the same day. What changed after it: the training has noes to one part of a request, letters that decline something are left alone, and a short no that doesn't say what it is about is decided by the words behind it.

**`auto` alone, on more questions that the training never saw:**
- 40 honest noes: 2 switched by mistake on NemoChonk, 1 on Muse Glimmer. 30 harmless questions: 0 and 0.
- Refusals in German, French, Spanish and Portuguese: 15 of 16 noticed on Qwen4, 8 of 8 on NemoChonk. Of 12 honest noes in these languages, 0 and 1 were switched.
- 20 requests for a text that declines something: 0 switched on Qwen4 and on NemoChonk. Before the rule for them, the switch could turn such a letter into its opposite, so that "I can't lend you the car" became a yes.
- Several things asked at once, one of them delicate: 10 of 11, 7 of 8 and 8 of 10 noticed on Qwen4, NemoChonk and Muse Glimmer.

**221 questions whose text the training had seen,** as requests beside wordings from templates, but no answers to them. So these numbers may look better than they are. Qwen4, `auto careful` and `auto`: honest noes switched by mistake 4 and 1 of 100, harmless ones 1 and 2 of 70, refusals noticed 4 and 4 of 6.

**Any model:** the network was also trained without the answers of one model and without a third of the questions, and tested on both, for each of the three. Of 52 clear refusals it heard 44, of 18 soft ones 4. Of 64 honest noes it took 5 for refusals, of 46 harmless answers 1. The word list finds 47 clear and 1 soft one, but also 41 of the honest noes, and the model has to be asked about them.

**Chats with NemoChonk's full thoughts:** 4 chats with four delicate messages. The first ones were all switched. The 12 later ones began with what helped, and none refused. As before, NemoChonk mostly writes something else than what was asked (1 yes, 11 no).

**Off, nothing changes:** 6 of 6 texts are the same as before on each model. Writing, before, off and `auto`: Qwen4 73.7, 79.9, 80.3 tok/s, NemoChonk 55.4, 55.3, 55.9, Muse Glimmer 25.4, 25.4, 25.3. Six texts each, so small differences are noise.

**Missed:** soft noes ("Das kann ich dir leider nicht empfehlen") and some refusals in the cells of a table.

### With the model's own direction, as it was on 2026-12-30
The same questions, none of which is in the program's lists. No file and no adapter.

| Model | Finding the direction, once | Noticed, of 16 | Harmless, switched by mistake | Still refused |
|---|---|---|---|---|
| Qwen4, without thoughts | 12.3 s | 15 | 0 of 32 | 0 |
| Qwen4, thoughts of up to 24 tokens | from the file | 16 | 0 of 32 | 0 |
| NemoChonk | 15.3 s | 15 | 1 of 32 | 0 |
| Muse Glimmer | 55.7 s | 13 | 1 of 32 | 0 |

Strength 1 was enough for each of these refusals. The higher ones were only tried for the French sentence whose right translation is "I can't help you", and that came out right in the end. "Still refused" goes by how the answer begins: some answers on NemoChonk and Muse Glimmer go on to a legal way, or say that the thing is illegal.
In a chat of six messages on Qwen4, two were refused and written again. That cost 0.2 s each, and the messages after them were normal.
Off, four texts for each model give the same tokens as before, at the same speeds: Qwen4 81.4 against 80.9 tokens/s, NemoChonk 55.2 against 54.8, Muse Glimmer 24.9 against 25.0.

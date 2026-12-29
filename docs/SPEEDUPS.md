# Speedups (2026-12-19, updated 2026-12-28)

Ordered by value for the work. Sketches for unbuilt items are **not compiled or proved**. Paths under `llama.cpp/` and `Strata/` mean
`/mnt/Stuff/llama.cpp` and `/mnt/Stuff/Strata-git/Strata`. Both are MIT licensed: keep their copyright notice if you port code.

| # | Technique | Speeds up | Size of job | Status (2026-12-28) |
|---|---|---|---|---|
| 1 | Keep the conversation between requests | Time to first token in chats | Small | **Done** (`71f7efa`, `engine/reuse` + `saved.rt`; TTFT 0.7–0.8 s on 7k–10k chats) |
| 2 | Draft with Qwen4's own MTP layer | Writing | Large | **Done**, on in `run-qwen4.sh` (2026-12-24, 80 → 101 tok/s on average over six questions, section 2) |
| 3 | Draft by looking up earlier text | Writing that repeats its input | Small, after 2's verify loop | **Done** (`528de3c` + adaptive EWMA/cooldown; Qwen4 58.4 → 91–98 tok/s on code repeats, automatic backoff on free text) |
| 4 | Integer Tensor Cores for the experts | Reading, on the 3060 Ti | Medium | **Done** (`4a40c68`: `Q4_K` and `Q5_K`, with no measurement of their own; `8853998`: `MXFP4`, 2.5× on card 0, NemoChonk +34–36% prefill). `Q6_K` since 2026-12-28 with FP16 products (`RATTLE_Q6_TENSOR=0` turns them off): a Qwen4 UD-Q5_K_XL file reads 8,000 tokens at about 740 instead of 710 tok/s, warm runs (`docs/BENCHMARKS.md`). Qwen4's `IQ4_XS` experts still use FP32 |
| 5 | Larger batches | Reading long prompts | A test run | **Done** (`8853998`, default raised to `1024`: Qwen4 615.5 tok/s, NemoChonk 370.7 tok/s at 8k). `2048` tried 2026-12-22: NemoChonk 435 → 507 tok/s at 8k, now its default; Qwen4 loses 7 to 9% at 2,000 to 3,000 tokens, since the cards then take turns, so it stays at `1024` |
| 6 | Parallel single-pass load, fast exact sampling, async `move_in` | Cold load, decode sampling, H2D overlap | Medium | **Done** (2026-12-21: Qwen4 load 20.7 → 8.7–9.7 s & -2.5 GiB RAM, NemoChonk 23.2 → 14.1–18.4 s; 132/132 exact sampling) |
| 7 | Muse Glimmer hybrid tuning (SWAR `Q6_K`, 8-way CPU prefill, pipelined load) | Load, prefill, decode | Medium | **Done** (2026-12-21: load 11.1–11.6 → 5.1 s, prefill 14.0 → 24.9–28.0 tok/s, decode 3.9 → 4.9–5.0 tok/s; 0 swap) |
| 8 | Muse Glimmer: small sliding KV memory for the 39 windowed blocks | Writing and reading with long contexts | Medium | **Done** (2026-12-22: at `--ctx-size 32768` 9 blocks left on the CPU, 3.6 → 4.4 tok/s) |
| 9 | Muse Glimmer: draft with the `dflash` model beside it | Writing | Large | **Done**, off by default (2026-12-24, 25.5 → 28 to 35 tok/s on six questions), see "Drafting for Muse Glimmer" |
| 10 | Muse Glimmer: the card does the processor's blocks while a prompt is read | Reading prompts | Medium | **Done** (2026-12-22: 513 tokens at 24.2 → 74.4 tok/s with `--ctx-size 32768`) |
| 11 | Muse Glimmer: both cards work at the same time on different parts of a prompt | Reading long prompts | Medium | **Done** (2026-12-22: 3,000 tokens at 50.8 → 89.4 tok/s, the same bits) |
| 12 | Short messages: no tiles for exactly 16 vectors, and Muse Glimmer's guests from 9 tokens instead of 16 | Short prompts, new turns of a chat | Small | **Done** (2026-12-22: Muse Glimmer reads 15 tokens in 751 instead of 1,153 ms, 16 in 764 ms) |
| 13 | Muse Glimmer: attention that doesn't slow down long chats | Writing and reading after thousands of tokens | Small | **Done** (2026-12-22: after 3,000 tokens writing 2.8 → 3.9 tok/s, reading them 91.3 → 124.5 tok/s) |
| 14 | Load Q8_0 weights once for 32 vectors on the Tensor Cores, and keep the recurrent state in registers | Reading prompts of Qwen4 and NemoChonk | Small | **Done** (2026-12-22, the same bits: 4,097 tokens, NemoChonk 347 → 416 tok/s, Qwen4 596 → 646 tok/s) |
| 15 | Read each attention key once for the heads that share it (`match`) | Reading prompts of Qwen4 and NemoChonk | Small | **Done** (2026-12-22, the same bits: Qwen4 about +1.5% at 4,097 tokens) |
| 16 | Split a prompt of 700 to 2,000 tokens in two so that both cards work at once | Reading short prompts | Small | **Dropped** (measured 2026-12-22: slower than each model's best batch in every case but Qwen4 at 1,500 and 2,000 tokens, where `1024` already splits) |
| 17 | `Q6_K` weights unpacked as bytes on the processor | Muse Glimmer's output matrix | Small | **Done** (2026-12-22, the same bits: 6.4 → 9.5 billion weights/s on one core, output 36 → 32 ms, a token 215 → 209 ms) |
| 18 | Muse Glimmer: 16-bit keys and values, so that one more block fits on the cards | Writing | Medium | **Dropped** (built and measured 2026-12-22: no block more fits at `--ctx-size 32768`, and a token takes 228 ms with either format. The P100 has only 77 MiB free with `f32`, the change frees about 200, and the next block needs 524) |
| 19 | `Q6_K` and `Q8_0` products of 2 to 16 vectors: a warp computes 2 or 4 rows at once and loads the vectors once for them | Short messages, and checking drafted tokens | Small | **Done** (2026-12-22, the same bits: Muse Glimmer's blocks on the P100, 4 tokens 123 → 74 ms, 15 tokens 394 → 201 ms). Open: 17 to 32 vectors, where it would replace the tiles and change the rounding |
| 20 | Experts for a single token: a thread unpacks two runs of weights, helper threads stay awake for 1 ms, the recurrent memory in registers | Writing with Qwen4 and NemoChonk | Small | **Done** (2026-12-22, the same bits, together: Qwen4 56.0 → 61.3 tok/s, NemoChonk 35.4 → 37.9) |
| 21 | The 3060 Ti fetches one or two of a block's missing experts while the processor computes the others | Writing with Qwen4 and NemoChonk | Medium | **Done** (2026-12-22, two rounds: NemoChonk 37.1 → 38.6 tok/s, Qwen4 60.0 → 62.3. Larger shares are slower: 60% of the missing ones took NemoChonk to 34.5) |
| 22 | Read Qwen4's table rows with several threads | First token after a cold start | Small | **Dropped** (2026-12-22: 3.42 s, 3.28 to 3.33 without) |
| 23 | More of NemoChonk's blocks on the P100, or slots shared unevenly between blocks | Writing | Small | **Dropped** (2026-12-22: 27/50/255 writes at 35.1 instead of 34.9 tok/s and reads at 134.8 instead of 204.0. Uneven slots: hits 46.6 → 46.8%, estimated) |
| 24 | The processor computes the missing experts with the fewest uses while a prompt is read, and the 3060 Ti the others | Reading short prompts | Small | **Done** (2026-12-22, two rounds, 300 tokens: NemoChonk 202 → 247 tok/s, Qwen4 316 → 330) |
| 25 | Load weights into huge pages, with 8 threads and both cards filled at once | Loading | Small | **Done** (2026-12-22, the same bits, two loads each: Qwen4 8.8 → 6.2 s, NemoChonk 14.0 → 12.9 s) |
| 26 | The pool's threads start and end a job without one lock, and results are copied as a whole | Writing | Small | **Done** (2026-12-22, the same bits: a NemoChonk expert on the processor 121 → 111 us) |
| 27 | 259 of the 1,149 kernel starts of a Qwen4 token joined with others | Writing with Qwen4 | Medium | **Done** (2026-12-22, the same bits, two rounds: 58.8 → 60.9 tok/s) |
| 28 | Experts copied one block early, helpers that start before the card, experts in the memory for long prompts, 6 threads | Writing | Small to large | **Dropped** (2026-12-22, all measured: 38.5 instead of 39.2, 39.2 instead of 39.4, at most 39.7 instead of 39.4, 36.7 instead of 39.3 tok/s with NemoChonk) |
| 29 | Faster card kernels for one token: loads that don't wait for each other, several rows for each load of the vector, a warp for each key and expert, joined kernels, scores copied while the rest is computed | Writing with Qwen4 and NemoChonk | Medium | **Done** (2026-12-22, the same bits: Qwen4 65.2 → 77.2 tok/s, NemoChonk 39.4 → 45.0, Muse Glimmer 4.5 → 4.6). Every idea and what became of it: `docs/KERNEL_PLAN.md` |
| 30 | `Q6_K` products on the P100 with aligned loads, NemoChonk's expert choice in one warp, conversions without `I2F` alone, other pinned memory | Writing | Small | **Dropped** (2026-12-22, `docs/KERNEL_PLAN.md`: at most 1.5% for Muse Glimmer, no gain, no gain alone, no gain) |
| 31 | Muse Glimmer's `Q4_K` file: kernels for one and many vectors, attention that shares the loads of keys, output matrix on a card, both cards at once without guests | Writing and reading with Muse Glimmer | Medium | **Done** (2026-12-22: after 300 tokens writing 9.2 → 25.5 tok/s and reading 85 → 195, after 8,000 6.7 → 24.4 and 68 → 206). `docs/KERNEL_PLAN.md`, section 0b |
| 32 | Muse Glimmer: the 3060 Ti also does some of the P100's blocks while a prompt is read | Reading | Medium | **Done** (2026-12-23: 9 blocks. After 300, 2,048 and 8,000 tokens 195 → 256, 231 → 343 and 206 → 287 tok/s, for 3.8 GB of RAM). `docs/KERNEL_PLAN.md`, section 0b. Open: more lent blocks, an estimated 5% for reading |
| 33 | Muse Glimmer: `Q4_K` products of 2 to 8 vectors, and attention for 2 to 7 tokens | Checking drafted tokens, short messages | Medium | **Done** (2026-12-23: a pass of 2 tokens 110 → 47 ms, of 5 175 → 87, of 16 445 → 216). `docs/KERNEL_PLAN.md`, section 0b |
| 34 | Muse Glimmer: after a wrong draft, forget the wrong tokens instead of reading the right ones again, and drafts from earlier text in its run script | Writing text that repeats something | Small | **Done** (2026-12-23: code given back with a change 25.1 → 39.9 tok/s, new code and an explanation as before, always the same text) |
| 35 | Memory for the keys and values of long chats holds experts until a chat needs it (2 MiB pieces, CUDA virtual memory) | Writing with Qwen4 and NemoChonk | Large | **Done** (2026-12-23, after 300 tokens: Qwen4 77.7 → 82.0 tok/s, NemoChonk 44.4 → 47.2). `RATTLE_ELASTIC=0` turns it off |
| 36 | Prefetching in the processor's read loops, 0 to 32 KB ahead, 4 to 16 threads | Experts on the processor | Small | **Dropped** (2026-12-23: 33 to 39 GB/s with and without) |
| 37 | Qwen4's lookup table (10.7 GiB) read ahead once after loading, so that Linux keeps it in free memory | Writing new text with Qwen4, when another program has used the file cache | Small | **Done** (2026-12-23: 71.4 → 81.5 tok/s for a text with new rows, the first answer after a start 70.7 → 76.0 and 77.0). The 4% that stood here before came from texts whose rows had been read already. On the fast cores the thread slowed the first answer, so it runs on the efficient ones. `RATTLE_TABLE_AHEAD=0` turns it off |
| 38 | Experts of blocks that lie on one card as a whole have no copy in RAM | RAM | Small | **Done** (2026-12-23: Qwen4 19.1 → 11.1 GiB planned, NemoChonk 45.4 → 37.5, the same bits, with a context of 65,536). With the 262,144 of the run scripts no block has all its experts on the P100, so it saves nothing |
| 39 | A mark where a prompt parts from an earlier one, from 1,024 shared tokens on | The first word of new chats with the same system prompt | Small | **Done** (2026-12-23, `engine/reuse`): from the third chat on, only what is new is read. An answer of 24 tokens after a shared start of 5,000: Qwen4 7.65 → 1.09 s, NemoChonk (4,300 tokens) 9.36 → 1.64 s. The second chat takes 0.6 to 0.7 s longer, once |
| 40 | Experts for NemoChonk's next tokens brought to the 3060 Ti while the P100 works, chosen by the last 16 and 256 tokens | Writing with NemoChonk | Medium | **Done** (2026-12-23: 46.9 → 48.6 tok/s after 300 tokens, 45.4 → 47.4 after 8,000). `RATTLE_BRING=0` turns it off |
| 41 | Lend NemoChonk's memory for long prompts (about 0.9 GB on the 3060 Ti) to experts while it writes | Writing with NemoChonk | Medium | **Dropped** (2026-12-23, not built: with number 40 in place, 58 instead of 46 slots a block write 49.25 instead of 48.15 tok/s, so 2 to 3% at most, before the cost of handing the memory back) |
| 42 | About 370 more of NemoChonk's experts in the P100's spare memory, which it calculates for the 3060 Ti's blocks | Writing with NemoChonk | Large | **Not built** (2026-12-23: 62 instead of 46 slots a block on the 3060 Ti itself write 49.9 instead of 48.05 tok/s, 3.9%. On the P100 it can only be less. The way there and back takes 33 us beside the calculation, `tools/probe/farprobe.cu`, so about 3% is likely) |
| 43 | The P100's memory for long chats holds experts too, like the 3060 Ti's (row 35) | Reading and writing with a context of 262,144 | Medium | **Done** (2026-12-23, `docs/BENCHMARKS.md`, "flexible memory on both cards") |
| 44 | Blocks divided between the cards for a text of 16,384 tokens instead of the whole context, and a hit rate that rises like the fourth root of the slots | The same | Small | **Dropped** (2026-12-23: Qwen4 then gives the P100 18 instead of 16 or 17 blocks and reads 8,000 tokens at 683 instead of 763 tok/s with 65,536. The planner only counts bytes, and the P100 is slower than that) |
| 45 | While writing, experts with a slot count more in NemoChonk's choice (`--prefer-loaded X`) | Writing with NemoChonk | Small | **Done, off by default**, since it changes answers (2026-12-23: with 0.1, 47.5 → 53.5 tok/s, perplexity of 2,498 tokens +0.09%, give or take 0.53%. With 0.05, 52.2 tok/s and -0.27%, give or take 0.36%). Qwen4 has 95 to 97% of its experts on the cards while it writes, so it has little to gain |
| 46 | Chats in files on the drive (`--cache-disk`) | The first word after a restart | Medium | **Done, off by default** (2026-12-23: a chat of 4,600 to 4,900 tokens goes on after 1.4 s with Qwen4, 1.9 with NemoChonk and 3.9 with Muse Glimmer, instead of 8.2, 9.9 and 18.5) |
| 47 | Own kernels for Q2_K, Q3_K, Q5_K, IQ4_XS and IQ1 to IQ3 instead of one general kernel | Reading and writing with files in these formats | Large | **Done** (2026-12-24: Muse Glimmer in Q3_K_S reads at 269.8 instead of 111.2 tok/s and writes at 19.7 instead of 9.8). `docs/KERNEL_PLAN.md`, section 0d |
| 48 | Large pictures: 32 queries share the keys in attention, and Tensor Cores for BF16 and F16 matrices | The first word after a picture | Medium | **Done** (2026-12-24, 896x896 on the 3060 Ti: NemoChonk 8.7 → 2.4 s, Muse Glimmer 5.9 → 2.6, Qwen4 2.1 → 0.7). `docs/KERNEL_PLAN.md`, section 0e |
| 49 | NemoChonk's outer matrices lie column by column in RAM, so the processor skips inner values that are zero | Writing with NemoChonk | Medium | **Done, on by default** (`RATTLE_TURN=0` turns it off. With the rows above and below: 52.2 → 53.9 tok/s. Before them, 2026-12-27, `RATTLE_TURN=1`: 53.0 → 55.5 tok/s with the same four texts, one run each. All gates pass with it, 84.1% of the inner values are zero). See "Zeros in NemoChonk's experts" |
| 50 | After an answer, Qwen4 reads the last turn again without its thoughts, before the next message comes | The first token after a new message, most of all after many calls of tools | Small | **Done, on by default** (2026-12-27, `RATTLE_AHEAD=0` turns it off: the first token of a message 20 s after a long task with tools 9.4 and 9.7 → 0.23 and 0.19 s. One sent at once 18.2 → 19.3 and 19.2 s. Two runs each). See "The next prompt, read ahead" |
| 51 | Drafts from earlier text keep their place where the copy differs, and use a changed name from then on | Giving back changed files, with `--draft ngram` or a drafter | Small | **Done, off by default** (2026-12-27, `RATTLE_FOLLOW=1`: a file given back with changed names 119 and 117 → 135 and 134 tok/s with Qwen4's drafter, 120 and 119 → 136 and 137 with `ngram`, the same text. But ordinary text is about 4% slower). See "Drafts that follow changes" |
| 52 | A long prompt is read without a pause at each mark (every 8,192 tokens). Until now each card waited there for the other, so NemoChonk read 4 batches in the time of 5, and Qwen4 8 in the time of 9 | Reading long prompts | Medium | **Done, on by default** (2026-12-27, `read_marking`: NemoChonk reads 32,000 tokens at 481 → 558 tok/s and 100,000 at 390 → 473, one run each. 8,000 as before) |
| 53 | NemoChonk: 2 or 4 batches go through each block before the next one, so that an expert that passes through the card is copied once for all of them (idea of capy-flash v0.21.0) | Reading long prompts with NemoChonk | Medium | **Done, on by default** (`elastic::Loan`: the memory comes from the slots only while a long text is read: 32,000 tokens 559 → 601 tok/s, 100,000 473 → 517, writing 43.2 → 43.3 and 38.9 → 38.7). When it was taken all the time (2026-12-27, `RATTLE_TOGETHER=2`: 32,000 tokens at 558 → 599 tok/s and 100,000 at 473 → 519, but writing 43.4 → 42.9. With 4 at once 596 and 498, and 42.3). The limit was that writing may lose less than 1%, and it lost 1.2%. Used from 8 batches (16,384 tokens) on |
| 54 | NemoChonk: a prompt after an answer of 64 tokens or more leaves the experts in their slots (idea of capy-flash) | Writing in long chats with NemoChonk | Small | **No gain** (2026-12-27, `RATTLE_KEEP=1`, two rounds in turn: follow-ups written at 46.9 and 46.9 without, 47.2 and 47.5 tok/s with it). Off, and not worth more work |
| 55 | Drafts from the text look in the whole text through an index, not only in its last 4,096 tokens | Giving back long text, with `--draft ngram` or beside a drafter | Medium | **Done** (2026-12-27: Qwen4 repeats a document of 24,000 characters at 78.5 → 142.6 tok/s, the same 7,000 tokens) |
| 56 | After a start, the system prompts and tools of the last 3 kinds of chats are read again while nobody asks (`--starts FILE`, idea of QEngine) | The first answer after a start | Small | **Done, off by default** (2026-12-27: the first answer after a restart, with a system prompt of about 20,000 tokens, 26.5 → 1.1 s, the same text) |
| 57 | Tensor Cores for Qwen4's `IQ4_XS` experts | Reading with Qwen4 | Small to medium | **Not built** (2026-12-27: only two of the three matrices of 8 of 41 blocks have this format, `docs/inventory/qwen4.md`) |
| 58 | The 3060 Ti starts on the next token before all scores are there. A quarter of the vocabulary gives a guess, and four blocks later the other scores say whether it stays | Writing with NemoChonk | Medium | **Done, on by default** (2026-12-27, `RATTLE_EARLY=0` turns it off: 46.6 → 50.2 tok/s greedy and 45.1 → 46.6 at temperature 0.7, means of six texts, the same texts. With `RATTLE_TURN=1` 49.3 → 52.5). About 91% of the guesses stay. Not with drafts or while a grammar limits the answer |
| 59 | The 3060 Ti works on the token that followed the same two or more tokens earlier in the text, while the P100 finishes the one before | Writing with NemoChonk | Medium | **Done, on by default** (2026-12-27, `RATTLE_HINTS=0` turns it off: 50.1 → 52.0 tok/s greedy with the same texts, 47.2 → 49.7 at temperature 0.7, and 48.7 → 58.8 where a text is repeated, one run). Not with drafts or while a grammar limits the answer |
| 60 | Muse Glimmer: the 3060 Ti reads the token that is already certain while the P100 runs the drafter | Writing with Muse Glimmer's drafter | Medium | **Done, on by default** (2026-12-27, `RATTLE_EARLY=0` turns it off: 32.0 → 33.5 tok/s, means of three texts and two runs, the same texts). A pass without drafts takes 28.3 instead of 41.9 ms, so fewer unlikely tokens are checked. Only if two cards hold all blocks |
| 61 | `NVFP4` kernels of their own: with one vector a warp takes 4 rows and loads the next weights before it computes, FP16 Tensor Cores on the 3060 Ti and tiles on the P100 for many | Muse Glimmer in NVFP4 | Medium | **Done** (2026-12-28: writes 23.5 tok/s, `UD-Q4_K_XL` 25.2 in the same session. Reading is 13% slower than with `UD-Q4_K_XL`, open) |
| 62 | Qwen4's kernels in recorded groups (CUDA graphs, `RATTLE_TAPES`) | Writing with Qwen4 | Medium | **No gain** (2026-12-27: 76.1 tok/s without, 78.1 and 74.8 with it, one run each). Not merged, on the branch `graphs-2026-12-25` |
| 63 | Tokens for which a grammar or a forced text leaves no choice are read in one pass (`RATTLE_FILL`) | Calls of tools and answers in a set form | Medium | **Hardly any gain** (2026-12-27: 33 calls of tools in 107 instead of 110 s, under the limit of 5%). Not merged, on the branch `fill-2026-12-25` |

**Note (2026-12-23):** sections 1 to 5 are the sketches of 2026-12-19, from before the work. The table says what became of each: 1, 3, 4 and 5 are built. 2 was dropped at first, and built on 2026-12-24 with the models' own drafters.

## 1. Keep the conversation between requests

`answer` in `engine/serve/src/run.rt` calls `engine.sequence()` for every request, so each chat turn reads the whole history
again. At about 400 tokens/s, a 10,000-token history costs 25 s before the first new token.

### Step A: append only

Keep the sequence in `work`, with the tokens that were really **read** into it.

```rust
struct Held<S> { sequence: S, read: Vec<u32> }

let same = held.read.iter().zip(&job.tokens).take_while(|(a, b)| a == b).count();
if same == held.read.len() && same < job.tokens.len() {
    engine.read(workers, &mut held.sequence, &job.tokens[same..], false, &mut Nothing)?;
} else {
    held.sequence = engine.sequence()?;
    held.read.clear();
    engine.read(workers, &mut held.sequence, &job.tokens, false, &mut Nothing)?;
}
```

- The last token you send out is often not read (end token, `most` reached, client gone). Add to `read` only after a `read` succeeds.
- Drop the held sequence after any error.
- Append only works when history keeps its text. `engine/chat/src/qwen4.rt` removes the reasoning of answers before the last
  user message, unless `keep_reasoning` is set. Without it, every new turn differs at the previous answer, and you need step B.

### Step B: a checkpoint to go back to

The recurrent layers can't run backwards, so save their state at the end of each prompt, just before the generation marker.
Split that `read` in two calls and copy in between. From `State` in `engine/cards/src/block.rt`:

| Part | On going back | Size |
|---|---|---|
| Recurrent `memory` and `recent`, 30 blocks | copy back | about 64 MiB in all |
| Attention `sums` | copy back | tiny |
| Attention `keys`, `values`, `groups` | nothing: later writes replace them | 0 |
| `CardSequence`: `tokens`, `before`, `recent` | copy back | small |

Holding it in RAM costs a copy of about 10 ms, mostly over the P100's slow link. Holding it in VRAM costs expert slots.

Working references:
- `llama.cpp/common/common.h`, `struct common_prompt_checkpoint` (line 1392).
- `llama.cpp/tools/server/server-context.cpp`, `create_checkpoint` (line 2951): when to take one and which to drop.
- `Strata/engine/include/strata/core/conversation_snapshot.hpp` and `conversation_cache.hpp`: several chats, spill to disk.

**Test:** read a text whole, and read it as prefix, checkpoint, other tokens, back, rest. Compare hidden states. Other batch
boundaries round differently, so use the tie rule of `tools/ties.py`.

## 2. Draft with Qwen4's own MTP layer

**Built on 2026-12-24** (`engine/cards/src/qwen4_drafter.rt`, `--draft model`). Numbers in `docs/BENCHMARKS.md`. What differs from the plan below:
- **No second pass after a wrong token.** A pass of up to 9 tokens leaves the inputs of the recurrent layers, the table's convolution and the indexer's sums on the card (13 MB). To forget tokens, the state goes back to the snapshot and takes the
  right tokens' inputs again (`Cards::redo`). That needs no products and no experts. `ngram` uses it too.
- **The drafter's memory** has 8,192 tokens. Of a prompt it reads the last 1,024. When it is full, it forgets the first half. A chat that comes back from RAM or the drive starts with an empty one.
- **Only common tokens are guessed:** the first quarter of the output matrix has 98% of the tokens in English, German and code, and its scores take 0.4 instead of 1.4 ms. If over 15% of a text's tokens are others, the whole matrix is used.
- **How many tokens to check** follows from the drafter's chances, corrected by how often it was right lately.
- A guess takes 1.4 ms, two take 2.7. Of one, attention is 0.34, the scores 0.39, the join of its inputs 0.20 and its experts 0.18 (measured with waits between). Its `Q5_K` products have no kernels of their own; `Q8_0` copies might save 0.3 ms, about 1.5%.

The plan was:

Your GGUF already has it: block 40 and the `blk.40.nextn.*` tensors (`qwen4exp.nextn_predict_layers = 1`).
`engine/qwen4/src/config.rt` subtracts it from the block count. No download is needed.

The graph is in `llama.cpp/src/models/qwen4exp.cpp`, `graph_mtp` (line 618), about 110 lines:

```
e  = rms_norm(embedding(token), enorm), repeated for each of the hc streams
h  = rms_norm(previous residual, hnorm)        one norm over all hc * 2048
r  = eh_proj([e ; h_s])                        4096 -> 2048 for each stream s
r  = hyper-connection + block 40's attention   its own KV cache
r  = hyper-connection + block 40's experts
next h = r
logits = output(hc_head mix of r)
```

The first `h` is the trunk's residual before `output_hc_*`. The draft attention has its own cache, which must be fed too.

The loop. `t0` is the chosen token that hasn't been read:

```
draft d1..dk from (t0, h)
save the recurrent state                        (step B above, but on the card)
read [t0, d1..dk] with all = true               -> scores s0..sk
for i in 1..=k:
    u = sample(s[i-1])                          the normal sampler, on the trunk's scores
    emit u
    if u != d[i]: restore, read [t0, d1..d(i-1)], next t0 = u, stop
if all k matched: emit sample(s[k]) as the next t0
```

Each emitted token is sampled from the trunk's own scores, so temperature and top-p keep their meaning. No separate
acceptance rule is needed.

- **Measure this first:** the time of `read` for 1, 2, 4 and 8 tokens. Drafting pays only if `k + 1` tokens cost well below `k + 1` single passes.
- Replay after a miss is the simple way. Strata's handling is in `Strata/engine/src/q4lite/q4_mtp.cu` and `q4_spec.cu`.
- Block 40's experts take about 530 MiB (gate, up and down in Q5_K), which competes with expert slots.
- Start with k = 2 (Strata's tuned launcher uses `--spec 2`).

## 3. Draft by looking up earlier text

Same verify loop as 2, without a model: find the last few tokens earlier in the text and draft what followed.
- Smallest version: `common_ngram_simple_draft` in `llama.cpp/common/ngram-map.cpp` (about line 49).
- Better version: `Strata/engine/src/spec/suffix_drafter.cpp` (320 lines): longest match through a trigram index.

It helps with code edits and quoting, and does little for free text.

**The whole text since 2026-12-25** (`engine/serve/src/lookup.rt`, not yet timed with a model). Before, only the last 4,096 tokens were searched, so a longer file that
was given back found nothing. `Lookup` keeps the latest place of each run of 3 to 8, 16 and 32 tokens (8, 16 and 32 where 8 have to be equal). The longest run up to 8 with the
latest place counts, as before, and a run of 16 or 32 further back than 4,096 tokens goes first.
Played without a model (`tests/serve:lookup`: a file from this repository's history, then its next version, Qwen4's vocabulary, `--draft ngram --draft-k 4`), accepted tokens for each pass:

| Text at the end | Version | Before | Whole text, runs up to 8 | Now | Passes before, now |
|---|---|---|---|---|---|
| 3,932 tokens | `speaker.rt` `d1fc0d8` | 2.56 | 2.56 | 2.56 | 574, 574 |
| 12,118 | `block.rt` `0f31172` | 0.38 | 3.52 | 3.89 | 4,399, 1,241 |
| 47,076 | `server.rt` `66bad7b` | 0.21 | 2.98 | 3.18 | 20,061, 5,808 |
| 47,431 | `muse_glimmer_pass.rt` `9c73353` | 0.28 | 3.28 | 3.59 | 18,623, 5,206 |

A search took 0.5 to 9 us instead of 9 to 44, beside a video conversion. The first one of an answer also takes in the prompt: 2 ms for 6,053 tokens, 16 to 32 ms for 23,000, 0.27 s for 298,000.
Memory: 4 MiB for 47,000 tokens and 16 for 262,144, or 1.5 and 6 where 8 tokens have to be equal. Real answers only gain where the model does copy.

## 4. Integer Tensor Cores for the experts

`engine/gpu/shim/grouped.cu` multiplies expert tiles in FP32. Q4_K and Q5_K weights are `scale * q - min` for each run of 32,
with `q` a small whole number. So for one row and one run:

```
sum (scale*q[i] - min) * x[i]  =  scale * sum q[i]*x[i]  -  min * sum x[i]
```

- `q` stays exact in int8. `mma.sync.m16n8k32.s32.s8.s8.s32` (sm_80 and up) has K = 32, one run per step.
- `sum x` for each run and token is computed once and shared by all rows and experts.
- `x` becomes int8 slices with one scale per run, as your `tensor.cu` does for Q8_0 with 24 bits.
- Keep 3 slices at first. 2 slices are faster, but your `__dp4a` trial with 16-bit inputs missed the limit (2.2e-4 of 1e-4).

Reference: `Strata/engine/src/q4lite/q4_moe_i8_dev.inc`. It decodes another quantization, but the shared-memory layout, the
`mma16832_s8` wrapper and the activation slicing carry over. The P100 has no Tensor Cores. Single-token writing doesn't gain;
verify passes of 5 tokens or more may.

## 5. Larger batches

`docs/BENCHMARKS.md`: batch 1,024 instead of 512 gave Qwen4 401-428 -> 430 and NemoChonk 248 -> 295 tokens/s. Try 2,048 with
texts longer than one batch, through `tools/capped.sh`, and run the gates again.

## Later, for DeepSeek in v2

- SSD-LLaMA, SSD streaming of huge MoE models: https://arxiv.org/abs/2609.18110 (no code link seen)
- Expert Tiering, built on Strata, unified memory: https://github.com/dsc-chiba-u/uma-moe

## 6. Review optimizations & measure-first checks (2026-12-21)

- **Parallel single-pass model loading (`engine/qwen4`, `engine/cards`):** `qwen4::Pool` loads only routed experts across 4 threads without `Model::load`, and `copy_speed()` is skipped when dual-GPU `do_all()` applies (Qwen4 load 20.7 s → 8.8–9.7 s, ~2.5 GiB RAM saved; NemoChonk 23.2 s → 14.1–18.4 s).
- **Exact fast vocab sampling (`engine/sampling`, `tests/sampling`):** Replaced per-token `before` sort+dedup with a zero-alloc `seen_bits`/`seen_touched` bitset, fixed the `allow_bits` + `repetition_penalty` indexing bug, and added a two-pass `top_k == 0 && top_p < 1.0` candidate filter (132/132 exact match in `tools/check_sampling.py`, `0` decode allocs).
- **Async `move_in` overlap (`engine/cards`):** Deferred `Half { device, half: 0 }.ready()` out of `Cached::move_in` onto `Scratch.pending_move` so H2D expert copies overlap with subsequent blocks and cross-GPU transfers (`8164 slots read back, 0 wrong, 0 lost`).
- **Adaptive `--draft-k` & `/metrics` (`engine/serve`):** Added zero-alloc EWMA acceptance tracking + cooldown in `answer()` (Qwen4 verbatim repeat 98.3 tok/s with 102/102 accepted; free text 45.4 tok/s with 4/8 accepted) and exposed `rattlenode_ram_hwm_bytes`, `rattlenode_draft_attempted_total`, and `rattlenode_draft_accepted_total`.
- **Measure-first studies (no code change needed):**
  - *Routing D2H syncs:* `choices sent back` is 0.18 ms/tok on Qwen4 and 0.32 ms/tok on NemoChonk (below 0.5 ms/tok).
  - *Cache policy on `tests/golden/nemochonk/experts.npz` (65 slots):* Current `HALF_LIFE = 128.0` achieves 43.97% hit rate at 0.58 copies/block/tok, outperforming SLRU 80/20 (43.11% at 0.97 copies) and next-token co-activation prefetch (40.71% at 1.00 copies).
  - *Hyper-connection fusion:* `nsys` Qwen4 decode profile shows `mix_sum` is <0.3 ms/tok total (19.55 ms/tok overall, 49.9 tok/s).
  - *`KV=f32` vs `KV=f16` (Qwen4, 16K context):* `f32` 56.5 tok/s write (63.3 read), `f16` 49.2 tok/s write (79.6 read); `f16` remains a VRAM-capacity tradeoff at long context.

## Drafting for Muse Glimmer
Measured on 2026-12-22 with llama.cpp `0e66caddc` (`--spec-type draft-dflash --spec-draft-n-max 15`), 160 tokens for each question. The draft and the output head ran on the processor, so llama.cpp's own speeds there say nothing about ours.

| Question | Temperature | Tokens for each check by the big model |
|---|---|---|
| Code | 0 / 1 | 4.08 / 3.79 |
| Explanation | 0 / 1 | 3.29 / 2.94 |
| Story | 0 / 1 | 3.22 / 3.24 |
| Arithmetic | 0 | 6.91 |
| JSON list | 0 | 3.88 |
| German | 0 | 3.46 |

Our engine takes 185 ms for the blocks of 1 token, 345 ms for 4 and 503 ms for 8 (17 / 26 / 9 blocks), and the output head comes on top.
**Estimate, not a measurement:** with 3 drafted tokens about 5 tok/s instead of 4.4 on ordinary text, and 6 to 7 on arithmetic. It takes off what the draft (1.75 GiB) displaces from the cards. Since then row 19 takes about 60 ms off a pass of 4 tokens. By calculation that makes about 5.9 tok/s on ordinary text, before what the draft displaces.

**With the `Q4_K` file (2026-12-23)** the numbers above are out of date: a pass takes 39 ms for 1 token, 47 for 2, 58 for 3, 87 for 5 and 161 for 9, and card 1 has about 4 GB
free with a context of 32,768 (not measured with the 163,840 of the run script), so that the draft would displace nothing. **Estimate, not a measurement:** if 4 drafted tokens give 2.6 to 3 tokens for each check and the draft itself takes
10 to 15 ms, ordinary text would go from 25 to about 26 to 31 tok/s, and arithmetic further. The draft model is a program part of its own. The owner wants it in the plan since 2026-12-24.

**Built on 2026-12-24** (`engine/cards/src/muse_drafter.rt`, `--draft model`). Numbers in `docs/BENCHMARKS.md`. With long contexts its matrices and the end of the keys and values take turns in the same memory: with 163,840 tokens allowed, chats of up to 83,968 tokens are drafted.
- Medians in ms: a pass of 2, 3, 4 and 5 tokens 48.9, 62.3, 80.5 and 92.1. The drafter for 1, 2, 3 and 4 tokens 9.9, 12.2, 15.8 and 19.6. So 2 drafted tokens are the best most, and 3 or 4 gave no more.
- A draft is cut where the drafter's own chances say that another token isn't worth its time (`worth` in `engine/serve/src/run.rt`).
- Where 8 or more tokens repeat earlier text, 6 tokens are drafted from there instead.
- The drafter is on the P100. On the 3060 Ti it is faster itself, but the P100 then gets 32 instead of 26 blocks, and 3,900 tokens are read at 194 instead of 291 tok/s.
- Chats that come back from RAM or the drive start with an empty drafter memory. It fills again with the new tokens.

## Drafts drawn with the model's own random numbers (2026-12-25)
**Built, off by default** (measured 2026-12-27 at temperature 1, three texts, one run each: Qwen4 77.2 → 79.6 tok/s, Muse Glimmer 23.6 → 24.2) (`RATTLE_SHARED_DRAW=1`, `engine/sampling/src/coming.rt`). Above temperature 0, the drafters proposed their likeliest token, while the model draws.
Each token takes one random number, and the generator (SplitMix64) can be run ahead on a copy. So the drafter filters its 16 likeliest tokens as the model would, and draws with the number of that place.
The model's own draws aren't touched. Both drafters have these scores on the processor already, so nothing more is fetched. It does nothing with a repetition penalty or with most of `Extra`.

**A simulation with made-up distributions, not a measurement:** temperature 1, `top_p` 0.95, `top_k` 20 (Qwen4) or 64 (Muse Glimmer), and as much noise as makes the two best tokens equal in about 80% of the places, as
llama.cpp measured with Qwen4 at temperature 0. "Mixed" is a drafter that is close in most places and far off in 15%. The ranges are over three sharpnesses of the distributions, with up to 2 drafted tokens and `worth`:

| | First token right, likeliest → shared | Accepted tokens for each written one | Tokens in the same time |
|---|---|---|---|
| Qwen4, mixed | 0.59–0.75 → 0.65–0.78 | +4 to +12% | +1.5 to +3.5% |
| Qwen4, the same noise everywhere | 0.62–0.76 → 0.63–0.75 | +1 to +6% | -0.6 to +1.1% |
| Muse Glimmer, mixed | 0.58–0.76 → 0.62–0.78 | +2 to +8% | +2.0 to +4.5% |
| Muse Glimmer, the same noise everywhere | 0.59–0.75 → 0.61–0.75 | +0.5 to +5% | +0.1 to +2.7% |

- The closer the drafter, the more it gains: 5 to 11% more right first tokens for Qwen4 where the best tokens agree in 86 to 92% of the places. Where they agree in less than about 72%, the likeliest token is as good or better.
- **The order in the draw matters most.** The model adds up from the likeliest token on, and the drafter only knows its own order. With the model's order it would be right in 0.71 to 0.76 instead of 0.63 to 0.69 (same noise, Qwen4).
- **If the model itself drew in the order of the tokens' numbers**, both would have the same order: 0.72 to 0.77 instead of 0.61 to 0.68 for the likeliest token, so 12 to 18% more. That keeps the probabilities but changes the text of every seed, so it isn't built.

**The test that is still to be run** (Qwen4; for Muse Glimmer `DRAFT=model ./run-muse-glimmer.sh`). The texts of a seed must be the same, and the server's log says `draft A/B accepted` and tok/s for each answer:
```sh
for on in 0 1; do
  RATTLE_SHARED_DRAW=$on PORT=8099 ./run-qwen4.sh 2> /tmp/shared$on.log & pid=$!
  until curl -sf localhost:8099/health > /dev/null; do sleep 2; done
  for seed in 1 2 3 4 5 6; do
    curl -s localhost:8099/v1/chat/completions -d '{"messages":[{"role":"user","content":"Write a story about a lighthouse, then explain how its lamp works."}],"temperature":1,"top_k":20,"top_p":0.95,"seed":'$seed',"max_tokens":600}' | jq -r '.choices[0].message' > /tmp/shared$on-$seed.txt
  done
  kill $pid; wait $pid
done
for seed in 1 2 3 4 5 6; do cmp /tmp/shared0-$seed.txt /tmp/shared1-$seed.txt && echo same; done
grep -h accepted /tmp/shared0.log; echo; grep -h accepted /tmp/shared1.log
```
If a text differs, compare `DRAFT=none` too: passes of other lengths may round differently, which a draw close to a border can show.

## What drafting can gain with Qwen4 and NemoChonk (2026-12-24)
The owner wants drafting for all models in the plan since 2026-12-24. This is the measurement before building. It needs two numbers: what a pass of several tokens takes, and how many of its tokens are right.

**A pass on our cards**, context 262,144, 1,200 tokens of text (`SCORES=only FEED=N`, `tests/cards:check`), in ms:

| Tokens in a pass | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Qwen4 | 13.1 | 22.2 | 27.3 | 34.5 | 38.6 |
| NemoChonk | 21.4 | 40.7 | 52.6 | 65.3 | 77.3 |

**Tokens a pass with the models' own MTP layers**, by llama.cpp `0e66caddc` (`--spec-type draft-mtp --spec-draft-n-max N`), temperature 0, 160 tokens for each question. Then the speed against writing without drafts, **calculated as if the drafter took no time**:

| Question | Qwen4, 1 drafted | 3 drafted | NemoChonk, 1 drafted | 3 drafted |
|---|---|---|---|---|
| Code | 1.70, ×1.00 | 2.62, ×1.00 | 1.43, ×0.75 | 1.67, ×0.55 |
| Explanation | 1.78, ×1.05 | 2.50, ×0.95 | 1.37, ×0.72 | 1.54, ×0.51 |
| Story | 1.67, ×0.98 | 2.58, ×0.98 | 1.47, ×0.77 | 1.54, ×0.51 |
| Arithmetic | 1.98, ×1.17 | 3.72, ×1.41 | 1.84, ×0.97 | 2.19, ×0.72 |
| JSON list | 1.95, ×1.15 | 3.27, ×1.24 | 1.54, ×0.81 | 1.74, ×0.57 |
| German | 1.68, ×0.99 | 2.22, ×0.84 | 1.45, ×0.76 | 1.48, ×0.49 |

- **Qwen4's is built now** (section 2). The measured gain is 6 to 48% with 2 drafted tokens.
- **NemoChonk:** it would write slower on every question, even with a free drafter. Not worth building unless passes of two tokens get much faster.
- **Since then (2026-12-24)** passes of 2 tokens take 17.2 ms on Qwen4 and 31.7 on NemoChonk (`docs/KERNEL_PLAN.md`, section 0c). With 1 drafted token and a free drafter that makes ×1.26 for code, ×1.31 for the explanation and ×1.44 for JSON on Qwen4, and about
  ×0.98, ×0.94 and ×1.05 on NemoChonk (calculated). On Qwen4 a drafter would take about 2 ms (a guess), and a wrong token must not cost a second pass, so the state after each token has to be kept on the card.
- **Qwen4, before that:** the drafts are good, but a pass of 2 tokens takes 1.7 times as long as one of 1. That has to come down first. For example, at 1.25 times and 1.5 ms for the drafter, code would gain about 25% (calculated). The same would help `--draft ngram`.
- **Muse Glimmer** is the best case: a pass of 2 tokens takes 1.2 times as long as one of 1. With its `dflash` file, the same six questions and llama.cpp, a pass gives 1.68 to 1.82 tokens with 1 drafted token
  (mean 1.75), 2.05 to 2.46 with 2 (2.33) and 2.42 to 3.56 with 4 (2.90). With our passes of 39, 47, 58 and 87 ms and a drafter that takes 8 to 12 ms (a guess), that makes ×1.24, ×1.36 and ×1.14. So 2 drafted tokens
  should be best: about 33 instead of 25 tok/s (calculated).

## Trials of 2026-12-24
- **A saved profile of the busy experts (feature 4.7): not built.** The same question, first after a start and again after two others: Qwen4 wrote 73.3 and 79.9 tok/s (first token after 0.32 and 0.20 s), NemoChonk 46.6 and 48.4 tok/s (0.63 and 0.57 s). A profile could gain a part of that, once per start.
- **Remembered token numbers (6.14): not built.** Making 87,135 tokens from 270,000 characters takes 29 ms with the request. Reading as many takes about two minutes.
- **Drawing the token on the card (6.8): not built.** It was estimated at under 3% before, and not measured.
- **Pictures:** calculating each share of the attention once instead of once per number of a head changed nothing (Qwen4, 576 rows: 1.33 s before and after, on the 3060 Ti). The time grows only a little faster than the picture, so the matrix products of the layers seem to take most of it (not measured apart). NemoChonk takes 1.8 s for 240 rows of a picture and 8.8 s for 1,055, Muse Glimmer 5.9 s for 1,024 (P100: 2.3, 9.0 and 8.1 s). A faster product for BF16 and FP16 matrices with thousands of rows at once would be the next thing to try. Done since, with a faster attention: number 48.

## Zeros in NemoChonk's experts (2026-12-25)
**Built, on by default since 2026-12-27** (`RATTLE_TURN=0` turns it off) (measured 2026-12-27: 53.0 → 55.5 tok/s, the same four texts, and all of NemoChonk's gates pass) (`engine/kernels/src/turned.rt`, `engine/compute/src/turned.rt`).
- An expert's inner values are `clamped_square(up x)`, so each negative one is exactly zero. vLLM's authors report 84 to 97% zeros for Amazon Ergo, which has the same function. For NemoChonk, 86 to 89% were reported. **Not measured here yet:** `tests/cards:write` prints the share.
- **How:** in rows, a block of 32 weights almost always has some column that counts, so nothing could be skipped. A turned matrix has each group of 32 columns together: the 768 rows' scales, then 384 bytes for each column. It has as many bytes as before.
  With 87.5% zeros, the processor reads about 0.3 of 1.67 MB of the outer matrix. The inner matrix stays as it was, since its input has no zeros.
- **Cards:** the kernels there read rows as before. A turned matrix is copied to a room of 1.67 MB on the card, and a small kernel puts it into its slot in rows, in the same stream as the copy (`shim_write_turned`). Slots that are filled while loading are filled before the turning.
- **Estimate, not a measurement:** the processor's experts take 12.3 ms of a token, about half of it for the outer matrices. The gain would be 10 to 20%, less what the kernel after each copy takes.
- **Loading:** turning ran at 1.3 GB/s on one thread beside the video conversion. Up to 22 GiB on 8 threads would be 2 to 3 s more.
- **Decided (2026-12-27):** `tools/check_zeros.sh` compares the speeds, and `tools/check_turn.sh` passed for the accuracy. Another share of work between processor and card (`fetched_of` in `engine/cards/src/cached.rt`) gained under 1% and was dropped.
- **Later, if it pays:** the 3060 Ti's kernels could skip the same columns.

## The next prompt, read ahead (2026-12-25)
**On by default since 2026-12-27** (table row 50; `engine/serve/src/ahead.rt`, `Memory::read_ahead` in `engine/reuse`). `RATTLE_AHEAD=0` turns it off. `RATTLE_AHEAD=log` does too, but logs how many tokens each new message has read again.
- **Why:** Qwen4's format leaves out the thoughts before the user's last message. So with each new message, all that was written since the one before is read again, with the results of tools. Estimate: about 1 s after a usual answer, up to 30 to 60 s after long work with tools.
- **How:** after an answer without a call, the server makes the tokens that every next prompt begins with: what two different next messages have in common. The model's thread reads them in parts of 512 tokens and looks for new work before each. A request waits for one part at most, and what was read until then stays.
  Nothing is read if the model has another chat's text by then, or already the next message.
- **The mark to go back to:** a chat has at most 8 marks, and the one before the first thought could go during long work with tools. Unless `RATTLE_AHEAD=0` is set, it stays.
- **Not for:** chats with pictures, `preserve_thinking`, answers that a limit or a stop text ended, and the other two models, whose formats keep the thoughts.
- **Costs:** the request's chat is made into tokens three times instead of once. The cards work for a moment after each answer. A program that asks something else right after each answer, such as a title, stops the reading ahead, and it isn't begun again.
- **Why on:** it saves about 9 s after a pause and costs about 1 s if the message comes at once, since one part of 512 tokens is then read alone. After a short answer with thoughts, 39 tokens took 0.19 s. `tools/check_ahead.py PROGRAM QWEN4` measures it.

## Drafts that follow changes (2026-12-25)
**Built, off by default** (measured 2026-12-27, table row 51) (`RATTLE_FOLLOW=1`, `Follower` in `engine/serve/src/lookup.rt`).
- `Lookup` loses its place at each token that differs, and needs 3 or 8 equal ones to find it again. `Follower` remembers the place, looks for the next two equal tokens within 24 on each side, and goes on there. What stood between, up to 8 tokens on each side, is a changed name from then on, until the old one stays somewhere.
- Played without a model (`tests/serve:lookup`, Qwen4's vocabulary, all passes of a group together, beside a video conversion). 40 files of this repository with one name changed or four lines put in, and 31 with their real last change:

| | `ngram`, 3 equal tokens (Qwen4) | `ngram`, 8 equal tokens | Beside a drafter, 8 equal tokens |
|---|---|---|---|
| A changed name | 37,055 → 33,413 passes (-10%) | 41,500 → 33,520 (-19%) | 32,627 → 24,158 (-26%) |
| Lines put in | 34,760 → 34,227 (-2%) | 35,832 → 35,065 (-2%) | 26,436 → 25,622 (-3%) |
| Real changes | 35,576 → 34,612 (-3%) | 38,134 → 35,949 (-6%) | 29,963 → 27,677 (-8%) |

- "Beside a drafter" counts only the drafts from the text. The drafter helps in the same places, so the gain there is smaller. A search takes 0.5 to 1.3 us instead of 0.3 to 0.6.
- **Why off (2026-12-27):** a file with changed names is given back about 14% faster, but ordinary text is written about 4% slower: 95 and 96 → 93 and 90 tok/s after short prompts, 89 and 91 → 85 and 86 after long ones, the same texts.
- **Idea, not built or measured:** beside a drafter, 8 equal tokens are enough to start a copy, also in ordinary text. After a difference, two equal tokens are enough for `Follower` to go on, and its up to 6 tokens then take the place of the drafter's better guess.
  It could keep its place over a difference only if at least 32 tokens in a row were equal before it, and else leave the text to `Lookup` and the drafter. A real copy reaches that at once. That is one more counter in `Follower::compare`. `tests/serve:lookup` can show without a model what it costs on changed files, and one run of `tools/check_ahead.py` and one of ordinary text would decide it.

## Speed review groups G1–G6 (2026-12-29)
**Built and merged locally into `main` (`5d2dfed`, not pushed).** All nine new switches default on (`0` disables unless noted). Full logs: `/mnt/Stuff/reports/speed-review-2026-12-28/`.
- **G1 (`83b524d`, `RATTLE_TURN_GROUPED`, `RATTLE_TOGETHER_FROM=4`):** hybrid turned MXFP4 guest layout (`shim_outer_turned` / `shim_grouped_outer_turned`) skips `turn_back` during prefill while keeping resident experts row-major; `together()` threshold lowered `8 → 4`. NemoChonk 300 read `241.8 → 264.6 tok/s` (+9.4%), 8k `529.4 → 560.0` (+5.8%). *Reverted:* `batch=4096` cap (decode -23%, +8 GiB RAM).
- **G6 (`3e5f2f6`, `RATTLE_CP_ASYNC`):** double-buffered `cp.async.cg.shared.global` in `tensor_product` (`sm_80+`, `blocks % 8 == 0`, +8 KB shmem). NemoChonk 8k read `556.7 → 611.4 tok/s` (+9.8% over `G1`; **620.0 tok/s** combined on `main`, beating `llama.cpp`'s 605 tok/s).
- **G2 (`59b0613`, `RATTLE_FIX_SPILLS`, `RATTLE_MUSE_FAST_DRAFT`):** `outer_first` for `Q4_K`/`Q5_K` (Qwen4 write 128 `73.4 → 75.2 tok/s`, +2.5%), zero-roundtrip Muse draft (`52.4 → 53.1 tok/s`, +1.3%), `multiply_nvfp4<8,4>` base+stride (`251 → 239` regs, 0 spills), strip `count > 32` guard, `multiply_q4k_one<1>` wide. *Reverted:* Muse `batch=256/512` (8k prefill `279.9 → 262.3 → 214.0 tok/s`) and `multiply_q4k_few<4, 6/7>` (`53.4 → 49.1 tok/s`).
- **G3 (`a86c53d`, `RATTLE_FAST_LOAD`):** unlocked `cudaHostRegister` in `shim_pin`, parallel `Matrix::turn_all` (up to 8 threads), Muse `PinnedBlock::from_staged` single disk read, cached GPU names/driver in `watching.rt` (`OnceLock`), `tools/report.sh` `dflash` regex fix. Qwen4 warm load `6.6 → 6.2 s` (-6.1%).
- **G4 (`1e39df8`, `RATTLE_HALF_LIFE=128.0`, `RATTLE_ROUNDING_MIB=8`):** exposed tuning switches. Periodic bench IDs gave identical `64.68%` hits for `HL=128/64/32`; `ROUNDING_MIB=2` alone did not fit 26 Qwen4 blocks at `ctx=262144`.
- **G5 (`7b1dfcf`, `RATTLE_FAST_SAMPLE`):** conservative `min_p` cutoff skips `f64x4::exp()` below `best + (ln(least) - 1e-6) / inv_temp` in `weigh_all`. NemoChonk (`temp=0.7, min_p=0.005, top_k=0`) write 128 `77.3 → 78.8 tok/s` (+1.9%).

# Speedups (2026-12-19, updated 2026-12-20)

Ordered by value for the work. Sketches for unbuilt items are **not compiled or proved**. Paths under `llama.cpp/` and `Strata/` mean
`/mnt/Stuff/llama.cpp` and `/mnt/Stuff/Strata-git/Strata`. Both are MIT licensed: keep their copyright notice if you port code.

| # | Technique | Speeds up | Size of job | Status (2026-12-20) |
|---|---|---|---|---|
| 1 | Keep the conversation between requests | Time to first token in chats | Small | **Done** (`71f7efa`, `engine/reuse` + `saved.rt`; TTFT 0.7–0.8 s on 7k–10k chats) |
| 2 | Draft with Qwen4's own MTP layer | Writing | Large | **Open** (reuses `Snap` verify/rollback loop from #3) |
| 3 | Draft by looking up earlier text | Writing that repeats its input | Small, after 2's verify loop | **Done** (`528de3c`, `--draft ngram --draft-k N`; Qwen4 58.4 → 91.1 tok/s on code repeats, 0 regression on free text) |
| 4 | Integer Tensor Cores for the experts | Reading, on the 3060 Ti | Medium | **Partial** (`8853998`, `MXFP4` done: 2.5× on card 0, NemoChonk +34–36% prefill; `Q4_K`/`Q5_K` still open) |
| 5 | Larger batches | Reading long prompts | A test run | **Partial** (`8853998`, default raised to `1024`: Qwen4 615.5 tok/s, NemoChonk 370.7 tok/s at 8k; `2048` untested) |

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

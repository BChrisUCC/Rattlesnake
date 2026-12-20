# Benchmarks (2026-12-19, updated 2026-12-20)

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

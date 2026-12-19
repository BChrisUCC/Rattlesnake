# Benchmarks (2026-12-19)

`tools/bench.sh` made this table. Each run reads 4 texts (Qwen4: 85, 172, 216 and 600 tokens; NemoChonk: 81, 86, 101 and
600) and writes 128 tokens after each, always the likeliest. Context 4096, batch 32, 8 CPU threads, the planner's own
split, nothing else running. One run each. The texts of the two models differ, so don't compare the models by them.

| Model | Where | Read, tokens/s | Written, tokens/s | Uses of experts with a slot | Swap, bytes |
|---|---|---|---|---|---|
| qwen4 | CPU, 8 threads | 16.1 | 8.5 | none on cards | 0 |
| qwen4 | 3060 Ti and CPU | 70.5 | 54.9 | 74.02% | 0 |
| qwen4 | P100 and CPU | 65.7 | 37.0 | 87.77% | 0 |
| qwen4 | Both cards and CPU | 185.9 | 57.2 | 93.71% | 0 |
| nemochonk | CPU, 8 threads | 13.3 | 5.6 | none on cards | 0 |
| nemochonk | 3060 Ti and CPU | 46.5 | 40.1 | 44.40% | 0 |
| nemochonk | P100 and CPU | 34.7 | 24.2 | 62.89% | 0 |
| nemochonk | Both cards and CPU | 66.7 | 35.6 | 57.13% | 0 |

- **NemoChonk writes a little faster on the 3060 Ti alone than on both cards**, 40.1 against 35.6 tokens/s here, and 38.3 to
  40.0 against 35.8 to 36.2 in three earlier runs. Both cards read faster. `--gpu 0` chooses the 3060 Ti. Both cards stay
  the default, since long prompts gain more than answers lose.
- All threads were on the fast cores (`--cores all-fast`, the default for up to 16 threads here). Reading speeds vary by
  several tokens/s from run to run.
- The table is from before the 3060 Ti's Tensor Core products. With them, two runs each, the 3060 Ti alone reads 86.8 and 86.8
  tokens/s with Qwen4 and 54.4 and 55.5 with NemoChonk. Without them, in the same session, it was 77.5 and 71.9, and 50.0 and
  52.0. With both cards the difference was within the noise for these texts. Writing doesn't use them.
- The column for slots only counts blocks in which not every expert has one. Other uses are computed on the CPU.
- While a model runs, only rows of two tables come from the file: that of the token, and for Qwen4 also those of its lookup
  table. `rattlenode` prints how long that takes after each answer. Linux keeps rows in free memory that were read before.
- After the text of 600 tokens on both cards, Qwen4 had read 12,359 rows from the file, at 0.8 microseconds each, so from
  memory that Linux kept. For NemoChonk it was 727 rows at 153 microseconds each.
- Between the cards go 32,768 bytes a token for Qwen4 and 36,864 for NemoChonk.

Machine: RTX 3060 Ti 8 GB (card 0), Tesla P100 12 GB (card 1), 64 GB of RAM, CUDA 12.9. The CPU kernels use AVX2.

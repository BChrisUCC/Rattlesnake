# Benchmarks (2026-12-19)

`tools/bench.sh` made this table. Each run reads 4 texts (Qwen4: 85, 172, 216 and 600 tokens; NemoChonk: 81, 86, 101 and
600) and writes 128 tokens after each, always the likeliest. Context 4096, batch 32, 8 CPU threads, the planner's own
split, nothing else running. One run each. The texts of the two models differ, so don't compare the models by them.

| Model | Where | Read, tokens/s | Written, tokens/s | Uses of experts with a slot | Swap, bytes |
|---|---|---|---|---|---|
| qwen4 | CPU, 8 threads | 14.9 | 8.4 | none on cards | 0 |
| qwen4 | 3060 Ti and CPU | 74.3 | 47.4 | 74.02% | 0 |
| qwen4 | P100 and CPU | 63.2 | 36.0 | 87.77% | 0 |
| qwen4 | Both cards and CPU | 183.4 | 56.1 | 93.71% | 0 |
| nemochonk | CPU, 8 threads | 12.7 | 5.5 | none on cards | 0 |
| nemochonk | 3060 Ti and CPU | 51.7 | 40.0 | 44.40% | 0 |
| nemochonk | P100 and CPU | 37.2 | 23.6 | 62.89% | 0 |
| nemochonk | Both cards and CPU | 67.4 | 36.0 | 57.13% | 0 |

- **NemoChonk writes a little faster on the 3060 Ti alone than on both cards.** Two more runs each gave 38.3 and 38.4
  against 35.8 and 36.2 tokens/s. Both cards read faster, 68.2 and 69.6 against 48.4 and 49.4. `--gpu 0` chooses the
  3060 Ti. Both cards stay the default, since long prompts gain more than answers lose.
- The column for slots only counts blocks in which not every expert has one. Other uses are computed on the CPU.
- While a model runs, only rows of two tables come from the file: that of the token, and for Qwen4 also those of its lookup
  table. `rattlenode` prints how long that takes after each answer. Linux keeps rows in free memory that were read before.
- Between the cards go 32,768 bytes a token for Qwen4 and 36,864 for NemoChonk.

Machine: RTX 3060 Ti 8 GB (card 0), Tesla P100 12 GB (card 1), 64 GB of RAM, CUDA 12.9. The CPU kernels use AVX2.

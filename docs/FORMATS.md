# Weight formats

How `engine/kernels` reads each format. Written from the layouts in llama.cpp's `ggml-common.h` and the reference
functions in `ggml-quants.c`. No code was copied. `tools/check_kernels.py` has the same formulas in NumPy.
All numbers are little-endian. `half` is a 16-bit float. Every product is rounded to FP32, in the order written.

| Format | Weights, bytes | Layout | Weight |
|---|---|---|---|
| F32, F16, BF16 | 1, 4 or 2 | the number | itself |
| Q8_0 | 32, 34 | `d` half, 32 signed bytes | `d * q` |
| IQ4_NL | 32, 18 | `d` half, 16 bytes | `d * T[q]` |
| MXFP4 | 32, 17 | exponent byte `e`, 16 bytes | `2^(e-128) * M[q]` |
| Q4_K | 256, 144 | `d` half, `m` half, 12 bytes of scales, 128 bytes | `(d*s) * q - m*t` |
| Q5_K | 256, 176 | as Q4_K, with 32 bytes of top bits before the 128 | the same, `q` has 5 bits |
| Q6_K | 256, 210 | 128 bytes, 64 bytes of top bits, 16 signed scales, `d` half | `(d*s) * (q - 32)` |
| IQ4_XS | 256, 136 | `d` half, 16 bits of scale tops, 4 bytes of scale bottoms, 128 bytes | `(d*(s-32)) * T[q]` |
| Q4_0 | 32, 18 | `d` half, 16 bytes | `d * (q - 8)` |
| Q4_1 | 32, 20 | `d` half, `m` half, 16 bytes | `d * q + m` |
| NVFP4 | 64, 36 | 4 scale bytes `e`, 32 bytes | `(v(e) * M[q]) * S`, with `v` and `S` below |
| Q5_0 | 32, 22 | `d` half, 4 bytes of top bits, 16 bytes | `d * (q - 16)`, `q` has 5 bits |
| Q5_1 | 32, 24 | `d` half, `m` half, 4 bytes of top bits, 16 bytes | `d * q + m`, `q` has 5 bits |
| Q2_K | 256, 84 | 16 bytes of scales, 64 bytes of 2-bit weights, `d` half, `m` half | `(d*s) * q - m*t` |
| Q3_K | 256, 110 | 32 bytes of top bits, 64 bytes of 2-bit weights, 12 bytes of scales, `d` half | `(d*(s-32)) * (q - 4)`, `q` has 3 bits |
| IQ1_S | 256, 50 | `d` half, 32 bytes of places, 8 words of 16 bits | `(d/8 * (2n+1)) * (8v ± 1)` |
| IQ1_M | 256, 56 | 32 bytes of places, 16 bytes of top bits and signs, 8 bytes of scales | as IQ1_S |
| IQ2_XXS | 256, 66 | `d` half, 8 times: 4 bytes of places and 4 bytes of signs and `n` | `(d/8 * (2n+1)) * ±G` |
| IQ2_XS | 256, 74 | `d` half, 32 words of 16 bits (9-bit place, 7 signs), 8 bytes of `n` | `(d/8 * (2n+1)) * ±G` |
| IQ2_S | 256, 82 | `d` half, 32 bytes of places, 32 bytes of signs, 8 bytes of top place bits, 8 bytes of `n` | `(d/8 * (2n+1)) * ±G` |
| IQ3_XXS | 256, 98 | `d` half, 64 bytes of places, 8 words of 4 bytes of signs and `n` | `(d/4 * (2n+1)) * ±G` |
| IQ3_S | 256, 110 | `d` half, 64 bytes of places, 8 bytes of top place bits, 32 bytes of signs, 4 bytes of `n` | `(d * (2n+1)) * ±G` |

- `T` is -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.
- `M` is 0, 1, 2, 3, 4, 6, 8, 12, then the same below zero, with 0 for index 8. It is twice the FP4 value. An exponent of 255
  is NaN in the standard. ggml reads it as a number, and so do we.
- NVFP4 has a scale byte for each run of 16 weights, and the run's 8 bytes have its weights as in the rule below. The low 7 bits of `e` are 4 bits of exponent
  and 3 more: `v` is `2^(x-8) * (1 + m/8)`, or `2^-7 * m/8` for `x` = 0, which is half of the number that the byte stands for, since `M` is twice the FP4 value.
  The byte 0x7f counts as 0, as in ggml. `S` is one FP32 number for the whole matrix (one for each expert), which the file has in another tensor: `X.scale` for
  `X.weight`. A matrix without it is refused, and so is an `X.scale` beside a matrix in another format. `X.input_scale` isn't needed.
- In memory, a row of NVFP4 carries `S` itself: its 32 bits lie in the highest bits of the row's first 32 scale bytes, which the format doesn't use
  (`carry_scale` in `engine/kernels/src/rows.rt`, called while a file is read). So rows can be moved and joined like those of all other formats, and nothing gets
  larger. A row needs at least 512 weights for that. On the cards all numbers of a row come first and then its scales (format 140), as with Q8_0 (108).
- A byte holds two 4-bit numbers. Its low half belongs to the first half of the run (16 of 32 weights, or 32 of 64).
- Q4_K and Q5_K have 8 runs of 32, with a 6-bit `s` and `t` each. Runs 0 to 3 have them in the low 6 bits of scale
  bytes 0 to 3 and 4 to 7. Runs 4 to 7 have the low 4 bits in the halves of bytes 8 to 11, and the top 2 bits in the top of
  bytes 0 to 3 and 4 to 7.
- Q4_0 to Q5_1 keep the low 4 bits as in the rule above. In Q5_0 and Q5_1, bit `i` of top byte `g` is the fifth bit of
  weight `8g+i`.
- Q2_K has a byte for each run of 16, with `s` in its low half and `t` in its top half. In each half of the block (128
  weights), a byte holds the weights `k`, `k+32`, `k+64` and `k+96`, from the low bits up.
- Q3_K has 16 runs of 16 with a 6-bit `s` each. Its low 4 bits are in the halves of 8 bytes (runs 0 to 7 in the low halves),
  its top 2 bits in 4 further bytes. The 2-bit weights lie as in Q2_K. Bit `j` of top byte `k` is the third bit of the weight
  `k + 32j` of each half.
- The IQ1 to IQ3 formats read 8 sizes (or twice 4) from a table `G` at a "place". The tables are `engine/kernels/src/grids.rt`
  and `engine/gpu/shim/grids.h`, written by `tools/make_grids.py`. A set sign bit means minus.
  - IQ2_XXS, IQ2_XS and IQ3_XXS store 7 signs for 8 weights. The eighth makes the number of minuses even.
  - `n` has 4 bits. It holds for 32 weights in IQ2_XXS, IQ3_XXS and IQ3_S, and for 16 in IQ2_XS and IQ2_S.
  - In IQ2_S and IQ3_S, a place's top bits lie apart: 2 bits for IQ2_S, and 1 for each of the two places of IQ3_S.
- IQ1 weights are -1, 0 or 1 (`v`) from the table, all moved up or down by an eighth.
  - IQ1_S: each 16-bit word is for 32 weights. It has 3 top place bits for each 8, then `n` (3 bits), then whether it is down.
  - IQ1_M: 4 bits for each 8 weights give 3 top place bits and, in the top one, down. `n` has 3 bits for each 16 weights, in
    4 words of 16 bits. The top 4 bits of those words together are `d`.
- The formats from Q4_0 on are seldom used. On the processor they unpack 8 weights and then multiply, so they are simpler and slower
  than the others: 1.6 to 10.5 billion weights a second. Their tables and card kernels made the program grow from 24.4 to 32.2 MB.
- On the cards Q2_K, Q3_K and IQ1 to IQ3 have kernels of their own since 2026-12-24, as Q5_K and IQ4_XS do (`engine/gpu/shim/lanes.h`,
  and `tensor.cu` for many vectors on the 3060 Ti, but not for IQ1_M, IQ2_XS and IQ2_S; speeds in `docs/BENCHMARKS.md`). Q4_0 to Q5_1 still use the general one.
- Unpacking is bit-exact. A product with a vector applies a run's scale to the run's sum, so it rounds differently.

## Files with directions (`--steer`)
A GGUF file, version 3, with these entries. Anything else in it is refused, and so are numbers that aren't finite.

| Entry | |
|---|---|
| `general.type` | `steer` |
| `general.architecture` | The model's |
| `steer.version` | 1 (whole number) |
| `blk.N.mixer.direction`, `blk.N.ffn.direction`, `blk.N.state.direction` | F32, up to 64 rows as long as the model's inner state, each of the length 1. For what the attention or recurrent part of layer N writes, or its experts or feed-forward part, or for the whole state after the layer |
| `blk.N.PLACE.strength` | F32, a number for each row, 1 without it. The user's X is multiplied with it |
| `blk.N.PLACE.center` | F32, a number for each row, 0 without it: how much of the direction stays when it is removed |
| `blk.N.PLACE.gap` | F32, a number for each row, only from `--contrast`: how far beyond the center the prompts of its first list lie on average. `--refusal-signal` needs it, and it changes no result. Versions before 2026-12-30 refuse a file with it |

What the part writes, `y`, becomes `y - X * strength * (y . v - center) * v`, for one row `v` after another. `rattlenode directions` and `--contrast` write such files.

NInfer-all's files with `adapter.type` = `ninfer.direction` are read too. There `blk.N.attn_output.basis` and `blk.N.ffn_output.basis` hold the directions as columns, so the count comes first in the shape, each with a `strength` tensor and no center. `general.architecture` may have a size after the model's name, such as `nemochonk_nano`.

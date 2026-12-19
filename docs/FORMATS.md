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

- `T` is -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.
- `M` is 0, 1, 2, 3, 4, 6, 8, 12, then the same below zero, with 0 for index 8. It is twice the FP4 value. An exponent of 255
  is NaN in the standard. ggml reads it as a number, and so do we.
- A byte holds two 4-bit numbers. Its low half belongs to the first half of the run (16 of 32 weights, or 32 of 64).
- Q4_K and Q5_K have 8 runs of 32, with a 6-bit `s` and `t` each. Runs 0 to 3 have them in the low 6 bits of scale
  bytes 0 to 3 and 4 to 7. Runs 4 to 7 have the low 4 bits in the halves of bytes 8 to 11, and the top 2 bits in the top of
  bytes 0 to 3 and 4 to 7.
- Unpacking is bit-exact. A product with a vector applies a run's scale to the run's sum, so it rounds differently.

# Mismatch report against PROMPT.md, 2026-12-18

**Since then (note of 2026-12-23):** the KV cache is `f32` by default since 2026-12-20. `f16` and `q8_0`, which C4 names, have to be chosen (`PROGRESS.md`).

Sources: (1) the metadata and tensors of the two GGUFs (`docs/inventory/`), (2) the official code and configs:
transformers `models/qwen4_moe` at `6368664f` with `Qwen/Qwen4-35B-A3B`'s config, and
`mistral/Mistral5-NemoChonk-Preview` at `16916ca8` with `params.json`. "Adds" means that PROMPT.md is silent.
**Acknowledged by the owner on 2026-12-18, with the recommendations in A1 to A4 and the NemoChonk reference plan in D.**

## A. Choices for the owner
| # | PROMPT.md | What Rattle allows | Recommendation |
|---|---|---|---|
| A1 | Syscall layer with `mmap`, `madvise`, `mlock`, `clone`/futex | The proof model refuses these, and `sched_setaffinity`, on purpose (`left_out` in `rattle/logic/linux/calls/src/Calls.antt`). The runtime handles threads and heap memory itself. | Read weights with `pread64` into heap buffers, use the library's threads, and put `mlock` and thread pinning in the C shim |
| A2 | Freestanding binary, no glibc, with a C/CUDA shim | Foreign code makes libc start the process and links Rust's std. The verdict then covers MIR only, with each foreign contract as an axiom. | Accept it, and say so in `TRUST.md`. A CPU-only build can stay freestanding |
| A3 | CPU kernels in pure Rattle with AVX-VNNI and F16C | There is no `core::arch` or `asm!`. `asm fn` has no AVX-VNNI or F16C instruction. No verdict covers a program with both foreign code and an `asm fn`, and an unproved build runs the `asm fn`'s slow reference body. So a CUDA binary can only use `Simd`, at AVX2 level. | Write kernels with `Simd` and measure them in Milestone 1. If they are too slow, ask the owner about C kernels in the shim |
| A4 | Runtime `cpuid` dispatch | I found no CPU detection in the library, and Rattle's baseline is already x86-64-v3 | Require AVX2 at startup through the shim or `/proc/cpuinfo`. No scalar path |

## B. Qwen4-35B-A3B
Confirmed: 40 main blocks and one MTP block, 30 recurrent and 10 attention layers, sizes, heads, experts, the nine
quant types, and the table's shape.

| # | PROMPT.md | Files and official code |
|---|---|---|
| B1 | `compress_ratios = 4`, top-k 2,048 | The top-k counts tokens. Keys are averaged over groups of 4, so 512 groups are chosen, plus an unfinished group of up to 3 tokens. Scores are `relu(q·k)` summed over 4 heads. It only matters past 2,048 tokens |
| B2 | Attention: 16 heads, length 256 | Adds: `attn_q` is 8,192 wide, half of it a sigmoid gate on the output. RoPE covers 64 of 256 dims, theta 1e7, with interleaved sections 11/11/10 |
| B3 | Recurrent layers are `ssm_*` | Adds: a gated delta net with 16 query/key heads and **32** value heads of 128, a width-4 causal convolution and a sigmoid output gate. The GGUF reorders its value heads relative to the official weights |
| B4 | Hyper-connections: 4 streams, low rank 256 | Adds: these are input-dependent gates at each sublayer, with a separate mixer before the output head |
| B5 | MoE: top-8 plus a shared expert | Adds: softmax over all 256, renormalised over the top 8. The shared expert has its own sigmoid gate |
| B6 | Table used "at layer 1" | It is the second block (0-based 1, and 2 in the official 1-based config). 2-grams and 3-grams, 8 rows each, hashed with 64-bit multipliers, and reset at token 248044. It also has a dilated (3) width-4 convolution, so the layer has state to keep while decoding |
| B7 | Chat template in metadata | The template calls itself "for compatibility only". The official encoder marks which text may hold control tokens, so user text can't inject them. Follow the encoder, and use it for the golden prompts |
| B8 | Silent on stop tokens | The GGUF's end token is 248046, and the official config's is 248044. Stop at both |
| B9 | "35B" | Parts: the main model, about 20B of table and 2B of MTP, by the model card |

Norm weights in this GGUF are stored as the official weight plus 1, and `ssm_a` as `-exp(A_log)`.

## C. NemoChonk-Nano-95B-A7B
Confirmed by both sources: 40 blocks and 72 sublayers (32 GDP, 8 sparse attention, 28 MoE, 4 dense FFN), 512 experts
with top-10, latent size 768, 3 residual streams, 3 Householder steps, 16 query heads and 1 KV head, and the types
MXFP4, Q8_0 and F32.

| # | PROMPT.md | Files and official code |
|---|---|---|
| C1 | `rope.freq_base` is present, so is it NoPE? | NoPE is right (`"nope": "nope"`). The key is unused |
| C2 | "clamped ReLU²" | It is `relu(16 * tanh(x / 16))²`, a smooth limit and not a clamp |
| C3 | FP8 indexer | FP8 in the original, Q8_0 in this file. Dense weights likewise |
| C4 | KV cache in FP8 | Official cache rows are FP8 with 4 scales. v1's `f16` and `q8_0` cover it, and the cache is small (8 KiB a token in F16) |
| C5 | Top-10 routing | Adds: sigmoid scores, plus a bias for the choice, normalised over the chosen ten and scaled by 3.16 |
| C6 | GDP | Adds: 24 heads, query/key size 128 and value size 64, an SiLU output gate and a width-4 convolution over 16,896 channels. Decay applies on the first of the 3 steps, and the read is on the last |
| C7 | Weights read/write/forget | They are static, and the GGUF stores them already transformed |
| C8 | Same numbers as the official run | The official run also quantizes activations to FP8 or MXFP4 as it goes. An engine with unquantized activations is closer to FP32 than to the official deployment, so FP32 is the right reference |

The router and residual details in C5 to C7 were read in llama.cpp's source and in the GGUF, with `params.json` agreeing
on the settings. I have not traced each of them through the 12,000 lines of vLLM code.

## D. Reference for golden fixtures
**Qwen4: works on this machine.** `tools/reference/qwen4_golden.py` runs the official forward pass one layer at a
time in FP32 on these GGUF weights. All 40 layers are finite, the hash constants that the official code computes equal
the GGUF's, and "... The capital of Italy is" gives " Rome" (logit 23.7, next 14.2). It takes 5 to 14 s a layer, so about
5 minutes a run. Many prompts should share one pass.

Cross-check against llama.cpp on the CPU, last position: the same top token, cosine 0.9975, RMS logit difference 0.20.

**The gap is llama.cpp's 8-bit rounding of activations (found in Milestone 2).** On the same 26 tokens our FP32 pass is
within 1.5e-5 of every official score. `tools/rounded_pass.sh` builds a copy of it that rounds the inputs of products to
8 bits as llama.cpp's CPU kernels do. RMS differences of the last position's scores:

| | official | llama.cpp |
|---|---|---|
| our pass | 0.0000023 | 0.20 |
| rounded as in llama.cpp | 0.24 | 0.18 |
| rounded with 98% of the 8-bit range | 0.20 | 0.15 |

The two ways of rounding differ from each other by 0.19, so llama.cpp is as close to them as they are to each other, and
its deviations correlate with theirs (0.65 and 0.70). I did not compare llama.cpp layer by layer. For engine work this
means: llama.cpp's scores are good to about 0.2, the top token changed at 2 of 26 positions from rounding alone, and an
AVX-VNNI path with 8-bit activations would miss this project's gates for identical weights.

**NemoChonk: the official code can't run here as it is.** Its operators are Triton and CUTLASS kernels inside vLLM that
assert CUDA, MXFP4 experts are built for compute capability 9.0 and newer, and this machine has 8.6 and 6.0, with
20 GiB of VRAM for a 50 GiB model. Its fallback for older GPUs takes unquantized experts only. I read this in
the code and did not try to run it.

llama.cpp (`0e66caddc` plus three locally changed files) does run this GGUF on the CPU, and gives " Rome" for the same prompt
(logit 20.0, next 12.9). The agreed plan:
1. Write a small FP32 layer-by-layer port of the official math in PyTorch, like the Qwen4 script, at the start of 5b.
2. Use llama.cpp as a second, independent reference, as PROMPT.md allows for tests.
3. Set the gates against the port, and treat any clear disagreement between the two as a bug to explain.

The same numeric gates can then stay, so the weaker perplexity fallback isn't needed.

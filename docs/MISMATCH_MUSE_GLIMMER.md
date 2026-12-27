# Mismatch Report: Muse Glimmer 1.5 (30B) Unsloth GGUF

Date: 2026-12-21, updated 2026-12-23  
Model snapshot: `/mnt/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/`

**Since 2026-12-22 the engine's file is `UD-Q4_K_XL`** (14.61 GiB, `docs/inventory/muse_glimmer_q4.txt`). Its architecture, tokenizer and chat template need nothing new. All its matrices are
`Q4_K`, so M6 and the sizes in H1 and H2 only hold for the older `UD-Q6_K_XL` file, for which this report was made.
The draft model of section D is built since 2026-12-24 (`--draft model`, on in `run-muse-glimmer.sh`, `docs/SPEEDUPS.md`).

Sources (in priority order):
1. Actual GGUF v3 headers and tensor descriptors in `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, and `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (`docs/inventory/muse_glimmer_unsloth.txt`).
2. Local `llama.cpp` reference implementation at commit `0e66caddc` (`/mnt/Stuff/llama.cpp/src/models/muse-glimmer.cpp`, `dflash.cpp`, `llama-model.cpp`, `llama-graph.cpp`, `llama-vocab.cpp`).
3. Build prompt specification.

"Adds" means the build prompt was silent on a detail required for numerical parity.

---

## A. Architecture & Forward-Pass Mismatches (Critical for M1)

Confirmed: `general.architecture = "muse-glimmer"`, 52 blocks, `embedding_length = 6656`, `feed_forward_length = 19968`, 32 Q heads, 2 KV heads (16:1 GQA), `head_dim = 128`, `context_length = 1,048,576`, `rope.freq_base = 500,000.0`, `layer_norm_rms_epsilon = 1e-5` (`9.999999747378752e-06`), `logit_scale = 0.1961161345243454`, `final_logit_softcapping = 20.0`, `sliding_window = 2048`, 3:1 `sliding_window_pattern = [True, True, True, False, ...]` (39 SWA + 13 global), 731 tensors total (`52 × 14 + 3`), vocab `202,048` (439,802 merges).

| # | Build Prompt | Ground Truth (GGUF + `muse-glimmer.cpp`) | Impact |
|---|---|---|---|
| **M1** | Silent on embedding normalization | **Unweighted RMSNorm is applied immediately after `token_embd` lookup** (`build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)` with `eps = 1e-5`) before block 0. | Critical — omitting this breaks layer 0 completely. |
| **M2** | Single `RMSNorm Epsilon: 1e-5` | **Post-attention (`post_attention_norm`) and post-FFN (`post_ffw_norm`) RMSNorms use `post_norm_eps = 1e-8f`**, while pre-attention, QK-norm, pre-FFN, embedding norm, and final `output_norm` use `1e-5f`. | Critical — must pass `1e-8` to post-norms. |
| **M3** | Silent on RoPE pairing style & global layers | **RoPE uses `LLAMA_ROPE_TYPE_NORM`** (adjacent pairs `(2k, 2k+1)`, NOT NeoX half-split) and is applied **only on sliding-window layers** (`rope_pattern = is_swa_impl`: `il % 4 != 3`, 39 layers). Global layers (`il % 4 == 3`, 13 layers) are **NoPE** (RoPE skipped). | Critical — applying RoPE on global layers or using NeoX breaks attention. |
| **M4** | Silent on norm weight `+1` folding & QK-norm values | All norm weights in the GGUF already have `+1` folded at conversion time (multiply directly, do NOT add `1.0` at runtime). `blk.X.attn_q_norm.weight` is synthesized constant `3.87` (absorbing `qk_scale_factor`) and `blk.X.attn_k_norm.weight` is constant `1.0`. `output_norm.weight` has range `[-4.8125, +5.40625]` (mean `-0.0112`) and is multiplied directly. | Critical — adding `+1` would corrupt all norms. |
| **M5** | `attn_gate(x)` ambiguous on input tensor | `gate = attn_inp @ attn_gate.weight^T` uses the **pre-attention normed** hidden state `attn_inp` (not raw residual `inpSA`). Output is `((sdpa_out * sigmoid(gate)) @ attn_output.weight)`. | Important — must feed normed `attn_inp` into gate projection. |
| **M6** | `blk.X.attn_gate.weight` listed as `Q8_0`; `ffn_down` as `Q6_K` | **Mixed per-layer quant types (Unsloth Dynamic `UD-Q6_K_XL`):** `attn_gate` is 36× `Q6_K`, 12× `Q8_0`, 4× `Q5_K` (blocks 28–31); `attn_q/k/v` are 48× `Q8_0` + 4× `Q6_K` (blocks 8–11); `attn_output` and `ffn_down` are 24× `Q6_K` + 28× `Q8_0`; `ffn_gate` and `ffn_up` are 24× `Q8_0` + 28× `Q6_K`. | Important — loader must dispatch quant type per tensor, not assume fixed type per role. All 4 types (`Q8_0`, `Q6_K`, `Q5_K`, `F32`) are already in `rattlenode`. |

---

## B. Tokenizer & Chat Template Mismatches (Important for M2)

| # | Build Prompt | Ground Truth (GGUF + `llama-vocab.cpp`) | Impact |
|---|---|---|---|
| **T1** | `inkling2` pre-tokenizer regex | In `llama-vocab.cpp`, `tokenizer.ggml.pre == "inkling2"` sets `pre_type = LLAMA_VOCAB_PRE_TYPE_GPT4O`, `clean_spaces = false`, and **`ignore_merges = true`**. GGUF metadata sets `add_bos_token = True`, `bos_token_id = 200000` (`<|begin_of_text|>`), `eos_token_id = 200001` (`<|end_of_text|>`), `eot_token_id = 200008` (`<|eot|>`), `padding_token_id = 200018` (`<|finetune_right_pad|>`), plus `200007` (`<|eom|>`), `200022` (`<|start|>`), `200023` (`<|message|>`). | Important — `ignore_merges = true` changes BPE behavior for whole-token matches. Verify against `llama-tokenize` on 1,000 test strings in M2. |
| **T2** | Chat format `<|start|>{role}<|message|>{content}<|eot|>` | The GGUF `tokenizer.chat_template` (17,034 chars) uses explicit recipients for assistant turns (`<|start|>assistant to=user<|message|>...<|eot|>`, `<|start|>assistant to=self<|message|>...<|eom|>`, `<|start|>assistant to=commentary<|message|>...<|eom|>`, `<|start|>assistant to={tool_name}<|message|>{atem}<|eom|>`), escapes `<|` → `< |`, `<image>` → `< image>`, `<video>` → `< video>` in user/tool strings, and ends `add_generation_prompt` with bare `<|start|>assistant`. | Important — exact template parity required for reasoning & ATEM tool calls. |
| **T3** | The engine's first version of the chat format (2026-12-21) | The template also ends the system turn with the list of valid recipients, describes tools at length (metadata, schemas, examples, constraints) with Python's JSON spacing and `"additionalProperties": false`, takes only the first system message into the system turn, turns "Reasoning effort" into "Reasoning strength", and keeps all earlier reasoning. | Fixed. `tools/check_chat_muse_glimmer.py`: 3,000 random conversations, 0 differ. The template adds today's date where its runtime offers `strftime_now`; the engine leaves it out, which the template allows and which keeps remembered chats valid across midnight. |

---

## C. File Sizes, Memory Placement & Hardware Notes (Important for M3)

| # | Build Prompt | Ground Truth (Probed) | Impact |
|---|---|---|---|
| **H1** | File sizes: `24.43 GiB` / `1.81 GiB` / `3.63 GiB` | Exact file sizes: `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` = **24.4430 GiB** (26,245,435,936 B; 24.4307 GiB tensor data + 12.5 MiB header); `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` = **1.7546 GiB** (1,883,987,232 B); `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` = **3.5882 GiB** (3,852,786,720 B). | Minor — informational. |
| **H2** | Block split estimates: `0–14 (~7.0 GiB)`, `15–38 (~11.3 GiB)`, `39–51 (~6.1 GiB)` | Exact tensor byte totals: **Blocks 0–14 = 6.16 GiB**, **Blocks 15–38 = 9.83 GiB**, **Blocks 39–51 = 6.08 GiB**, plus `token_embd.weight` = **1.33 GiB** (`1362.69 MiB`) and `output.weight` = **1.03 GiB** (`1052.08 MiB`). Per-block weight size varies from `382.31 MiB` to `490.45 MiB`. | Positive — ~0.84 GiB more VRAM headroom on GPU 0 and ~1.47 GiB more on GPU 1 than estimated, allowing `output.weight` (1.03 GiB) or 1–2 extra blocks on GPU 1! |
| **H3** | Storage speed | **Settled 2026-12-22:** the file in use is on the NVMe drive. On 2026-12-21 the blobs were on `/mnt/Stuff/Models/hub/blobs/` (SATA SSD, ~567 MB/s) rather than `/mnt/Models/hub` (NVMe, ~6.7 GB/s). Cold load from SATA will take ~45 s vs ~4–5 s if moved to NVMe. | Informational — consider NVMe move later if load time matters. |
| **H4** | GPU availability during M0 | At M0 probe time, another host process occupied 7,210 MiB on GPU 0 (630 MiB free) and 11,473 MiB on GPU 1 (715 MiB free). RAM has 46 GiB available. M0 reference runs on CPU only. | Operational — verify GPUs are free before M3/M4 runs. |

---

## D. Optional Speculative Draft (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) Notes

Probed header confirms `general.architecture = "dflash"`, 81 tensors, 5 non-causal (`attention.causal = False`) sliding-window (`2048`) blocks, `target_layers = [2, 14, 26, 38, 50]`, `block_size = 16`, `head_count = 32`, `head_count_kv = 8`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`, `mask_token_id = 201818`. Because `selector_hidden.weight`, `selector_predecessor.weight`, and `selector_successor.weight` are present, this is **`VARIANT_DFLASH2`** (using `Q4_K`, `BF16`, and `F32` tensors). All three quant types are already supported in `rattlenode`.

---

## E. Reference Verification Results (M0)

Because `Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` is 24.44 GiB quantized (~100 GiB in FP32), `tools/reference/muse_glimmer_ref.py` implements a **streaming layer-by-layer FP32 PyTorch reference** directly over the dequantized GGUF weights (matching `tools/reference/nemochonk_golden.py` and `qwen4_golden.py`).

Verified on `"The capital of Italy is"` (tokenized by `llama-tokenize` to `[200000, 954, 7963, 323, 26049, 373]`):
- **`tools/reference/muse_glimmer_ref.py --smoke`** (capped at `32G`, 8 threads, 86.9 s total): all 52 layers finite (`blk.00` norm `48.0544`, `blk.25` norm `265.9013`, `blk.51` norm `605.8829`); top-1 next token is `id=30827 ('ĠRome')` at logit `17.64167` (next `id=33241 ('Ġ________')` at `14.86277`, softcapped at `20.0`).
- **`/mnt/Stuff/llama.cpp/build/bin/llama-completion`** (CPU-only `CUDA_VISIBLE_DEVICES="" -ngl 0 -t 8 -c 256 -n 4 --temp 0`, capped at `32G`): outputs `The capital of Italy is Rome. The capital` (exact top-1 agreement).


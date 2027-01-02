# Every feature of inference engines

What the engines of others can do, and where Rattlesnake stands. As of 2026-12-28. This is the list that further work follows.

It comes from reading the descriptions of the 36 engines named in the tables. None of them was tried, and an engine without a name in a row can still have the feature. The state of Rattlesnake comes from its own code and checks.

The rule stays: a field works and has a check, or it is refused with a clear message. None is ignored silently. Since 2026-12-24 a field that the server doesn't know is refused too.

| State | Features | Meaning |
|---|---|---|
| Works | 174 | Here |
| Partly | 20 | A part is here, the note says which |
| Missing | 105 | Could be built |
| Dropped | 6 | The owner decided against models that guess ahead on 2026-12-22, and asked for them on 2026-12-24. Qwen4's and Muse Glimmer's own are built (7.8, 7.9). 7.7, 7.10 and 7.11 weren't judged again. 4.7, 6.5 and 6.14 were measured and gain almost nothing |
| Doesn't fit | 17 | Needs other hardware, several computers or another system than the specification names |

## Order of work
A proposal. "Partly" and "Missing" features have the number of their group in the tables.

| Group | What | Partly or missing | State | Why there |
|---|---|---|---|---|
| 1 | Fixed answer shapes | 2 | Done, but for some schema limits and grammar kinds | Many programs ask for JSON, and the grammar part for it existed |
| 2 | Small request settings | 10 | Done, but for a few | Each is small, and most need no new math |
| 3 | Chats on disk | 3 | Done, but for some | Chats survive a restart since 2026-12-23. The rest is about sharing and choosing files |
| 4 | Loading and switching models | 9 | Changing models, downloads, the plan and the automatic context are done. Placing single tensors and several loaded models are among what is missing | Three models, and changing between them needed a restart |
| 5 | Several requests at once | 11 | Not begun | The largest change to the engine. Helps only when several programs ask at once |
| 6 | Pictures, sound and embeddings | 13 | Pictures work with all three models, video frames with Qwen4 and Muse Glimmer. Vectors and reranking work with further models. Sound and making pictures are not begun | A new part for each model |
| 7 | More models and formats | 23 | 13 more weight formats are read, and chat templates from files. The rest is not begun | One at a time, each with the full accuracy checks |
| 8 | Watching and running it | 9 | Partly: the live page, logs, crash reports and numbers | Useful once other people or computers use it |
| 9 | Apps and tools | 12 | Partly: the page in the browser, the settings file, the guided first start, and the commands for daily use | Not part of the engine itself. Other programs already do much of it |
| 10 | Adapters | 8 | Partly, on a branch | LoRA and directions work with seven published adapters for these models (`docs/BENCHMARKS.md`) |
| 11 | Speed trials | 23 | Three were measured and dropped | Beside the rest. Each stays only if it measures faster |

`PROMPT.md` leaves out several of these today (several answers written at once, formats other than GGUF, access from other computers). Several requests at once are planned. The others need the owner's yes before they are built.


## 1. Models it can run
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 1.1 | Text models with experts (MoE) | llama.cpp, Strata, Basalt, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KTransformers, MLX-LM | Works |  | Qwen4 and NemoChonk |
| 1.2 | Dense text models | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama, MLX-LM | Works |  | Muse Glimmer |
| 1.3 | Models with recurrent layers (Mamba, linear attention, gated delta) | llama.cpp, vLLM, SGLang, MLX-LM, Frink, mistral.rs | Works |  | In Qwen4 and NemoChonk |
| 1.4 | Sliding-window attention | llama.cpp, vLLM, SGLang, ExLlamaV3, Frink | Works |  | Muse Glimmer |
| 1.5 | Many other model families | llama.cpp, vLLM, SGLang, TensorRT-LLM, MLX-LM, Frink | Missing | 7 | llama.cpp and vLLM list about 200 each. Here each one is added by hand with the full accuracy checks |
| 1.6 | Latent attention (MLA: DeepSeek, Kimi) | llama.cpp, vLLM, SGLang, KTransformers, ik_llama.cpp, Frink | Missing | 7 |  |
| 1.7 | Sparse attention for very long texts (DSA, QSA) | llama.cpp, vLLM, SGLang | Missing | 7 |  |
| 1.8 | N-gram memory tables read from RAM or disk (Engram) | vLLM, SGLang, AirLLM, llama.cpp | Missing | 7 | Planned for version 2 with DeepSeek-V4.1-Flash |
| 1.9 | Models larger than RAM, with experts from the SSD | llama.cpp, Strata, KTransformers, FastLLM, AirLLM | Missing | 7 | Planned for version 2 |
| 1.10 | Encoder-decoder models | vLLM, CTranslate2 | Missing | 7 |  |
| 1.11 | Text diffusion models | llama.cpp, mistral.rs | Missing | 7 |  |
| 1.12 | Models that repeat the same layers | Infernix, Frink | Missing | 7 |  |
| 1.13 | 1-bit and ternary models | llama.cpp, Frink, ik_llama.cpp | Missing | 7 |  |
| 1.14 | Embedding models | llama.cpp, vLLM, SGLang, Ollama, LM Studio, Frink | Works |  | Qwen3-Embedding-0.6B, with `--embeddings FILE` |
| 1.15 | Reranking, scoring and classifying models | llama.cpp, vLLM, SGLang, Frink | Partly | 6 | Reranking with Qwen3-Reranker-0.6B (`--rerank FILE`). No scoring or classifying models |
| 1.16 | Reward models | vLLM, SGLang | Missing | 6 |  |
| 1.17 | Fallback to the Transformers library for unknown models | vLLM, SGLang | Doesn't fit |  | Needs Python inside the engine |
| 1.18 | Models as plug-ins | vLLM, MLX-LM | Missing | 7 |  |

## 2. Files and number formats
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 2.1 | GGUF | llama.cpp, Strata, KoboldCpp, Ollama, LM Studio, ExLlamaV3, Frink, mistral.rs | Works |  |  |
| 2.2 | A GGUF in several parts | llama.cpp, Strata, KoboldCpp, Ollama | Works |  |  |
| 2.3 | Parts of one model on several drives | llama.cpp | Missing | 4 |  |
| 2.4 | Safetensors from Hugging Face | vLLM, SGLang, TensorRT-LLM, MLX-LM, Frink, mistral.rs | Missing | 7 | "GGUF only" is a rule of the project today |
| 2.5 | EXL3 | ExLlamaV3, FastLLM | Missing | 7 |  |
| 2.6 | MLX files | MLX-LM, oMLX, LM Studio | Doesn't fit |  | For Apple computers |
| 2.7 | ONNX and OpenVINO files | ONNX GenAI, OpenVINO GenAI | Missing | 7 |  |
| 2.8 | Model and program in one file | llamafile | Missing | 7 |  |
| 2.9 | F32, F16, BF16 | llama.cpp, vLLM, SGLang, TensorRT-LLM | Works |  |  |
| 2.10 | Q8_0, Q6_K, Q5_K, Q4_K | llama.cpp, Strata, KoboldCpp, Ollama, Frink | Works |  |  |
| 2.11 | IQ4_NL, IQ4_XS, MXFP4, NVFP4 | llama.cpp, Frink; NVFP4 also vLLM, SGLang, TensorRT-LLM | Works |  | NVFP4 since 2026-12-28, for matrices of at least 512 columns, with the scale of each matrix (`docs/FORMATS.md`) |
| 2.12 | Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1 | llama.cpp, KoboldCpp, Ollama, Frink | Works |  | On the processor and the cards (`docs/FORMATS.md`) |
| 2.13 | IQ1 to IQ3 | llama.cpp, Frink | Works |  | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, on the processor and the cards |
| 2.14 | Ternary formats (TQ1_0, TQ2_0, PTQ1_0) | llama.cpp, Frink | Missing | 7 |  |
| 2.15 | FP8, MXFP8 | vLLM, SGLang, TensorRT-LLM | Missing | 7 | A file with them is refused with the name of the format |
| 2.16 | GPTQ, AWQ, bitsandbytes, compressed-tensors | vLLM, SGLang, TensorRT-LLM | Missing | 7 |  |
| 2.17 | Trellis formats | ik_llama.cpp, FastLLM | Missing | 7 |  |
| 2.18 | Changing the number format while loading | vLLM, mistral.rs, Infernix | Missing | 7 |  |
| 2.19 | Repacking weights for the processor | llama.cpp, ik_llama.cpp, Frink | Missing | 11 |  |
| 2.20 | Changing the file's settings at start (`--override-kv`) | llama.cpp | Missing | 4 |  |
| 2.21 | Checking weights for broken numbers (`--check-tensors`) | llama.cpp | Works |  | `rattlenode check MODEL.gguf` reads all weights and looks for NaN and infinity |

## 3. Getting and loading models
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 3.1 | Loading with several threads in one pass | Strata, Basalt, llama.cpp | Works |  |  |
| 3.2 | Loading straight from the drive past Linux's cache (direct I/O) | llama.cpp | Missing | 11 |  |
| 3.3 | Weights mapped into memory (`mmap`) | llama.cpp, KoboldCpp, Ollama, Frink | Missing | 4 | Weights are read into RAM. Mapping would only help restarts |
| 3.4 | Locking memory so that it never swaps | llama.cpp, KoboldCpp, Ollama | Works |  |  |
| 3.5 | A warm-up pass at start | llama.cpp, vLLM, SGLang | Works |  | `--no-warmup` leaves it out |
| 3.6 | Download by name from Hugging Face or a URL | llama.cpp, Ollama, LM Studio, vLLM, Strata, LocalAI | Works |  | `rattlenode pull MODEL`, or `pull PROJECT WORD`. Only this command or a yes loads something, with `curl`. The server itself opens no connection to outside |
| 3.7 | Downloads that continue, with a checksum | Strata, Ollama, LM Studio | Works |  | `pull` goes on where it stopped, and compares SHA-256 |
| 3.8 | Local list of models, with deleting | llama.cpp, Ollama, LM Studio | Partly | 4 | `rattlenode list` shows the models on this computer, `GET /models` those of the server. No deleting |
| 3.9 | Loading from cloud storage (S3 and others) | vLLM, SGLang | Doesn't fit |  | For data centers |
| 3.10 | Loading from another machine's cards | vLLM, SGLang | Doesn't fit |  | For data centers |
| 3.11 | Weights that stay on the card between restarts | vLLM | Missing | 4 |  |
| 3.12 | Snapshots of the whole process for fast starts | vLLM, TensorRT-LLM | Missing | 4 |  |
| 3.13 | Placement on cards and RAM without settings | llama.cpp, Strata, Basalt, FastLLM | Works |  | The planner |
| 3.14 | Showing the placement without loading | llama.cpp, Strata, Basalt | Works |  | `--show-plan` |
| 3.15 | Context length chosen from the free memory | llama.cpp, Strata, Basalt, Infernix | Works |  | `--ctx-size auto` |

## 4. Models larger than the cards
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 4.1 | Busy experts on the cards, the rest in RAM | llama.cpp, Strata, Basalt, KTransformers, ik_llama.cpp | Works |  |  |
| 4.2 | Experts that move as use changes | llama.cpp, Strata, Basalt, KTransformers | Works |  |  |
| 4.3 | Expert copies that overlap with computing | Strata, Basalt | Works |  |  |
| 4.4 | The processor computes experts that aren't on a card | llama.cpp, Strata, Basalt, KTransformers | Works |  |  |
| 4.5 | Whole blocks on the processor | llama.cpp, KoboldCpp, Ollama, LM Studio | Works |  | Muse Glimmer's `UD-Q6_K_XL` file. `UD-Q4_K_XL` fits on the cards |
| 4.6 | The user chooses the place of each layer or tensor | llama.cpp, KoboldCpp, LM Studio | Partly | 4 | `--first-blocks N` says how many blocks the first of two cards has. Not single tensors |
| 4.7 | A saved profile of the busy experts for the next start | Strata, Basalt | Dropped |  | Measured on 2026-12-24: the first answer after a start is at most a tenth slower than later ones, and 0.1 s later |
| 4.8 | Expert prefetch from a guess of the next layer | Strata, KTransformers | Missing | 11 |  |
| 4.9 | A limit on the RAM it takes | Strata, Basalt | Works |  | `--ram-gib` |
| 4.10 | Earlier tokens' keys and values partly in RAM | Strata, SGLang | Missing | 11 |  |
| 4.11 | Memory for the context that grows when needed | Strata, Basalt, vLLM | Partly | 4 | On the 3060 Ti with Qwen4 and NemoChonk, whose experts have it until then. The P100 and Muse Glimmer reserve the whole context |
| 4.12 | Giving card memory back while running | Strata, Basalt | Works |  | With `--models`, by unloading the model |
| 4.13 | Sleep when idle, and wake on a request | llama.cpp, vLLM, Ollama | Works |  | With `--models` or `serve`, and `--unload-after` |
| 4.14 | Large token tables read from the drive row by row | llama.cpp | Works |  |  |
| 4.15 | Layers streamed one at a time through a small card | AirLLM | Missing | 11 | Very slow |
| 4.16 | Only the active neurons on the card | PowerInfer | Doesn't fit |  | Needs models with ReLU |
| 4.17 | Fast cores chosen, threads pinned | llama.cpp, Strata, KTransformers | Works |  | `--cores` |
| 4.18 | Several processors (NUMA) | llama.cpp, KTransformers, vLLM | Doesn't fit |  | This computer has one |
| 4.19 | Huge memory pages | Strata, KTransformers | Works |  | For weights that stay in RAM |

## 5. Remembered text (KV cache)
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 5.1 | Reuse of the same start of a prompt | llama.cpp, Strata, Basalt, vLLM, SGLang, TensorRT-LLM, ExLlamaV3 | Works |  | `--cache-gib` |
| 5.2 | Several chats kept in RAM | llama.cpp, Strata, Basalt, KoboldCpp, oMLX | Works |  |  |
| 5.3 | Return points for recurrent models | llama.cpp, Strata, SGLang | Works |  | At the end of each prompt, about every 8,192 tokens, and where a prompt parts from an earlier one after 1,024 shared tokens or more |
| 5.4 | The oldest chat goes first when room is short | llama.cpp, vLLM, SGLang | Works |  |  |
| 5.5 | Other orders of removal (by use, by priority) | SGLang, TensorRT-LLM, LMCache | Partly | 3 | By use: `--cache-order fewest`. No priorities |
| 5.6 | The user marks what to keep (`cache_control`) | vLLM, SGLang, Dynamo | Works |  | Also `prompt_cache_retention` |
| 5.7 | A separate cache for each client (`cache_salt`) | vLLM, SGLang, TensorRT-LLM | Works |  |  |
| 5.8 | Chats on disk, that survive a restart | llama.cpp, ExLlamaV3, Basalt, KTransformers, oMLX, LMCache | Works |  | `--cache-disk`, `--cache-disk-gib`, only on the cards. `tools/check_disk.py` passes with all three models |
| 5.9 | Saving, loading and deleting a chat by request | llama.cpp | Works |  | `--save-chats`, `/slots/0?action=save`, `restore` and `erase`, `GET` and `DELETE /chats` |
| 5.10 | Emptying the cache by request | vLLM, SGLang | Works |  | `/slots/0?action=erase`, `/reset_prefix_cache` |
| 5.11 | A prompt saved as a file for later (`--prompt-cache`) | llama.cpp, MLX-LM | Works |  | With `-p` or `-f` |
| 5.12 | Encrypted chats on disk | Basalt | Missing | 3 |  |
| 5.13 | Parts in the middle of a prompt reused | llama.cpp, LMCache | Missing | 11 | Can't be exact with recurrent layers |
| 5.14 | Dropping the oldest text when the context is full | llama.cpp, KoboldCpp, MLX-LM | Missing | 3 | The answer ends today |
| 5.15 | Keys and values as 16-bit or 8-bit numbers | llama.cpp, Strata, Basalt, vLLM, ExLlamaV3, KoboldCpp | Works |  | `f16`, `q8_0` |
| 5.16 | Keys and values as 4-bit, FP8 or NVFP4 numbers | llama.cpp, Strata, ExLlamaV3, TensorRT-LLM, Infernix | Missing | 11 |  |
| 5.17 | Lossless packing of keys and values | Infernix | Missing | 11 |  |
| 5.18 | Keys and values in different formats | llama.cpp, Frink, Infernix | Works |  |  |
| 5.19 | Windowed layers that only keep their window | llama.cpp, vLLM, SGLang | Works |  |  |
| 5.20 | Cache shared by several computers | LMCache, vLLM, SGLang, Dynamo | Doesn't fit |  |  |
| 5.21 | Memory in pages shared by several texts | vLLM, SGLang, TensorRT-LLM, oMLX | Missing | 5 |  |

## 6. Speed of reading and writing
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 6.1 | Long prompts in parts | llama.cpp, vLLM, SGLang, TensorRT-LLM | Works |  | `--batch-size` |
| 6.2 | Reading that stops when the client leaves | llama.cpp, vLLM, SGLang | Works |  |  |
| 6.3 | Integer Tensor Cores | Strata, Basalt, Frink | Works |  | While reading, on the 3060 Ti: Q8_0 and Q4_K matrices, and experts in MXFP4, Q4_K and Q5_K. NVFP4 matrices and Q6_K experts use them with FP16 numbers. Experts in IQ4_XS use FP32 |
| 6.4 | Attention without a stored table of scores | llama.cpp, vLLM, SGLang, ExLlamaV3 | Works |  |  |
| 6.5 | Recorded command lists for the card (CUDA graphs) | llama.cpp, vLLM, SGLang, TensorRT-LLM, NInfer | Dropped |  | Built for Qwen4 and measured on 2026-12-27: no gain (`docs/SPEEDUPS.md`, 62) |
| 6.6 | Next step prepared while the card works | vLLM, SGLang, TensorRT-LLM | Partly | 11 | Copies overlap, but not the scheduling |
| 6.7 | Both cards work at once on a long prompt | llama.cpp, Strata, vLLM | Works |  |  |
| 6.8 | Drawing the next token on the card | llama.cpp, vLLM, SGLang | Missing | 11 |  |
| 6.9 | Direct copies between the cards | llama.cpp, vLLM, TensorRT-LLM | Missing | 11 | May not be possible with this pair of cards |
| 6.10 | AVX2 on the processor | llama.cpp, KTransformers, ik_llama.cpp, Frink | Works |  |  |
| 6.11 | AVX-512 and AMX | llama.cpp, KTransformers, ik_llama.cpp | Doesn't fit |  | This processor has neither |
| 6.12 | AVX-VNNI on the processor | llama.cpp, KTransformers | Missing | 11 | This processor has it |
| 6.13 | Approximate attention that skips parts of a prompt | TensorRT-LLM, vLLM | Missing | 11 | Changes answers |
| 6.14 | Remembered token numbers of earlier text | vLLM, Dynamo | Dropped |  | Measured on 2026-12-24: 87,135 tokens are made in 0.03 s |
| 6.15 | Kernels compiled or tuned at start | vLLM, TensorRT-LLM, Infernix | Missing | 11 |  |

## 7. Guessing tokens ahead
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 7.1 | Guesses from earlier text (n-gram) | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Basalt | Works |  | `--draft ngram`, on in the run script of Muse Glimmer if its `dflash` file is missing. Looks in the whole text since 2026-12-25 |
| 7.2 | Guess length that adapts | llama.cpp, Strata, Infernix, Basalt | Works |  |  |
| 7.3 | Guesses from other requests and from saved files | llama.cpp, vLLM | Missing | 11 |  |
| 7.4 | Guesses while a grammar limits the answer | llama.cpp, vLLM, Frink | Works |  | `tools/check_shapes.py` also with `--draft model` |
| 7.5 | Guesses that keep the same odds when drawing at random | llama.cpp, vLLM, SGLang, Strata | Works |  | A guess counts only if it is what would be drawn |
| 7.6 | Counts of guesses that were right | llama.cpp, vLLM, SGLang, Basalt | Works |  | In `/metrics` |
| 7.7 | A small second model | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, LM Studio | Dropped |  |  |
| 7.8 | The model's own guessing layer (MTP) | llama.cpp, Strata, Basalt, vLLM, SGLang, KTransformers, ik_llama.cpp | Partly |  | Qwen4's, `--draft model`, on in its run script. NemoChonk's would gain nothing |
| 7.9 | Trained guessing models (EAGLE, DFlash, DSpark, Medusa) | llama.cpp, Strata, Basalt, vLLM, SGLang, TensorRT-LLM, Infernix | Partly |  | Muse Glimmer's `dflash` file, `--draft model`, on in its run script |
| 7.10 | Guesses as a tree | vLLM, SGLang, TensorRT-LLM | Dropped |  |  |
| 7.11 | Training a guessing model | vLLM, SGLang | Dropped |  |  |
| 7.12 | Accepting guesses that are only nearly right | vLLM, SGLang | Missing | 11 | Changes answers |

## 8. Choosing the next token
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 8.1 | `temperature`, `top_k`, `top_p`, `min_p`, `seed` | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama | Works |  |  |
| 8.2 | Repetition, presence and frequency penalties | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama | Works |  |  |
| 8.3 | How far back the penalty looks (`repeat_last_n`) | llama.cpp, KoboldCpp, Ollama, ExLlamaV3 | Works |  |  |
| 8.4 | `logit_bias` | llama.cpp, vLLM, SGLang, KoboldCpp, ExLlamaV3 | Works |  |  |
| 8.5 | The model's own recommended settings | llama.cpp, vLLM, MLX-LM, Ollama | Works |  | From the GGUF |
| 8.6 | Typical sampling (`typical_p`) | llama.cpp, KoboldCpp, ExLlamaV3, Aphrodite | Works |  |  |
| 8.7 | `top_n_sigma` | llama.cpp, KoboldCpp | Works |  |  |
| 8.8 | `top_a` | KoboldCpp, Aphrodite | Missing | 2 |  |
| 8.9 | Tail-free sampling | KoboldCpp, Aphrodite | Missing | 2 |  |
| 8.10 | XTC | llama.cpp, KoboldCpp, ExLlamaV3, Aphrodite | Works |  |  |
| 8.11 | DRY (against repeated phrases) | llama.cpp, KoboldCpp, ExLlamaV3, Aphrodite | Works |  |  |
| 8.12 | Adaptive-p | llama.cpp, ExLlamaV3, KoboldCpp | Works |  |  |
| 8.13 | Changing temperature (`dynatemp`) | llama.cpp, KoboldCpp, ExLlamaV3, Aphrodite | Works |  |  |
| 8.14 | Smoothing curves | KoboldCpp, ExLlamaV3, Aphrodite | Missing | 2 |  |
| 8.15 | Mirostat 1 and 2 | llama.cpp, KoboldCpp, Ollama, Aphrodite | Works |  |  |
| 8.16 | Epsilon and eta cutoffs | Aphrodite | Missing | 2 |  |
| 8.17 | Order of the samplers | llama.cpp, KoboldCpp, ExLlamaV3 | Works |  | `samplers` |
| 8.18 | At least N tokens (`min_tokens`) | vLLM, SGLang, TensorRT-LLM, ExLlamaV3 | Works |  |  |
| 8.19 | Going on after the end token (`ignore_eos`) | llama.cpp, vLLM, SGLang | Works |  |  |
| 8.20 | Stop texts | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama | Works |  |  |
| 8.21 | Stop at token numbers | vLLM, SGLang, TensorRT-LLM | Works |  | `stop_token_ids` |
| 8.22 | Stop text left in the answer | vLLM, SGLang, TensorRT-LLM | Works |  | `include_stop_str_in_output` |
| 8.23 | Banned words and tokens | vLLM, TensorRT-LLM, ExLlamaV3, KoboldCpp | Works |  | `bad_words`, `banned_tokens` |
| 8.24 | Only listed tokens allowed | vLLM, ExLlamaV3 | Works |  | `allowed_token_ids` |
| 8.25 | Other settings for thoughts than for the answer | Basalt, vLLM | Works |  | `thinking_sampling` |
| 8.26 | Guidance with a second prompt (CFG) | KoboldCpp, TextGen | Missing | 11 | Twice the work |
| 8.27 | Repairing a token cut in two at the end of a prompt | ExLlamaV3 | Works |  | `token_healing` |
| 8.28 | Stopping an answer that repeats itself | vLLM, Basalt, ExLlamaV3 | Works |  | `repetition_detection` |
| 8.29 | Own code that changes the odds | vLLM, SGLang, TensorRT-LLM, MLX-LM | Missing | 11 |  |
| 8.30 | Named sets of settings | Ollama, LM Studio, TextGen, LocalAI | Partly | 9 | Sets with a name in the file of `--models` |
| 8.31 | Watermarks | vLLM, SGLang, TensorRT-LLM, TGI | Missing | 11 |  |
| 8.32 | Best of several answers (`best_of`) | vLLM, llama.cpp | Works |  | `best_of`, not as a stream |
| 8.33 | Beam search | vLLM, TensorRT-LLM, CTranslate2 | Missing | 5 |  |
| 8.34 | Same input, same answer | llama.cpp, Strata, Basalt, vLLM | Partly | 2 | The same seed gives the same text, but the CPU and the cards round differently, so it depends on where the experts lie |

## 9. What comes back with an answer
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 9.1 | Odds of written tokens (`logprobs`) | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp | Works |  |  |
| 9.2 | Odds of thoughts | vLLM, SGLang | Works |  | `thinking_logprobs` |
| 9.3 | Odds after the settings changed them | llama.cpp | Works |  | `post_sampling_probs` |
| 9.4 | Odds of the prompt's tokens | vLLM, SGLang, TensorRT-LLM | Works |  | `prompt_logprobs` |
| 9.5 | Prompt repeated in the answer (`echo`) | vLLM, SGLang, llama.cpp | Works |  |  |
| 9.6 | Token numbers in the answer | llama.cpp, vLLM, SGLang | Works |  | `return_token_ids` |
| 9.7 | Raw scores or inner states | vLLM, SGLang, TensorRT-LLM | Missing | 11 |  |
| 9.8 | Speeds of each request (`timings`) | llama.cpp, Ollama, KoboldCpp, LM Studio | Works |  | `timings_per_token` |
| 9.9 | Token counts, with cached and thought tokens | llama.cpp, vLLM, SGLang | Works |  |  |
| 9.10 | Progress while a prompt is read | llama.cpp, LM Studio | Works |  | `return_progress` |
| 9.11 | Request number in a header | vLLM, SGLang | Works |  | `X-Request-Id` |
| 9.12 | Answers in a stream | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama, LM Studio | Works |  |  |
| 9.13 | A broken stream that can be joined again | llama.cpp, Frink | Partly | 2 | Background answers of the Responses form, with `starting_after`. The page uses it when it is reloaded |
| 9.14 | Choosing which fields come back | llama.cpp | Works |  | `response_fields`, not for a stream |

## 10. Fixed answer shapes
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 10.1 | Tool arguments that follow a schema | llama.cpp, vLLM, SGLang, ExLlamaV3, Basalt | Works |  | `strict: true` |
| 10.2 | Any answer as JSON (`json_object`) | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Ollama, LM Studio | Works |  | `response_format`, `guided_json_object` |
| 10.3 | Any answer by a JSON schema | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Ollama, LM Studio | Works |  | `response_format`, `json_schema`, `guided_json`, `--json-schema` |
| 10.4 | All schema limits (`minLength`, `pattern`, `minItems` and others) | llama.cpp, vLLM, SGLang | Partly | 1 | `minLength`, `maxLength`, `pattern`, `format` (date, time, uuid, email), number limits and item counts hold. Refused: `not`, `if`, `dependencies`, `multipleOf`, `uniqueItems`, `contains`, `patternProperties`, `propertyNames` |
| 10.5 | An answer from a list of choices | vLLM, SGLang, Infernix | Works |  | `guided_choice` |
| 10.6 | Regular expressions | vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Infernix | Works |  | `guided_regex` |
| 10.7 | Own grammars (GBNF, EBNF, Lark) | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Frink | Partly | 1 | GBNF (`grammar`, `guided_grammar`, `--grammar`). No Lark or EBNF of other engines |
| 10.8 | Free text with fixed parts inside (structural tags) | vLLM, SGLang, TensorRT-LLM | Works |  | `structural_tag`, with `triggers`; `at_least_one` and `stop_after_first` are refused |
| 10.9 | The shape only counts after the thoughts | llama.cpp, vLLM, SGLang | Works |  | For tools and fixed shapes |

## 11. Tools and thoughts
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 11.1 | Tool calls in OpenAI's and Anthropic's form | llama.cpp, vLLM, SGLang, Basalt, LM Studio | Works |  |  |
| 11.2 | Must call, may call, named tool, no tool | llama.cpp, vLLM, SGLang | Works |  |  |
| 11.3 | Several calls at once | llama.cpp, vLLM, SGLang | Works |  |  |
| 11.4 | Arguments in a stream | llama.cpp, vLLM, SGLang | Works |  |  |
| 11.5 | Repairing broken calls | Infernix, Ollama | Partly | 2 | Calls of tools without `strict` are held so that they can be read (all three models). Nothing is repaired afterwards |
| 11.6 | Tools loaded only when needed | Infernix, vLLM | Missing | 2 |  |
| 11.7 | Thoughts apart from the answer | llama.cpp, vLLM, SGLang, Ollama, LM Studio | Works |  |  |
| 11.8 | Thought levels | llama.cpp, vLLM, SGLang, Ollama | Works |  |  |
| 11.9 | Limit on thoughts | llama.cpp, vLLM, SGLang, Basalt | Works |  |  |
| 11.10 | A closing sentence when the limit is reached | llama.cpp, vLLM | Works |  | `--think-end`, with a limit of 128 tokens or more. Without a limit, thoughts leave a quarter of `max_tokens` for the answer, 8,000 at most (`--answer-room`). Thoughts that repeat the same up to 256 tokens five times or more also end |
| 11.11 | "Answer now" for a running request | llama.cpp, Basalt | Works |  | `POST /v1/chat/completions/control` |
| 11.12 | Choice to keep earlier thoughts in the chat | llama.cpp, vLLM, SGLang, Basalt | Works |  | `preserve_thinking` |
| 11.13 | Tools that the server runs itself (web search, code, files) | vLLM, LocalAI, llama.cpp, mistral.rs | Missing | 9 |  |
| 11.14 | Client for MCP tool servers | LM Studio, llama.cpp, LocalAI, oMLX, mistral.rs | Missing | 9 |  |
| 11.15 | The engine as an MCP tool server | Strata | Missing | 9 |  |
| 11.16 | Skills and agent loops | vLLM, LocalAI, Strata | Missing | 9 |  |

## 12. Chat format
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 12.1 | The three models' own formats | llama.cpp, vLLM, SGLang | Works |  | Written by hand and checked against the template |
| 12.2 | Any chat template from the file (Jinja) | llama.cpp, vLLM, SGLang, KoboldCpp, LM Studio | Works |  | `--chat-template own`, for the three model families. Answers and tool calls are still read in the family's form |
| 12.3 | Own template file and settings for it | llama.cpp, vLLM, SGLang | Works |  | `--chat-template FILE`, and `chat_template_kwargs` for further variables |
| 12.4 | Seeing the finished prompt (`/apply-template`) | llama.cpp, vLLM | Works |  |  |
| 12.5 | Going on with a started answer | llama.cpp, vLLM, SGLang | Works |  |  |
| 12.6 | Plain text without the format | llama.cpp, Ollama | Works |  | `--raw`, `/v1/completions` |
| 12.7 | Text between two parts (fill in the middle) | llama.cpp, KoboldCpp, Ollama, LM Studio | Missing | 2 | Only for models trained for it |
| 12.8 | User text can't become control tokens | llama.cpp | Works |  |  |

## 13. Server forms
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 13.1 | OpenAI chat | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Ollama, LM Studio | Works |  |  |
| 13.2 | OpenAI completions | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Ollama, LM Studio | Works |  |  |
| 13.3 | OpenAI Responses | llama.cpp, vLLM, SGLang, Ollama, LM Studio | Works |  | `conversation` and tools that OpenAI runs itself are refused |
| 13.4 | Stored answers (`previous_response_id`, get, delete, cancel, background) | vLLM, SGLang, LM Studio | Works |  | Kept in RAM only (`--keep-answers`) |
| 13.5 | Anthropic messages and token counts | llama.cpp, vLLM, SGLang, Ollama, LM Studio, Basalt | Works |  |  |
| 13.6 | Splitting text into tokens and back | llama.cpp, vLLM, SGLang, ExLlamaV3, KoboldCpp | Works |  |  |
| 13.7 | Ollama's form | Ollama, KoboldCpp, LocalAI | Works |  | `/api/chat`, `generate`, `tags`, `ps`, `show`, `version`. No pulling, making or deleting of models. `/api/embed` works with `--embeddings` |
| 13.8 | KoboldAI's form | KoboldCpp, ExLlamaV3 | Missing | 2 |  |
| 13.9 | Batches in files (`/v1/batches`) | vLLM, LocalAI | Missing | 5 |  |
| 13.10 | Message batches in Anthropic's form | llama.cpp | Missing | 5 |  |
| 13.11 | Facts about the server and model (`/props`) | llama.cpp, Ollama | Works |  |  |
| 13.12 | List of running requests (`/slots`) | llama.cpp | Works |  |  |
| 13.13 | Conversation that stays open (WebSocket, realtime) | vLLM, LocalAI | Missing | 6 |  |
| 13.14 | gRPC | vLLM, SGLang, Dynamo | Missing | 8 |  |
| 13.15 | Prompts as vectors (`prompt_embeds`) | vLLM, SGLang | Missing | 11 |  |
| 13.16 | Machine-readable description of the server (OpenAPI) | vLLM, SGLang, TensorRT-LLM | Works |  | `GET /openapi.json`, compared with the code by `tools/check_openapi.py` |
| 13.17 | Several answers and several prompts | llama.cpp, vLLM, SGLang | Works |  |  |

## 14. Several requests
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 14.1 | Waiting line | llama.cpp, vLLM, SGLang, TensorRT-LLM | Works |  |  |
| 14.2 | Several answers written together (continuous batching) | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, Basalt, oMLX | Missing | 5 |  |
| 14.3 | New prompts read between tokens of other answers | llama.cpp, vLLM, SGLang, TensorRT-LLM | Missing | 5 |  |
| 14.4 | Pausing a request when memory is short | vLLM, SGLang, TensorRT-LLM | Missing | 5 |  |
| 14.5 | Fair turns | Strata, vLLM, SGLang, Basalt | Missing | 5 |  |
| 14.6 | Priorities | vLLM, SGLang, TensorRT-LLM, Infernix | Missing | 5 |  |
| 14.7 | Limit on waiting requests, with a retry time | vLLM, SGLang, TensorRT-LLM, Basalt | Works |  | 32 connections. `Retry-After` comes from how long the last answers took and how many wait |
| 14.8 | Time limit for a request | llama.cpp, vLLM, TensorRT-LLM | Works |  | `t_max_predict_ms`, `max_time` |
| 14.9 | Slot chosen by the nearest earlier prompt | llama.cpp | Works |  | The longest known start is used |
| 14.10 | Short decisions from token odds, before other work | Infernix, llama.cpp, Ollama | Missing | 5 |  |

## 15. Embeddings and scores
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 15.1 | Embeddings (`/v1/embeddings`) | llama.cpp, vLLM, SGLang, Ollama, LM Studio, Frink | Works |  | Also Ollama's `/api/embed`. Text isn't brought to the NFC form |
| 15.2 | Kinds of pooling, scaling, shorter vectors | llama.cpp, vLLM | Partly | 6 | Shorter vectors (`dimensions`), scaled to length 1, and `base64`. No choice of pooling or scaling |
| 15.3 | Reranking (`/v1/rerank`) | llama.cpp, vLLM, SGLang, Frink | Works |  | Also `/rerank` and `/v2/rerank` |
| 15.4 | Scores and classes (`/score`, `/classify`) | vLLM, SGLang, Frink | Missing | 6 |  |
| 15.5 | Sparse and per-token vectors | vLLM | Missing | 6 |  |

## 16. Pictures, sound and video
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 16.1 | Pictures in the prompt | llama.cpp, Strata, Basalt, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Ollama, LM Studio, Frink | Works |  | All three models with `--mmproj`, in every form of request and with `--image` |
| 16.2 | Several picture sizes and limits | llama.cpp, vLLM | Works |  | `--image-max-tokens` for all requests, and a picture's `detail` in OpenAI's forms: `low` gives at most 128 tokens |
| 16.3 | Remembered pictures | vLLM, SGLang, TensorRT-LLM, llama.cpp | Works |  | The rows of the last pictures, up to 256 MB of RAM |
| 16.4 | The picture part on another card or the processor | llama.cpp, Strata | Works |  | `--mmproj-device auto\|cpu\|N` |
| 16.5 | Video in the prompt | llama.cpp, vLLM, SGLang, NInfer | Partly | 6 | Qwen4 and Muse Glimmer, as frames in vLLM's form (`data:video/jpeg;base64,FRAME,FRAME`) with `fps`. No video files, and NemoChonk sees only pictures |
| 16.6 | Sound in the prompt | llama.cpp, vLLM, SGLang, LiteRT-LM | Missing | 6 |  |
| 16.7 | PDF and office files | Basalt, LM Studio, TextGen, Infernix | Missing | 9 |  |
| 16.8 | Speech to text | llama.cpp, vLLM, KoboldCpp, LocalAI, mistral.rs | Missing | 6 |  |
| 16.9 | Text to speech | llama.cpp, KoboldCpp, LocalAI, mistral.rs | Missing | 6 |  |
| 16.10 | Making pictures | KoboldCpp, LocalAI, mistral.rs, FastLLM | Missing | 6 |  |
| 16.11 | Making video | FastLLM, LocalAI | Missing | 6 |  |
| 16.12 | Making music | KoboldCpp, LocalAI | Missing | 6 |  |

## 17. Adapters and changing a model
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 17.1 | LoRA at start | llama.cpp, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, KoboldCpp, Frink | Partly | 10 | `--lora`, on the cards only, routed experts included. Checked on the cards on 2026-12-30 |
| 17.2 | LoRA for each request, several at once | llama.cpp, vLLM, SGLang, TensorRT-LLM | Partly | 10 | `lora` in a request, as in llama.cpp |
| 17.3 | Adding and removing LoRA while running | vLLM, SGLang, ExLlamaV3 | Missing | 10 |  |
| 17.4 | Control vectors | llama.cpp | Partly | 10 | `--steer`, on the cards and on the processor, and `--contrast`, which makes them from two lists of prompts. Checked on the cards on 2026-12-30 |
| 17.5 | Merging a LoRA into a model | llama.cpp, MLX-LM | Missing | 10 |  |
| 17.6 | Fine-tuning | MLX-LM, KTransformers, TextGen, AirLLM | Missing | 10 | Another kind of program |
| 17.7 | New weights while running, for training | vLLM, SGLang | Doesn't fit |  | For training clusters |
| 17.8 | Hooks that read or change inner states | vLLM, SGLang | Partly | 10 | Only directions (`--steer`), no code of the user |
| 17.9 | Switching off refusals | Infernix | Partly | 10 | `--when-refused`: an answer that begins as a refusal is written again without the model's own direction of refusing, which it finds itself (`auto`), or with directions or an adapter of the user, on the cards only. With `auto`, a small network in the program hears it, the same for every model, and the answer goes on from there. With `auto careful`, the model itself says whether it refused, and judges two or three beginnings. Refusals at the start of an answer and, with `auto`, later in it, in six languages. The chat then goes on with what helped. Checked on the cards on 2026-12-30, 2026-12-31 and 2027-01-01 |

## 18. Several models
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 18.1 | Changing the model without a restart | llama.cpp, Ollama, LM Studio, ExLlamaV3, LocalAI, Infernix | Works |  | `--models`, or `serve` without a model |
| 18.2 | Loading and unloading by request | llama.cpp, Ollama, LM Studio, ExLlamaV3 | Works |  | `/models/load`, `/models/unload` |
| 18.3 | Loading when a request names the model | llama.cpp, Ollama, LM Studio, LocalAI | Works |  |  |
| 18.4 | Several models loaded at once | llama.cpp, Ollama, LM Studio, LocalAI | Missing | 4 | Hardly fits: each of the three nearly fills this computer |
| 18.5 | Unloading after idle time | llama.cpp, Ollama, LM Studio | Works |  | `--unload-after` |
| 18.6 | Other names for a model | llama.cpp, vLLM, LocalAI | Works |  | `--alias` |

## 19. Cards and computers
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 19.1 | Two different cards together | llama.cpp, Strata, Basalt, ExLlamaV3 | Works |  |  |
| 19.2 | Both cards on the same layer (tensor parallel) | vLLM, SGLang, TensorRT-LLM, ExLlamaV3, ik_llama.cpp | Missing | 11 | Slow link between these cards |
| 19.3 | Work split over several computers | llama.cpp, vLLM, SGLang, exo, Distributed Llama, Petals | Doesn't fit |  |  |
| 19.4 | Reading and writing on different machines | vLLM, SGLang, TensorRT-LLM, Dynamo | Doesn't fit |  |  |
| 19.5 | Router for many servers | Dynamo, vLLM, SGLang, FastLLM | Doesn't fit |  |  |
| 19.6 | AMD, Intel, Apple and other cards | llama.cpp, vLLM, mistral.rs, Frink | Doesn't fit |  | NVIDIA only by the specification |
| 19.7 | Vulkan and WebGPU | llama.cpp, MLC LLM, Frink | Doesn't fit |  | NVIDIA only by the specification |
| 19.8 | Work without a card | llama.cpp, KoboldCpp, Ollama, Frink | Works |  |  |
| 19.9 | Windows, macOS, phones, browsers | llama.cpp, LM Studio, Ollama, LiteRT-LM, MLC LLM | Doesn't fit |  | Linux on x86-64 only by the specification |
| 19.10 | ARM and RISC-V processors | llama.cpp, KTransformers, Distributed Llama | Doesn't fit |  |  |

## 20. Terminal and apps
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 20.1 | One prompt from the terminal, a file or a pipe | llama.cpp, Ollama, Strata | Works |  |  |
| 20.2 | Chat in the terminal | llama.cpp, Ollama, Strata, Basalt | Works |  | `--chat`, or `rattlenode chat` with a server that runs. With a line editor, commands, answers with their shape, saved chats (`/save`, `/load`), and numbers under each answer |
| 20.3 | Chat page in the browser | llama.cpp, KoboldCpp, Ollama, LM Studio, TextGen, Basalt | Works |  | At `/`: chat, status, statistics, settings, and connecting apps |
| 20.4 | Page with live numbers | llama.cpp, Basalt, oMLX, Infernix | Works |  | At `/`, and `rattlenode top` in the terminal |
| 20.5 | Desktop app | LM Studio, Ollama, KoboldCpp, oMLX | Missing | 9 |  |
| 20.6 | Guided first start | Strata, Ollama, FastLLM | Works |  | `rattlenode` alone shows which models fit this computer. `run` and `serve` offer to load a missing one |
| 20.7 | Check of the computer with advice (`doctor`) | Strata, LocalAI | Works |  | `rattlenode doctor` |
| 20.8 | Set-up of coding programs (Claude Code, Codex and others) | Ollama, Strata, oMLX | Works |  | `rattlenode setup PROGRAM` prints the settings, with the length that the running server allows, and changes no file. It also knows Zed, Unsloth Studio, Open WebUI and Jan. `connect claude-code` writes the settings, and `--undo` takes them back. `--check` tries the server |
| 20.9 | Settings file and environment variables | llama.cpp, vLLM, KoboldCpp, ExLlamaV3 | Works |  | A settings file, `RATTLESNAKE_...` variables, and `config` to show, set and check them |
| 20.10 | Completion of commands in the shell | llama.cpp | Works |  | `rattlenode completion bash\|zsh\|fish` |
| 20.11 | Run as a background service | Ollama, Strata, oMLX | Works |  | `rattlenode service` prints a systemd unit, and installs nothing |
| 20.12 | List of cards | llama.cpp | Works |  | `rattlenode cards` |
| 20.13 | Going back, changing and branching a chat | llama.cpp, LM Studio, TextGen, KoboldCpp | Works |  | The page can try an answer again, branch a chat and delete from it. `/back`, `/retry`, `/save` and `/load` in the terminal |
| 20.14 | Characters and story tools | KoboldCpp, TextGen | Missing | 9 |  |
| 20.15 | Questions about own documents (RAG) | LM Studio, LocalAI, TextGen | Missing | 9 |  |
| 20.16 | Libraries for Python, TypeScript or C | llama.cpp, vLLM, LM Studio, Ollama, mistral.rs | Missing | 9 | OpenAI's and Anthropic's own libraries can talk to it |

## 21. Watching it
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 21.1 | Numbers for Prometheus | llama.cpp, vLLM, SGLang, TensorRT-LLM, Basalt | Works |  |  |
| 21.2 | Health check | llama.cpp, vLLM, SGLang | Works |  | Status 503 if a step of the model takes more than 5 minutes. `rattlenode service` prints a unit with a watchdog, which then starts the server again |
| 21.3 | Speeds in the terminal after an answer | llama.cpp, Strata, Basalt | Works |  | In a chat and in the terminal of a server, which also shows live what it does |
| 21.4 | Card load, heat and power | Basalt, Strata | Works |  | On the page, in `/numbers` and `/metrics`, and in the report of a crash |
| 21.5 | Log levels and log files | llama.cpp, vLLM, SGLang | Works |  | `--log-level`, `--log-file` |
| 21.6 | Log of prompts and answers | llama.cpp, vLLM, TextGen | Works |  | `--log-prompts`, off by default, with times and a limit on its size. `tools/replay.py` sends its requests again |
| 21.7 | Tracing (OpenTelemetry) | vLLM, SGLang, TensorRT-LLM, Dynamo | Missing | 8 |  |
| 21.8 | Timeline of each step for a viewer | Basalt, vLLM, TensorRT-LLM | Works |  | `tools/timeline.sh`, with NVIDIA's `nsys`, for Perfetto |
| 21.9 | Map of busy experts | Strata, Basalt | Works |  | `/experts`, and on the page. Blocks whose experts all lie on a card tell no uses |
| 21.10 | Report when it crashes | vLLM, Basalt | Works |  | `--crash-folder` |

## 22. Safety and running it
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 22.1 | API keys | llama.cpp, vLLM, SGLang, ExLlamaV3, Basalt | Works |  |  |
| 22.2 | Only this computer can connect | llama.cpp, Strata, Basalt, Ollama | Works |  | The default elsewhere, the only choice here |
| 22.3 | Access from other computers | llama.cpp, vLLM, Ollama, LM Studio | Missing | 8 | Refused on purpose today |
| 22.4 | Encryption (TLS) | llama.cpp, vLLM | Missing | 8 |  |
| 22.5 | Web pages from other addresses (CORS) | llama.cpp, vLLM, Ollama, LM Studio | Partly | 8 | Only for the origins named with `--allow-origin`, none by default |
| 22.6 | A socket file in place of a port | llama.cpp, vLLM | Missing | 8 |  |
| 22.7 | Limits on request size and depth | Basalt, Strata | Works |  |  |
| 22.8 | Limits for each client | KoboldCpp, LocalAI | Missing | 8 |  |
| 22.9 | Users, roles and quotas | LocalAI | Doesn't fit |  | For one person's computer |
| 22.10 | Ending cleanly after running answers | vLLM, SGLang, Dynamo | Works |  | `--end-after` |
| 22.11 | Docker image | llama.cpp, vLLM, SGLang, Ollama, LocalAI | Missing | 8 |  |
| 22.12 | Ready-made downloads and updates | llama.cpp, Ollama, LM Studio, KoboldCpp, Strata | Missing | 8 |  |
| 22.13 | Proofs of the code that reads files and requests |  | Works |  | No other engine I read has this |

## 23. Tools for models and tests
| Nr. | Feature | Seen in | Here | Group | Note |
|---|---|---|---|---|---|
| 23.1 | Converting from Hugging Face | llama.cpp, MLX-LM, KTransformers | Missing | 7 |  |
| 23.2 | Making smaller number formats (`quantize`) | llama.cpp, ExLlamaV3, MLX-LM, Frink | Missing | 7 |  |
| 23.3 | Importance matrix | llama.cpp, Frink | Missing | 7 |  |
| 23.4 | Splitting and joining GGUF files | llama.cpp, Frink | Missing | 7 |  |
| 23.5 | Showing what is in a model file | llama.cpp, Ollama, Frink | Works |  | `rattlenode model MODEL.gguf` |
| 23.6 | Perplexity and difference to the full model | llama.cpp, Frink, NInfer, ExLlamaV3 | Partly | 9 | A test script does it, the program doesn't |
| 23.7 | Known quizzes (MMLU, HellaSwag) | llama.cpp, vLLM, MLX-LM | Missing | 9 |  |
| 23.8 | Speed test in the program | llama.cpp, vLLM, SGLang, TensorRT-LLM | Works |  | `--bench` |
| 23.9 | Speed test of the server with many clients | vLLM, SGLang, TensorRT-LLM, llama.cpp | Missing | 5 | Needs several requests at once |
| 23.10 | Comparison with another engine | Frink | Works |  | Against the official code, in the tests |
| 23.11 | Finding the best settings by measuring | Strata, FastLLM, TensorRT-LLM | Missing | 11 |  |
| 23.12 | Damaged requests and files as a test | llama.cpp | Works |  |  |

## How the finished parts behave
The steps below are records of 2026-12-22. What was built on 2026-12-24 (fixed shapes, the smaller settings, saved chats, kept answers, several models and Ollama's form) is described in `README.md` and checked by `tools/check_shapes.py`, `check_requests.py`, `check_chats.py`, `check_answers.py`, `check_router.py` and `check_models.py`. Where a step says that one of these is refused, that no longer holds.

Command line and server, OpenAI's chat and completion forms and Anthropic's messages (whole or streamed), thoughts, tool calls with schemas, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, stop texts, token counts in answers, `/health`, `/metrics`, `/v1/models`, remembered chats in RAM, drafting by text lookup (`--draft ngram`).

Step 1, done on 2026-12-22 and checked by `tools/check_features.py`:
- The model stops when a client leaves, also while it waits, while its prompt is read, and in an unstreamed answer. The chat's last mark stays good.
- A stream opens at once, and sends a comment after every 5 silent seconds.
- Fields that change an answer and aren't supported are refused, and so are schema limits with `strict: true` that the grammar doesn't enforce (`minLength`, `pattern`, `minItems` and others). Values that change nothing are accepted.
- Still ignored: `enable_thinking: false` for the two models that always think. Unknown fields were ignored until 2026-12-24 and are refused now.

Step 2, done on 2026-12-22 and checked by `tools/check_sampling.py` and `tools/check_features.py`:
- `presence_penalty` and `frequency_penalty` count what was written, thoughts included, and not the prompt. In the terminal: `--presence-penalty`, `--frequency-penalty`.
- `logit_bias` with this model's own token numbers, from -100 to 100. These three come before the repetition penalty.
- `logprobs` with up to 20 `top_logprobs`, in the chat and completion forms. They are the model's own, before any setting, and cover the text of the answer but not thoughts or tool calls. Refused in Anthropic's form, which has no such field.

Step 4, done on 2026-12-22 and checked by `tools/check_features.py`:
- `/v1/messages/count_tokens`, `/tokenize` and `/detokenize`, and prompts as token numbers.
- `n` and lists of prompts, at most 32 answers a request, written one after another. The prompt is read once.
- An answer at the end of the messages is continued. NemoChonk may think first: without that it rambled.
- A limit on thoughts: `thinking.budget_tokens`, or `thinking_token_budget` (vLLM's name) and `thinking_budget_tokens`.
- OpenAI's Responses form, whole and streamed, with thoughts and calls of functions. Refused there: `previous_response_id` and `conversation` (nothing is stored), `background`, tools that OpenAI runs itself, `text.verbosity` but medium, and `top_logprobs`. `include` is ignored.
- `--api-key-file` for a key that clients have to send.

Step 5, done on 2026-12-22 and checked by `tools/check_terminal.py`:
- `--chat` for a conversation in the terminal, with `/new` and `/quit`. It reads only what is new.
- Prompts from a file (`-f`) or a pipe, stop texts (`--stop`), and a limit on thoughts (`--think-most`).

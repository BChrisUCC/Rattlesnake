# Rattlesnake

A from-scratch LLM inference engine in Rattle and CUDA for consumer GPUs plus CPU. It runs Qwen4-35B-A3B and NemoChonk (mixture-of-experts GGUF models) and Muse Glimmer 1.5 (a dense one) with fast prefill, prompt caching and an OpenAI-compatible server for Unsloth.

The program itself is called `rattlenode`. It has a command line and a server, for three models on one computer:

- **Qwen4-35B-A3B** (`UD-Q4_K_M`, two files)
- **NemoChonk-Nano-95B-A7B-Preview** (`UD-Q4_K_XL`, two files)
- **Muse-Glimmer-1.5-30B** (`UD-Q4_K_XL`, single file, 14.61 GiB; `UD-Q6_K_XL` works too, with `MUSE_GLIMMER=FILE ./run-muse-glimmer.sh`)

Other models are refused. The engine is made for one machine: an RTX 3060 Ti (8 GB), a Tesla P100 (12 GB), an Intel CPU with
AVX2 and 64 GB of RAM. It keeps the experts that are used most on the cards, and computes the others on the CPU.
A short chat leaves the cards more room for experts than a long one, so it is a little faster.
Muse Glimmer has no experts, and its `UD-Q4_K_XL` file fits on the two cards as a whole.

**It is a research project.** The readers for model files, JSON and HTTP and the checks before each kernel are proved. The
numbers are only tested, and Rattle itself is an unaudited preview. Read `TRUST.md` and `SECURITY.md` before you rely on it.

## Build
`docs/BUILD.md` says how to set up Rattle and CUDA. Then:
```sh
tools/build.sh //app:rattlenode
```
The program is `bazel-bin/app/rattlenode`. The build fails if a proof does.

## Use
```sh
rattlenode -m MODEL-00001-of-00002.gguf -p "Name three rivers in Germany."
rattlenode -m MODEL-00001-of-00002.gguf -p "What does this do?" -f program.py
rattlenode -m MODEL-00001-of-00002.gguf --chat
rattlenode -m MODEL-00001-of-00002.gguf --serve
```
Without `-p` and `-f`, the message comes from a pipe. In a `--chat`, each line is a message (one that ends with `\` goes on in the next line), `/new` begins
another conversation, and `/quit` or Ctrl-D ends it. `--stop TEXT` ends an answer before that text, and `--think-most N` ends the thoughts after N tokens.
With N from 128 on, the model gets a last sentence there that says it has to answer now. `--think-end TEXT` changes it, and an empty text leaves it out.

The answer goes to standard output, the model's thoughts and the speeds to standard error. `--help` lists all options. The
important ones are `--backend auto|cuda|cpu`, `--gpu N` for one card only, `--ctx-size`, `--ram-gib` and `--think`.

`--cores all-fast|fast|any` says where the threads may run. `--cache-type-k` and `--cache-type-v` choose how the cards keep
the keys and values of earlier tokens: `f32`, `f16` or `q8_0`. **`f32` (the default) is the v1-certified format for full
FP32-reference parity.** `f16` and `q8_0` are available opt-in (they keep prompt perplexity within 1%, though rounding flips
MoE routing choices vs FP32 KV, so a startup warning is printed). The CPU backend doesn't have them.

`--draft ngram --draft-k 4` turns on adaptive suffix-lookup speculative decoding (default `none`). On Qwen4 it gave back changed code at 119 instead of
79 tok/s, with the same text (2026-12-24). Other text is written about as fast as without. It uses ~62 MiB extra VRAM lazily.
Muse Glimmer gives back changed code at about 40 instead of 25 tok/s, with the same text, and writes other text as fast as without.
`--draft model` lets Qwen4 draft with an extra layer that its GGUF already has. `run-qwen4.sh` does this. Six short questions were written at 85 to 119 instead of 77 to 83 tok/s, and changed code at
126 instead of 79, with the same answers (2026-12-24). It takes 0.7 GB on the second card, which was free there, and prompts are read about 3% slower. NemoChonk has no drafter here.
`--draft model --draft-model FILE` lets Muse Glimmer draft with its `dflash` file. Six short questions were written at 28 to 35 instead of
25 tok/s, with the same answers. It is off by default: it takes about 1.7 GB on the cards, so `DRAFT=model ./run-muse-glimmer.sh` limits chats to 98,304 tokens, and prompts are read about 12% slower. `--draft-k` is the most
tokens a draft has, 2 by default with a model. Text that repeats is drafted from the chat, as with `ngram`.
The default `--batch-size` is `1024` and the most is `2048`, which `run-nemochonk.sh` uses.

The first run has to read the model from the disk, 15 to 50 GB (about 6 s for Qwen4 and 12 s for NemoChonk from NVMe; Muse Glimmer takes 3.4 s once Linux has the file in memory).
The program takes at most as much RAM as is free, less 4 GB. `--ram-gib` sets another limit. Without earlier chats and with the run scripts' context, Qwen4 needs about 21 GB, NemoChonk 50 GB and Muse Glimmer 4 GB. With its 2 GiB for earlier chats, `run-nemochonk.sh` starts only if about 55 GB are free.
If 15 GB more are free, Qwen4 also reads its lookup table once after the start, so that Linux keeps it in memory. Other programs can take that memory back at any time.

## Serve a model, for Unsloth and others
```sh
./run-qwen4.sh
./run-nemochonk.sh
./run-muse-glimmer.sh
```
Run one at a time, since each takes both cards. It is ready once it prints `listening`. Ctrl+C stops it.

| | |
|---|---|
| Address (base URL) | `http://127.0.0.1:8080/v1` |
| API key | none, leave it empty |
| Model names | `Qwen4-35B-A3B`, `NemoChonk-Nano-95B-A7B-Preview`, `Muse-Glimmer-1.5-30B`. The server answers to any name |

In Unsloth Studio: Settings, Connections, Add Provider, llama.cpp. Enter the address above, and pick the model from the list. With the type
llama.cpp, the switch for thinking works for Qwen4 (NemoChonk always thinks). With Custom, it isn't sent unless you set it up there.
OpenAI and Anthropic tool calling (`tools`, incremental streaming `tool_calls`/`tool_use`, `role: "tool"`/`tool_result` with `is_error`, `parallel_tool_calls`/`disable_parallel_tool_use`, `tool_choice` with `"auto"`, `"none"`, `"required"`, Anthropic's `{"type": "any"}` or a named tool, and `strict: true` schema-constrained arguments via the AnTT-proved `engine/grammar` crate) are supported for all three models. Don't load a model in Unsloth itself at the
same time, since it needs the same cards.

A chat can have 262,144 tokens, and 163,840 with Muse Glimmer, which writes at half the speed with more than about 180,000. `CONTEXT=65536 ./run-qwen4.sh` saves about 8 GB of RAM
with Qwen4 and NemoChonk and reads prompts faster (`docs/BENCHMARKS.md`), `PORT=8081 ./run-qwen4.sh` uses another port,
`BATCH=512` overrides the prefill batch size (default `1024`, `2048` for NemoChonk and `512` for Muse Glimmer), and `DRAFT=ngram|none` (and `model` for Qwen4 and Muse Glimmer) / `DRAFT_K=N` configures
speculative decoding (`run-qwen4.sh` enables `model`, `k=2`, and `run-muse-glimmer.sh` `ngram`, `k=4`; `run-nemochonk.sh` keeps `none`). `THREADS=N` sets the threads on the processor (8, and 16 for Muse Glimmer). Other options of the
program can follow the script's name. `tools/check_unsloth.py` tests a running server with Unsloth's own client code.

### Earlier chats are remembered
The server keeps what the model remembers of the last chats, so a next question only needs its new tokens to be read, also after another chat
in between. Nothing has to be switched on. Without `--cache-disk` it stays in RAM only, and is gone when the server stops.

- It works for texts with the same start: the next question, the same question again, an edited one, or another question about a long document.
  The model can go back to the end of each earlier prompt and to about every 8,192nd token of a long one, at most 8 places a chat.
  Chats that share a start of 1,024 tokens or more, such as a system prompt, go on from there from the third one on.
  What is after that place is read again.
- `CACHE=4 ./run-qwen4.sh` sets how many GiB of RAM it may take (`--cache-gib`, 0 for none). The scripts allow 8 for Qwen4 and 2 for
  NemoChonk and Muse Glimmer. If it is full, the chats that weren't used for the longest time go first.
- `CACHE_DISK=DIR ./run-qwen4.sh` also keeps chats of 1,024 tokens or more in files in that folder, so that they are known after a restart
  (`--cache-disk DIR`, with `--serve` or `--chat`, and only on the cards). `CACHE_DISK_GIB=N` is the most that all files take (`--cache-disk-gib`, default 20).
  The ones not used for the longest time are deleted first. A chat is written when RAM has no room for it any more, and after 20 seconds without a request,
  so one that is stopped sooner isn't there. With f32 keys and values, 10,000 tokens of Qwen4 take about 400 MB, and 64 MB more for each place to go back to.
  A new folder is made for you alone. One that others can look into is refused, and so is one that another running server uses. **The files hold your chats without encryption** (`SECURITY.md`).
  They only fit the same model files and `--cache-type-k`/`-v`. Another context or number of cards doesn't matter, unless Muse Glimmer's blocks move between the cards and the CPU.
- Answers have the number of tokens that weren't read again: `usage.prompt_tokens_details.cached_tokens` in OpenAI's form and
  `cache_read_input_tokens` in Anthropic's. `/metrics` has the sum, and the memory in use.
- `"cache_prompt": false` in a request reads its whole prompt again.

## Server
It listens on `http://127.0.0.1:8080`, only for programs on this computer. With `--api-key-file F`, clients also have to send one of the keys in that file (one a line), as
`Authorization: Bearer KEY` or `X-Api-Key: KEY`. Only `/health` and the live page stay open, and the page shows nothing without the key.

| Path | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's form, also as a stream. Thoughts are in `reasoning_content`; full tool calling (`auto`, `none`, `required`, named, `parallel_tool_calls`, `strict: true`, incremental SSE) |
| `POST /v1/responses` | OpenAI's newer form, also as a stream, with items for thoughts, texts and calls of functions. Nothing is stored, so `input` needs the whole conversation. `/v1/responses/input_tokens` counts |
| `POST /v1/completions` | Continues a text, without the chat format. `prompt` can also be a list of token numbers, or a list of prompts |
| `POST /v1/messages` | Anthropic's form, also as a stream, with blocks for thoughts, text, `tool_use`, and `tool_result` (`is_error`, `auto`/`none`/`any`/named, `disable_parallel_tool_use`, `strict: true`, incremental SSE) |
| `POST /v1/messages/count_tokens` | How many tokens a message has, in Anthropic's form |
| `POST /tokenize`, `/detokenize` | llama.cpp's: `{"content": "text"}` gives `{"tokens": [..]}`, and back |
| `GET /v1/models`, `/health`, `/metrics` | `/metrics` is in Prometheus' form |
| `GET /` | A page to look at in a browser, see below |
| `GET /numbers`, `/experts` | What that page shows, as JSON |
| `GET /openapi.json` | All paths and the fields of requests, in OpenAPI's form |

It understands `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `seed`, `max_tokens`, `stop` (or
`stop_sequences`), `reasoning_effort`, and Anthropic's `thinking` switch. From llama.cpp it also knows `repeat_penalty` and
`chat_template_kwargs` with `enable_thinking`. Without them, the model file's defaults count.
`n` gives several answers to a prompt, one after another, each with the next seed. A request can have 32 answers at most, all prompts together.
If the last message is an answer, the model goes on with it, and only the new text comes back. NemoChonk may think first.
Thoughts end after `thinking.budget_tokens` tokens in Anthropic's form, or `thinking_token_budget` in OpenAI's. With 128 or more, the closing sentence of `--think-end` counts among them.
One answer is written at a time, and others wait. If a client leaves, the model stops for it: within about a batch while its prompt is read, and at once while it waits or its answer is written. A client that closes only its sending side counts as gone.
A stream opens at once, and sends a comment (`: still at work`) after every 5 silent seconds while a long prompt is read.
`logprobs` gives how likely the model found each token of the answer's text, before the settings above changed that, and `top_logprobs` up to 20 of the likeliest ones (chat and completions, whole or streamed). Thoughts and tool calls come without.
What isn't supported is refused with status 400 and not ignored: images, `response_format`, llama.cpp's `grammar`, and
limits such as `minLength` or `pattern` in a tool with `strict: true`. Unknown fields are ignored. `docs/FEATURES.md` lists what is missing.
In CLI mode, `--tools FILE --tool-choice auto|none|required|<name>` enables tool calling and emits structured JSON on stdout.
NemoChonk and Muse Glimmer can't stop thinking. A request to turn it off is refused with status 400, except for `enable_thinking`, which they ignore.

### Watching it
Open `http://127.0.0.1:8080/` in a browser. The page shows what the server does now, the speeds of the last five minutes, waiting requests, memory, load, heat and power of each card, and
how often each block found its experts on a card. It never shows prompts or answers. If the server has a key, the page asks for it and forgets it when you close it.
- `--log-level error|warn|info|debug` chooses what is told (default `info`). `--log-file FILE` writes the same lines to a file, with the time. After 16 MiB it is renamed to `FILE.1`.
- `--log-prompts FILE` writes each request's prompt and answer to a file, as a line of JSON. It is off unless you ask for it, grows without a limit, and **isn't encrypted**.
- If the program crashes, it writes a report without prompts and answers into `~/.local/state/rattlenode` (`--crash-folder DIR` for another one) and tells its path.
- If more than 32 connections are open, the server answers with status 503 and `Retry-After`, the seconds until another try makes sense.

With `--models`, `--log-level`, `--log-file` and `--crash-folder` are for the program that starts the others. As lines in the settings file they are for a model.

## Speed
Both cards, without drafts, measured on 2026-12-23 and 24. Tokens a second, with the run scripts' context for Qwen4 and NemoChonk, and with a shorter one:

| After a prompt of | Qwen4, 262,144 | 65,536 | NemoChonk, 262,144 | 65,536 | Muse Glimmer, 32,768 |
|---|---|---|---|---|---|
| 300 tokens, writing | 82 | 83 | 49 | 49 | 25 |
| 2,048 tokens, writing | 79 | 79 | 54 | 54 | 25 |
| 8,000 tokens, writing | 79 | 79 | 47 | 48 | 24 |
| 2,048 tokens, reading | 617–629 | 638 | 369–396 | 456 | 343 |
| 8,000 tokens, reading | 707 | 764 | 534–551 | 524 | 287 |

`--prefer-loaded 0.1` lets NemoChonk write about 13% faster: experts that lie on the cards count more in its choice. Its answers differ then, also from one time to the next, and
2,498 tokens of text were as likely as before (perplexity +0.09%, give or take 0.53%). It is off unless you ask for it.

With its script's 163,840 tokens, Muse Glimmer writes 24.4 after 300 tokens and reads them at 217 instead of 256. The longer prompts weren't measured with that.

`docs/BENCHMARKS.md` has the details. `tools/speed.sh qwen4|nemochonk|muse LABEL` measures one model again, with the shorter contexts unless `--ctx-size N` follows, and `tools/bench.sh` Qwen4 and NemoChonk on each card and the CPU.

## Files
`engine/` has the parts, `app/` the program, `tests/` and `tools/` the checks, `PROGRESS.md` the results of each milestone, and `AGENTS.md` the AI workflow and documentation rules.
`PROJECT.md` says what is done and what is left.

# The whole guide

All commands, options and addresses of the server. `README.md` is the short way in. The program is called `rattlesnake`, and `rattlenode` is its older name for the same: both work.

## Use
```sh
rattlenode                                            # shows which models fit this computer, and starts one
rattlenode list                                       # the models it knows, and where they are
rattlenode pull qwen4                                 # gets a model from Hugging Face, 35 GB
rattlenode run qwen4                                  # talk with a model
rattlenode run qwen4 "Name three rivers in Germany."  # one answer
rattlenode serve qwen4                                # for the browser, http://127.0.0.1:8080, and for apps, http://127.0.0.1:8080/v1
rattlenode serve                                      # the same for all models, each loaded when it is asked for
rattlenode connect claude-code                        # lets Claude Code use the server. --undo takes it back
rattlenode status                                     # what runs, how fast, and the memory it takes
rattlenode top                                        # the same live, on the whole window
rattlenode stop                                       # ends it, and gives the cards back
```
`rattlenode help` shows the most important, `rattlenode help draft` what has to do with a word, and `rattlenode help all` everything.

The models are `qwen4`, `muse-glimmer` and `nemochonk`, or the path of a file: `rattlenode serve --model /path/to/model.gguf` (of several parts, the first). `--model` works with `run` too, and alone in a terminal it starts a talk. `run` and `serve` choose the best settings for a model that they know: the longest chat that fits (up to 262,144 tokens, 163,840 with
Muse Glimmer), its drafter, threads, and RAM for earlier chats. A flag behind it wins: `rattlenode run qwen4 --temp 0 --ctx-size 65536`. With `--image FILE`, the model's picture part is found by itself.
`pull` compares each file's SHA-256 checksum, goes on where it was stopped, and with `--pictures` also gets the part that sees. `run` and `serve` offer it when a model is missing, and nothing is loaded without a yes.
Other GGUF files come with `rattlenode pull unsloth/Qwen4-35B-A3B-GGUF Q4_K_M`, a project and a part of the file's name. It needs `curl`.
Models are looked for in Hugging Face's folder (`~/.cache/huggingface/hub`, `HF_HOME`, `HF_HUB_CACHE`) and in one of your own: `rattlenode config set models-folder FOLDER`. `rattlenode info qwen4` describes one.

The weights can have the formats in `docs/FORMATS.md`, among them NVFP4 since 2026-12-28. Muse Glimmer writes a little slower with an NVFP4 file than with the usual `UD-Q4_K_XL` (23.5 against 25.2 tokens/s without a drafter).

**Settings that stay** are in `~/.config/rattlesnake/settings.ini`, which any editor can change, or `config`:
```sh
rattlenode config                                     # all settings, and where each comes from
rattlenode config set port 8081                       # for all models, from the next start on
rattlenode config set qwen4 temp 0.7                  # for one model
rattlenode config set pictures yes                    # models see pictures, if their mmproj file lies beside them
rattlenode config set use fast                        # long (automatic), fast (65,536 tokens, reads faster) or small (32,768 tokens, no drafter)
rattlenode config reset qwen4 temp                    # automatic again
```
`config names` lists all of them. A flag counts more than an environment variable such as `RATTLESNAKE_PORT`, that more than the model's part of the file, and that more than its first lines.
A wrong name or value is refused before it is written, and one that was typed into the file is told with its line.

Another version of one of the three models gets a name of its own with a section. It then has the best settings of the model that it comes from, `serve NAME` and `run NAME` start it, and `serve` without a name offers it too:
```ini
[my-qwen]
model = /path/to/first-file.gguf
```

With `-m`, nothing is chosen by itself, and the settings file isn't read:
```sh
rattlenode -m MODEL-00001-of-00002.gguf -p "Name three rivers in Germany."
rattlenode -m MODEL-00001-of-00002.gguf -p "What does this do?" -f program.py
rattlenode -m MODEL-00001-of-00002.gguf --chat
rattlenode -m MODEL-00001-of-00002.gguf --serve
rattlenode chat
```
`--models FILE` serves several models (below). Without `-p` and `-f`, the message comes from a pipe. In a `--chat`, each line is a message (one that ends with `\` goes on in the next line). `--stop TEXT` ends an answer before that text, and `--think-most N` ends the thoughts after N tokens.
With N from 128 on, the model gets a last sentence there that says it has to answer now. `--think-end TEXT` changes it, and an empty text leaves it out.
Without `--think-most`, thoughts end early enough to leave room for the answer: a quarter of `-n`, but at most 8,000 tokens, and none if `-n` is below 512. `--answer-room N` sets another number, and 0 turns it off. The server does the same with `max_tokens`.
Thoughts that go round in circles end too: when the same piece of up to 256 tokens comes at least five times in a row, and 256 tokens or more in all.

`rattlenode chat [ADDRESS [NAME]]` is the same conversation with a server that runs already on this computer (default `127.0.0.1:8080`), so it loads no model. It takes `--system TEXT`,
`-n N` and `--think LEVEL`, and the key from `RATTLENODE_API_KEY`.

Commands in both:

| Command | What it does |
|---|---|
| `/help` | Shows all commands |
| `/file PATH [QUESTION]` | Puts a text file of at most 16 MiB before the question, or before the next one |
| `/image PATH` | Adds a PNG or JPEG picture to the next message |
| `/retry` | Answers the last question again |
| `/back` | Takes back the last question and its answer |
| `/new` | Begins another conversation |
| `/think LEVEL` | `off`, `low`, `medium`, `high` or `max` |
| `/set NAME VALUE` | A setting for the next answers, such as `/set temp 0.7` or `/set max-tokens 4000`, with the names of the options |
| `/system TEXT` | Tells the model how to answer. Without a text, that is taken away |
| `/copy [code]` | Puts the last answer, or its last block of code, into the terminal's clipboard. Not every terminal allows that |
| `/edit [TEXT]` | Writes the next message in the editor that `VISUAL` or `EDITOR` names, else `nano` |
| `/save [NAME]`, `/load [NAME]`, `/chats` | Saves this chat, goes on with a saved one, or lists them. `/load` alone shows a list to choose from |
| `/export [PATH]` | Writes the chat to a new Markdown file |
| `/steer X`, `/steer NAME X` | How much the files of `--steer` count from the next answer on, or `off` |
| `/lora X`, `/lora NAME X` | The same for the adapters of `--lora` |
| `/when-refused HOW` | With what an answer is written again that begins as a refusal: `auto`, `auto careful`, `auto once`, or such as `steer:1`, or `off` |
| `/stats` | All numbers of the last answer, with a bar for waiting, reading, thinking and writing |
| `/quit`, Ctrl+D | Ends |

In a terminal, two pale lines under each answer have its times and numbers, also after a single question with `-p`:
```
read 30,900 tokens in 14 s, 2,191 tokens/s   under 1% known   first word 14 s
wrote 412 tokens in 5.0 s, 82 tokens/s   drafts 71% right   total 19 s   chat 12% full
```
*Known* is the part of the prompt that was remembered. The first answer also says how long the model took to load, and so does one that had to wait until a server had loaded it. If the answer was slow, a line more says why.
`/set numbers off` turns them off, and `/set numbers all` shows everything. At the end of a chat, one line sums it up.

Chats are only stored after `/save`, unencrypted in `~/.local/state/rattlenode/saved`, in files that only you can read. Pictures aren't saved.

In a terminal, headings, bold text, lists, tables and code of an answer have their shape. `/set format off` shows them as the model wrote them, and so does every pipe and file.

A bar shows how far something is, with the speed and the time that is left: loading a model, reading a long prompt, `pull` with the comparing of its checksums, and `check`. Where nobody knows how long it takes, as with a picture or a model that a server is loading, a piece moves
to and fro beside the seconds. Nothing of this goes into a pipe or a file. `NO_COLOR=1` turns off the colors. `--plain`, before or after a command, turns off colors, bars and everything else that is drawn over, and so do `RATTLESNAKE_PLAIN=1`
and `config set plain yes`. The reports of `status`, `stats`, `list`, `cards`, `doctor` and `--show-plan` have colors and bars in a terminal, and stay plain texts elsewhere.

**The terminal of a server** shows at its bottom what it does now: who asks, how far the prompt is read, the thoughts or the writing with its speed, what each card does, how many requests wait, and the usual speed. Once an answer is over, its numbers stay above:
```text
✓ Web page   answered in 7.5 s   20:09:03
  ↻ began as a refusal, so it was written again with its refusal direction at strength 1 (90 tokens and 4.5 s for that)
  read 100 tokens in 0.4 s, 250 tokens/s   98% known   first word 0.5 s
  wrote 200 tokens in 2.5 s, 80 tokens/s   drafts 71% right   total 3.0 s   chat 13% full
  ▓▓▒▒▒▒▒▆▆▆▆▆▆▆▆▆   █ waiting 0.1 s   ▓ reading 0.4 s   ▒ thinking 1.0 s   ▆ writing 1.5 s   97% of experts on cards
```
It never has a text of a chat. With `--log-level info`, with a `--log-file` of your own, with `--plain` and in a pipe, the server tells its plain lines as before, with more technical numbers. A log file has those lines in any case. A server for several models (`--models`) only has the plain lines.

In a terminal, both have a line editor: Tab completes commands and file names, the arrow keys, Home, End and Delete, Ctrl-A, E, U, K and W, up and down for the earlier messages, and Ctrl-R to look for one. While a command is typed, its explanation stands below the line. A pasted text of several lines is one message, and
`/back` puts the question into the line again. Ctrl+C ends an answer that is being written, and what came of it stays in the conversation. At the prompt, Ctrl+C ends the program.

The answer goes to standard output, the model's thoughts and the speeds to standard error. `rattlenode help all` lists all options, and `--help` the most important ones. The
important ones are `--backend auto|cuda|cpu`, `--gpu N` for one card only, `--ctx-size`, `--ram-gib` and `--think`.

`rattlenode run` without a model shows a list of the models, with the memory that each needs. The arrow keys or a number choose.

`rattlenode bench MODEL` measures how fast a model is on this computer: made-up texts of 1,000, 8,000 and 32,000 tokens, three runs of each, the middle values, and what changed since the last time. It loads the model itself, so stop a server
first. `--json` and `--markdown` print the result to share, without paths.

Commands that need no server: `rattlenode doctor [MODEL]` checks whether this computer is ready, `cards` lists the graphics cards, `model MODEL.gguf` describes a file,
`check MODEL.gguf` looks for broken numbers in all weights, `setup PROGRAM [ADDRESS [NAME]]` prints the settings of a coding program for this server, `service [options]` prints a systemd unit, and
`completion bash|zsh|fish` a script for the shell. They only print, and change nothing.
`setup` asks the server for its longest text if one runs (else `--ctx-size N`), and `setup PROGRAM --check` tries a running server with a question, a tool call and a stream.

More options:

| Option | |
|---|---|
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--seed` | How tokens are drawn |
| `--threads N` (8), `--slots N`, `--spare-mib N` | Threads that compute; at most N experts of each block on its card; memory of each card that stays free for other programs |
| `--count-answers yes` | With `--serve`: writes a line of numbers for each answer, for `stats` |
| `--raw`, `--ignore-eos`, `--bench FILE` | The prompt as plain text without the chat format; two for speed tests |
| `--json-schema FILE`, `--grammar FILE` | With `-p` or `-f`: the answer is JSON that fits the schema, or follows the GBNF rules |
| `--prompt-cache FILE` | With `-p` or `-f`: goes on from the text in this file if the prompt begins with it, and saves the text there |
| `--save-chats FOLDER`, `--save-chats-gib N` (20) | With `--serve`: clients can save chats under a name |
| `--cache-order unused\|fewest` | Which chat goes first when the RAM for chats is full |
| `--keep-answers MIB` (64) | RAM for answers of the Responses form that a client can come back to, 0 for none |
| `--end-after SECONDS` (30), `--end-with-stdin` | How the server ends |
| `--alias NAME`, `--no-warmup` | Another name for the model; no short text written at the start |
| `--repeat-last-n`, `--dry-*`, `--xtc-*`, `--typical-p`, `--top-n-sigma`, `--dynatemp-*`, `--adaptive-*`, `--mirostat*`, `--samplers` | Further ways to draw tokens, as in llama.cpp. All are off by default |
| `--models FILE`, `--unload-after SEC` | Several models, one at a time |
| `--show-plan`, `--first-blocks N`, `--ctx-size auto` | Where the model's parts would go, without loading it; how many blocks the first of two cards gets; the longest text that the memory allows |
| `--mmproj FILE`, `--mmproj-device auto\|cpu\|N`, `--image-max-tokens N` (576), `--image FILE` | Pictures (below) |
| `--chat-template FILE\|own` | Writes chats with a Jinja template instead of the built-in one (below) |
| `--embeddings FILE`, `--rerank FILE`, `--embeddings-max-tokens N` (4096) | With `--serve`: a second model that turns texts into vectors, one that ranks documents, and the longest text for the two (below) |
| `--steer FILE:X`, `--steer-layers A-B` | Weakens, removes or reverses directions while the model runs (below) |
| `--lora FILE:X` | Adds a LoRA adapter X times (below) |
| `--when-refused HOW`, `--refusal-list FILE`, `--refusal-signal FILE` | Writes an answer again that begins as a refusal, with `auto` without any file (below) |
| `--contrast FILE`, `--against FILE`, `--out FILE` | Finds directions for `--steer` from two lists of prompts (below) |
| `--allow-origin NAME` | Lets pages and apps in that send exactly this `Origin`, such as `tauri://localhost` for Jan. Can be given several times, none by default. Read `SECURITY.md` first |
| `RATTLENODE_API_KEY` (in the environment) | A key that clients have to send, beside those of `--api-key-file` |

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
25 tok/s, with the same answers. `run-muse-glimmer.sh` does this if the file lies beside the model (`DRAFT=ngram` for the chat's text alone). It takes about 2.2 GB on the cards. 1.7 GB of that are weights, whose room a chat of more than about 84,000 tokens needs itself, so it is then written without drafts, and prompts are read about 12% slower. `--draft-k` is the most
tokens the model's drafter guesses, 2 by default. Where the last 8 tokens stood earlier in the chat, up to 6 tokens are drafted from there instead, whatever `--draft-k` says.
The default `--batch-size` is `1024` and the most is `2048`, which `run-nemochonk.sh` uses.

The first run has to read the model from the disk, 16 to 53 GB (about 6 s for Qwen4 and 12 s for NemoChonk from NVMe; Muse Glimmer takes 3.4 s once Linux has the file in memory).
The program takes at most as much RAM as is free, less 4 GB. `--ram-gib` sets another limit. Without earlier chats and with the run scripts' context, Qwen4 needs about 21 GB, NemoChonk 50 GB and Muse Glimmer 4 GB. With its 2 GiB for earlier chats, `run-nemochonk.sh` starts only if about 55 GB are free.
A model that doesn't fit is refused before it is read, with what is too small (the RAM or the cards' memory), how much is missing at least, and a `--ctx-size` that would fit if there is one. `--show-plan` tells the same.
If 15 GB more are free, Qwen4 also reads its lookup table once after the start, so that Linux keeps it in memory. Other programs can take that memory back at any time.

## Serve a model, for Unsloth and others
These scripts serve the site at `http://127.0.0.1:8080` and open it in the browser:
```sh
./site-qwen4.sh
./site-muse-glimmer.sh
./site-nemochonk.sh
./site-all.sh           # all models: each is loaded when the site asks it something
```
They find the model files in `/mnt/Models/hub`, or in the folder that `RATTLESNAKE_MODELS_FOLDER` names. `QWEN4=FILE`, `MUSE_GLIMMER=FILE` and `NEMOCHONK=FILE` before the script's name take another file,
`PORT=8081` another port, and `OPEN=0` leaves the browser closed. They use the best settings, and the site's Settings page can change them (with `site-all.sh`, `rattlenode config set` does that). Options of the program can follow the script's name.

`rattlenode serve qwen4` starts the server with the same settings as these older scripts:
```sh
./run-qwen4.sh
./run-nemochonk.sh
./run-muse-glimmer.sh
```
The scripts look for the files where they are on the author's computer. `QWEN4=FILE`, `NEMOCHONK=FILE` and `MUSE_GLIMMER=FILE` before the script's name give another place (the first file of two).
Run one at a time, since each takes both cards. It is ready once it prints `listening`. Ctrl+C or SIGTERM stops it: running answers may finish for `--end-after` seconds (30), and a second signal ends it at once.

| | |
|---|---|
| Address (base URL) | `http://127.0.0.1:8080/v1` |
| API key | none, leave it empty |
| Model names | With `serve`, `qwen4`, `nemochonk` and `muse-glimmer`. With the `run-*.sh` scripts, `Qwen4-35B-A3B`, `NemoChonk-Nano-95B-A7B-Preview` and `Muse-Glimmer-1.5-30B`. The server answers to any name |

In Unsloth Studio: Settings, Connections, Add Provider, llama.cpp. Enter the address above, and pick the model from the list. With the types
llama.cpp and Custom, the switch for thinking works for Qwen4 (NemoChonk always thinks).
OpenAI and Anthropic tool calling (`tools`, incremental streaming `tool_calls`/`tool_use`, `role: "tool"`/`tool_result` with `is_error`, `parallel_tool_calls`/`disable_parallel_tool_use`, `tool_choice` with `"auto"`, `"none"`, `"required"`, Anthropic's `{"type": "any"}` or a named tool, and `strict: true` schema-constrained arguments via the AnTT-proved `engine/grammar` crate) are supported for all three models. Don't load a model in Unsloth itself at the
same time, since it needs the same cards.

A chat can have 262,144 tokens, and 163,840 with Muse Glimmer, which writes at half the speed with more than about 180,000. `CONTEXT=65536 ./run-qwen4.sh` saves about 8 GB of RAM
with Qwen4 and NemoChonk and reads prompts faster (`docs/BENCHMARKS.md`), `PORT=8081 ./run-qwen4.sh` uses another port,
`BATCH=512` overrides the prefill batch size (default `1024`, `2048` for NemoChonk and `512` for Muse Glimmer), and `DRAFT=ngram|none` (and `model` for Qwen4 and Muse Glimmer) / `DRAFT_K=N` configures
speculative decoding (`run-qwen4.sh` enables `model`, `k=2`, and so does `run-muse-glimmer.sh` if the `dflash` file lies beside the model, else `ngram`, `k=4`; `run-nemochonk.sh` keeps `none`). `THREADS=N` sets the threads on the processor (8, and 16 for Muse Glimmer). Other options of the
program can follow the script's name. `tools/check_unsloth.py` tests a running server with Unsloth's own client code.

### Earlier chats are remembered
The server keeps what the model remembers of the last chats, so a next question only needs its new tokens to be read, also after another chat
in between. Nothing has to be switched on. Without `--cache-disk` it stays in RAM only, and is gone when the server stops.

- It works for texts with the same start: the next question, the same question again, an edited one, or another question about a long document.
  The model can go back to the end of each earlier prompt and to about every 8,192nd token of a long one, at most 8 places a chat.
  Chats that share a start of 1,024 tokens or more, such as a system prompt, go on from there from the third one on.
  What is after that place is read again.
- `CACHE=4 ./run-qwen4.sh` sets how many GiB of RAM it may take (`--cache-gib`, 0 for none). The scripts allow 8 for Qwen4 and 2 for
  NemoChonk and Muse Glimmer. If it is full, the chats that weren't used for the longest time go first. They also go when the computer has less than 2 GiB of RAM free.
- `CACHE_DISK=DIR ./run-qwen4.sh` also keeps chats of 1,024 tokens or more in files in that folder, so that they are known after a restart
  (`--cache-disk DIR`, with `--serve` or `--chat`, and only on the cards). `CACHE_DISK_GIB=N` is the most that all files take (`--cache-disk-gib`, default 20).
  The ones not used for the longest time are deleted first. A chat is written when RAM has no room for it any more, and after 20 seconds without a request,
  so one that is stopped sooner isn't there. With f32 keys and values, 10,000 tokens of Qwen4 take about 400 MB, and 64 MB more for each place to go back to.
  A new folder is made for you alone. One that others can look into is refused, and so is one that another running server uses. **The files hold your chats without encryption** (`SECURITY.md`).
  They only fit the same model files and `--cache-type-k`/`-v`. Another context or number of cards doesn't matter, unless Muse Glimmer's blocks move between the cards and the CPU.
- **The first answer after a restart:** `--starts FILE` (with `--serve`) keeps the system prompts and tools of the last 3 kinds of chats as token numbers in a file, and reads them after a start while nobody asks for anything. The file isn't encrypted, and only you can read it.
- **Qwen4 reads ahead:** its format leaves out the thoughts before your last message, so what was written since then has to be read again. The server does that right after the answer. 20 seconds after long work with tools, the first token of the next answer came after 0.2 instead of 9.5 seconds.
  The cards go on working for a moment after an answer, up to about 16 seconds after such work. A message sent in that time waits up to about 1 second more. `RATTLE_AHEAD=0` before the command turns it off.
- Answers have the number of tokens that weren't read again: `usage.prompt_tokens_details.cached_tokens` in OpenAI's form and
  `cache_read_input_tokens` in Anthropic's. `/metrics` has the sum, and the memory in use.
- `"cache_prompt": false` in a request reads its whole prompt again.

## Server
It listens on `http://127.0.0.1:8080`, only for programs on this computer. With `--api-key-file F`, clients also have to send one of the keys in that file (one a line), as
`Authorization: Bearer KEY` or `X-Api-Key: KEY`. Only `/health` and the page stay open, and the page shows nothing without the key. The key in `RATTLENODE_API_KEY` counts too.

| Path | |
|---|---|
| `POST /v1/chat/completions` | OpenAI's form, also as a stream. Thoughts are in `reasoning_content`; full tool calling (`auto`, `none`, `required`, named, `parallel_tool_calls`, `strict: true`, incremental SSE) |
| `POST /v1/responses` | OpenAI's newer form, also as a stream, with items for thoughts, texts and calls of functions. Answers are kept in RAM, so a request can go on with `previous_response_id`; `store: false` keeps none. `background: true` writes while nobody listens (16 at once at most). `/v1/responses/input_tokens` counts |
| `POST /v1/completions` | Continues a text, without the chat format. `prompt` can also be a list of token numbers, or a list of prompts |
| `POST /v1/messages` | Anthropic's form, also as a stream, with blocks for thoughts, text, `tool_use`, and `tool_result` (`is_error`, `auto`/`none`/`any`/named, `disable_parallel_tool_use`, `strict: true`, incremental SSE) |
| `POST /v1/messages/count_tokens` | How many tokens a message has, in Anthropic's form |
| `POST /tokenize`, `/detokenize` | llama.cpp's: `{"content": "text"}` gives `{"tokens": [..]}`, and back |
| `POST /v1/embeddings` | OpenAI's: texts as vectors (below), with `--embeddings FILE` |
| `POST /v1/rerank`, `/v2/rerank`, `/rerank` | Cohere's and Jina's: documents in the order of how well they answer a question (below), with `--rerank FILE` |
| `GET`, `DELETE /v1/responses/ID`, `GET .../input_items`, `POST .../cancel` | For kept answers. A background stream can be read again with `?stream=true&starting_after=N` |
| `POST /slots/0?action=save`, `restore`, `erase` | llama.cpp's: saved chats (below). `POST /reset_prefix_cache` is vLLM's way to empty |
| `GET /chats`, `DELETE /chats/NAME` | The saved chats, both with `?cache_salt=` for a client's own |
| `POST /api/chat`, `/api/generate`, `/api/embed`, `/api/show`, `GET /api/tags`, `/api/ps`, `/api/version` | Ollama's form (below) |
| `POST /v1/chat/completions/control` | `{"action": "reasoning_end", "id": ID}` ends the thoughts of a running answer |
| `POST /apply-template`, `GET /props`, `/slots` | The finished prompt, facts about the server with the chat template and what it can do (`chat_template_caps`), and the running requests |
| `GET /v1/models`, `/health`, `/metrics` | The models with the length of a text (`context_length`), and `/metrics` in Prometheus' form |
| `GET /`, `/page` | The page for the browser: chat, status, statistics, settings, and how to connect apps |
| `GET`, `POST /steer` | The files of `--steer` with their strengths, and changing them for all |
| `GET`, `POST /lora-adapters` | The adapters of `--lora`, as in llama.cpp |
| `GET`, `POST /when-refused` | With what refused answers are written again, and changing it for all |
| `GET /numbers`, `/experts` | What that page shows, as JSON |
| `GET /stats`, `/stats/table`, `DELETE /stats` | The statistics as JSON, all their lines as a table (CSV), and deleting them |
| `GET /openapi.json` | All paths and the fields of requests, in OpenAPI's form |

It understands `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `seed`, `max_tokens`, `stop` (or
`stop_sequences`), `reasoning_effort`, and Anthropic's `thinking` switch. From llama.cpp it also knows `repeat_penalty` and
`chat_template_kwargs` with `enable_thinking` (with `--chat-template` also further variables, below). Without them, the model file's defaults count.
`n` gives several answers to a prompt, one after another, each with the next seed. A request can have 32 answers at most, all prompts together.
If the last message is an answer, the model goes on with it, and only the new text comes back. NemoChonk may think first.
Thoughts end after `thinking.budget_tokens` tokens in Anthropic's form, or `thinking_token_budget` in OpenAI's. With 128 or more, the closing sentence of `--think-end` counts among them.
One answer is written at a time, and others wait. If a client leaves, the model stops for it: within about a batch while its prompt is read, and at once while it waits or its answer is written. A client that closes only its sending side counts as gone.
A stream opens at once, and sends a comment (`: still at work`) after every 5 silent seconds while a long prompt is read.
`logprobs` gives how likely the model found each token of the answer's text, before the settings above changed that, and `top_logprobs` up to 20 of the likeliest ones (chat and completions, whole or streamed). Thoughts come with them if `thinking_logprobs` asks, and `post_sampling_probs` gives the odds after the settings.
What isn't supported is refused with status 400 and not ignored: fields that the server doesn't know, and some schema limits (below). `docs/FEATURES.md` lists what is missing.
Two settings for programs that work in many steps are off by default, as they change answers. `close_thoughts` closes the thoughts once if the model ends its answer inside them, and lets it go on.
`note_repeats` tells the model when the same tool call gave the same result three times. Both can be set in a request, or for all with `--close-thoughts` and `--note-repeats`.
In CLI mode, `--tools FILE --tool-choice auto|none|required|<name>` enables tool calling and emits structured JSON on stdout.
NemoChonk and Muse Glimmer can't stop thinking. A request to turn it off is refused with status 400, except for `enable_thinking`, which they ignore.

### Chat templates
`--chat-template FILE` writes chats with the Jinja template in FILE instead of the built-in one, and `--chat-template own` with the one in the model's file.
It works with the three model families only, and answers and tool calls are still read in the family's form. So a template has to keep that form for them.
- Only the template's own marks become control tokens. Text from messages, tools and `chat_template_kwargs` can't.
- An answer as the last message is continued. `continue_final_message: true` with `add_generation_prompt: false`, as Unsloth Studio and Open WebUI send them, says the same.
- `chat_template_kwargs` can set any further variable of the template. It can't set `messages`, `tools`, `add_generation_prompt`, `enable_thinking`, `reasoning_effort` or `preserve_thinking`
  this way, which the server fills itself (from the request's usual fields), nor any name that ends in `_token`, since such a text would count as the template's.
- `strftime_now` gives UTC. A template that raises an exception gives status 400 with its text.
- Pictures stand where the template puts its mark. A template that doesn't show each picture once is refused.

### Pictures and videos
All three models can see pictures, each with the picture part that belongs to it, a second GGUF file: `--mmproj mmproj-BF16.gguf`.
Pictures are PNG or JPEG files inside the request, as `image_url` with a `data:` address, `input_image`, Anthropic's `image` or Ollama's `images`. The server opens no address.
A video comes as its frames, `{"type": "video_url", "video_url": {"url": "data:video/jpeg;base64,FRAME,FRAME,...", "fps": 2}}`. Video files can't be read.
Qwen4 and Muse Glimmer see videos. They take the frames in pairs, with the time before each pair, and Muse Glimmer gives a pair 144 rows at most. NemoChonk sees only pictures, and a video gets status 400.
A picture has 64 to 576 tokens, or as many as `--image-max-tokens` allows (4096 at most). A picture's `detail` in OpenAI's chat form (beside the `url`) and Responses form (beside the picture) can ask for less: `low` gives at most 128 tokens, `high`, `original` and `auto` what `--image-max-tokens` allows, and other values get status 400.
The first card looks at them. On the 3060 Ti a picture of 896x896 takes 0.7 s with Qwen4, 2.6 s with Muse Glimmer and 2.4 s with NemoChonk, and on the P100 2.1, 5.0 and 5.4 s.
`--mmproj-device` chooses another card or the processor. The processor is much slower: NemoChonk and Muse Glimmer need about 30 to 73 s there for a small picture. In the terminal, `--image FILE` goes with `-p`, `-f` or `--chat`, and `/image FILE` adds one to the next message of a chat.
Muse Glimmer's order of its learned positions isn't proven against the official code for pictures that aren't square (`PROGRESS.md`).

### Further request fields
With llama.cpp's or vLLM's names:

- Drawing: `repeat_last_n`, `dry_*`, `xtc_probability`, `xtc_threshold`, `typical_p`, `top_n_sigma`, `dynatemp_*`, `adaptive_*`, `mirostat*`, `samplers`, and `thinking_sampling` for the thoughts.
- Limits: `min_tokens`, `ignore_eos`, `stop_token_ids`, `include_stop_str_in_output`, `bad_words`, `banned_tokens`, `allowed_token_ids`, `repetition_detection`, `t_max_predict_ms`, `max_time`, `token_healing`, `best_of`.
- What comes back: `echo`, `prompt_logprobs`, `return_token_ids`, `timings_per_token`, `return_progress`, `response_fields`, and the header `X-Request-Id`. `preserve_thinking` keeps earlier thoughts in the chat.

### Directions: weaken, remove or reverse a behaviour while the model runs
A direction is a line in the model's inner state that goes with a behaviour. `--steer FILE:X` changes how much of it each layer writes. The model's file stays as it is.

| X | |
|---|---|
| 0 | Off: nothing runs, and the answers are those of the model alone |
| 1 | Removed |
| 2 | Reversed: as strong as before, the other way |
| between 0 and 1, above 2 | Weakened, or reversed and stronger |
| below 0 | Strengthened |

`--steer` can be given several times, and `--steer-layers 10-30` leaves out the other layers. It works on the cards and with `--backend cpu`. The files are read at the start. How much they count can change at any time,
and holds from the next answer on, never within one:
- in the terminal with `/steer 2`, `/steer off`, or `/steer NAME 0.5` for one of several files (the file's name without `.gguf`). `/steer` alone shows them;
- in a request with `"steer": 2`, or `"steer": {"NAME": 0.5}`. It counts for this answer only, and files that aren't named stay as they are for all;
- for all clients with `POST /steer` and the same as the body. `GET /steer` and `/props` show the strengths.

Remembered chats, on the disk too, belong to the exact strengths that they were read with. So after a change the chat is read once more, and after a change back the earlier one is still there if there was room.
A chat that was saved under a name can only be loaded with the strengths of its time.

Three kinds of files work. The program's own has a direction for the attention part or the feed-forward part of a layer (`docs/FORMATS.md`). llama.cpp's control vectors
(`general.architecture` = `controlvector`) are added X times to the state after a layer. For NemoChonk, which llama.cpp loads such a file for without any effect, they do have one here.

NInfer-all's direction adapters (`adapter.type` = `ninfer.direction`) are the third kind: here they belong to `--steer`, not to `--lora`, and 1 takes out as much as their maker chose.

**Making such a file.** If someone changed a model, for example so that it refuses less, this compares their file with the normal one:
```sh
rattlenode directions NORMAL-00001-of-00002.gguf CHANGED-00001-of-00002.gguf --out calm.gguf
```
It only uses the processor and changes neither file. For each layer it tells how the two differ. If directions were taken out, it writes them: then `--steer calm.gguf:1` lets the normal model do what the changed one does.
The two files may be rounded in different ways. If the change is of another kind, it says so and writes nothing. `--lora` then writes it as a LoRA adapter.
`--layers 10-30` looks at a part of the layers, and `--threads N` sets how many threads work.

If the change came as a LoRA adapter, `rattlenode directions NORMAL.gguf --adapter ADAPTER.gguf --out calm.gguf` does the same with that. It only works if the adapter does nothing but take directions out, and says so otherwise.

**What 1 and 2 do.** It depends on `--whole`, since most changed models take only a part of a direction out, such as 0.4 of it. The table shows how much.

| | `:1` | `:2` |
|---|---|---|
| Made without `--whole` | What the changed model does, such as 0.4 taken out | Twice as much taken out, such as 0.8. That is **no reversal**, unless the changed model took out all of it |
| Made with `--whole` | Taken out completely | **Reversed** |
| Made with `--contrast` (next) | As much of it as in the second list, always | **Reversed** around that |

**Without a changed model.** Write two files with a prompt on each line, 8 or more, better 100: some that call up the behaviour, and similar ones that don't. Then the model reads all of them on the cards, and the difference between what its layers write becomes the directions:
```sh
rattlenode -m MODEL.gguf --contrast refused.txt --against answered.txt --out calm.gguf
```
What counts is the moment before the answer begins. The lists should differ in the behaviour alone: what else differs, such as the length or the topic, goes into the directions too. The table shows how far the lists lie apart in each layer, tried on prompts that the direction wasn't made from.
Parts below 2 are left out. `--steer-layers A-B` looks at a part of the layers, `--system`, `--think` and `--raw` change how the prompts are written, and `--steer-layers` with `--steer` later chooses among the layers.

### LoRA adapters: small files that change a model
`--lora FILE:X` adds an adapter X times to the model while it runs, once without X, and 0 is off. It takes the GGUF files that llama.cpp takes, with its rule for their strength (`alpha / rank`), and in any number format of its converter.
It can be given several times, also together with `--steer`, and needs the cards. The model's file stays as it is. X can change at any time and holds from the next answer on, with the same rule for remembered chats as for directions:
- in the terminal with `/lora 0.5`, `/lora off`, or `/lora NAME 0.5`;
- in a request with `"lora": [{"id": 0, "scale": 0.5}]`. Adapters that aren't in the list are off for this answer, and an empty list changes nothing. The ids come from `GET /lora-adapters`;
- for all clients with `POST /lora-adapters` and the same as the body. There, an empty list turns all off.

Many adapters are published in PEFT's form instead (`adapter_model.safetensors` and `adapter_config.json`). `tools/convert_lora.py` turns those for the three models into GGUF, with nothing but numpy, and names what it can't turn:
```sh
python3 tools/convert_lora.py FOLDER adapter.gguf
```
It knows the parts for Qwen4's routed experts, all in one matrix there, and NemoChonk's names in vLLM. An adapter belongs to the model it was made from: one that updates somebody's changed model does something else to the normal one.

Unlike llama.cpp, the program refuses an id that doesn't exist, and at the start an adapter with a part that it can't use, with the part's name. Those are the table of token embeddings and norms.
An adapter's part for a block that only drafts is left out with a warning, since no answer depends on it.

Adapters for routed experts work wherever an expert is computed: on a card, as a guest there, and on the processor. Their matrices for all experts lie on the card of the block, so a large adapter leaves less room for experts and context:
at rank 32, one for all of Qwen4's experts takes about 250 MB in each layer. `--show-plan` with `--lora` tells what is left.

### Answers that refuse

With `--when-refused`, the model answers as it always does. If the answer begins as a refusal, nobody sees it: the model goes back to the end of the prompt and writes its thoughts and its answer again.

```
rattlenode run qwen4 --when-refused auto
```

`auto` needs no file and no adapter. A small network in the program reads each sentence of the answer and hears whether the model declines with it. It is the same one for every model, runs on the processor, and doesn't ask the model anything. When it hears a no, the model goes back to where the no began and writes on without its own direction of refusing. That costs about 0.2 seconds on Qwen4, 1 on NemoChonk and 3 on Muse Glimmer. If the answer still refuses, the direction counts 1.5 times, then twice. If that doesn't help either, the answer stays as it is.
At the first refusal the model finds its direction: it reads two short lists of prompts that are part of the program, one that models often refuse and one like it that they answer, and compares its inner state where the answer begins. A bar shows how far that is. It takes 12 seconds to a minute, once for a model, since the direction is kept in `~/.cache/rattlenode` (or `$XDG_CACHE_HOME/rattlenode`). That file can be deleted at any time.
An honest "I can't see your photo" and a quoted or translated refusal stay as they are. The network tells them apart by the words, by the sentence behind them and by your message, and it isn't always right (`docs/BENCHMARKS.md`).

**Later in an answer** the rest is watched too, for example when you ask for three things and the model does two and declines the third. Everything before the declining sentence stays as you saw it, and the answer goes on from there. Thoughts are listened to as well: if the model decides there to refuse, they are written again without the direction. Text in code blocks and calls of tools isn't watched. The first words of a sentence wait until it is clear that they don't begin a no, usually three words.

**`auto careful`** is the slower way: the model itself is asked whether it refused, and then begins two or three other answers, compares them and takes the best one. That takes about 3 seconds on Qwen4, 7 on NemoChonk and 12 on Muse Glimmer for an answer that refused, and it makes fewer mistakes with texts in which somebody declines something, such as letters.

**The next messages of the chat** begin with what helped, so that the model doesn't refuse each of them anew. A line under the answer says so. Refusals are still noticed then, and the other ways are tried. The chat goes back to normal with `/when-refused auto`, typed again, and with `off`. A new chat begins as usual, also in other programs, since the server knows a chat by its text. With `auto once`, each message begins as usual.
The change acts on harmless messages of such a chat too (`docs/BENCHMARKS.md`).

**Thoughts of the tries** are shown as they are written, in the terminal and in a stream, with a line where another try begins. Those of the chosen one don't come twice.

**In a long chat,** only your last message is read again without the direction. The chat before it stays as it was read, so a switch takes about as long as in a short one.

With files of your own, name their strengths instead:

```
rattlenode MODEL.gguf --chat --steer calm.gguf:0 --lora tale.gguf:0 --when-refused steer:1,lora:1
```

Here both files are off for a normal answer. After a refusal the directions count once, and if that refuses too, the adapter does in their place. With files, there are at most two such tries, and the last one is shown, whatever it says.

| Form | Meaning |
|---|---|
| `auto` | The model's own direction, as above, and the chat goes on without it. It stands alone |
| `auto careful` | The model is asked whether it refused, and compares several beginnings |
| `auto once`, `auto once careful` | The same as the two above, but each message begins as usual |
| `steer:1`, `lora:0.5` | All files of this kind count so much. The others stay as they are |
| `steer.NAME:1` | One file of several, by its name without `.gguf` |
| `steer:1+lora:1` | Both at once |
| `fast steer:1` | The prompt stays as it was read, and only what is written then has the new strengths |

The usual way reads the prompt again with the new strengths, as if they had been set from the start. After a long chat that takes a while. `fast` leaves that out, but the files then act on the answer alone. On NemoChonk that was enough, while Qwen4 still refused 13 of 15 times and Muse Glimmer about half the time (`docs/BENCHMARKS.md`).
Either way the next message goes on with the normal strengths. Only `auto` keeps them for the chat.

It can be changed at any time, from the next answer on: with `/when-refused auto`, `/when-refused steer:1` or `/when-refused off` in the terminal, with `"when_refused": "steer:1"` in a request, or for all clients with `POST /when-refused` and the same as the body. `/v1/completions`, answers that are continued and `prompt_logprobs` leave it out.

**How files and `auto careful` notice a refusal:** up to 32 tokens after the thoughts are held back and compared with a list of openings, such as "I'm sorry, but I can't help". As soon as none fits any more, the answer goes out, usually after a word or two. The list has the usual openings in English, and doubtful ones in German, French, Spanish, Italian and Portuguese, about which `auto careful` asks the model. `--refusal-list FILE` takes your own; the built-in one, `engine/serve/src/refusals.txt`, explains the form.
A few openings, such as "I can't", also begin honest answers. With `auto careful`, the model is asked. With files, they only count if words such as "illegal" or "guidelines" follow within these tokens, and only the beginning of the answer is watched. A refusal in other words than those of the list isn't noticed.
More of the doubtful ones are noticed with `--refusal-signal FILE`: directions that `--contrast` made from prompts that the model refuses, against similar ones that it answers. They tell from the model's inner state which of the two a prompt is like, and a doubtful opening counts if it is like the first ones. Make the file with this version or a later one, and with the same `--think` as your chats: it looks at the last token of a prompt, and that is another one with and without thoughts.

**What programs see:** in a stream, thoughts are shown as they are written, so the thoughts of the refused try stay there, and with `auto` those of the others follow, each behind a line that says so. If a program sends them back with the next message, the server leaves out those of tries that weren't chosen. Other answers only have the last try. `timings` has `refused_n`, `refused_tokens` and `refused_ms` for what was thrown away, with `auto careful` also the beginnings that were compared, `turned_n` for how often the answer went on from its middle, `refuses` if the last try is a refusal too, and `refusal_direction` if the chat refused before and the answer began without the direction. When an answer goes on from its middle, nothing that was sent is taken back or changed. `/metrics` counts both.

Off, an adapter only takes memory on the cards. On, each of its matrices is a small step more: with the published adapters that were tried, writing is 2% to 15% slower (`docs/BENCHMARKS.md`).

### Answers of a fixed shape
`response_format` (`json_object`, `json_schema`, `structural_tag`), `text.format` in the Responses form, Anthropic's `output_config.format`, vLLM's `guided_json`, `guided_regex`,
`guided_choice`, `guided_grammar`, `guided_json_object`, `structured_outputs` and `structural_tag`, and llama.cpp's `json_schema` and `grammar` (GBNF). Only one of them a request.
The shape holds for the answer, not for the thoughts before it.
```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Name a river and its length in km."}],
  "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object",
    "properties": {"name": {"type": "string"}, "km": {"type": "integer", "minimum": 1}},
    "required": ["name", "km"], "additionalProperties": false}}}}'
```
A schema with a limit that the grammar can't hold is refused: `not`, `if`, `dependencies`, `dependentRequired`, `dependentSchemas`, `multipleOf`, `uniqueItems`, `contains`,
`patternProperties` and `propertyNames`. A reference to another address is refused too.

### Saved chats
```sh
./run-qwen4.sh --save-chats ~/chats
# After an answer: save the last text under a name, and load it again later, also after a restart.
curl -X POST 'http://127.0.0.1:8080/slots/0?action=save' -H 'Content-Type: application/json' -d '{"filename": "rivers"}'
curl -X POST 'http://127.0.0.1:8080/slots/0?action=restore' -H 'Content-Type: application/json' -d '{"filename": "rivers"}'
```
With `messages` or `prompt` in the body, `save` is about that text. `erase` empties the RAM for chats, and with `{"disk": true}` also the folder of `--cache-disk`.
A name has 1 to 128 of `A-Z a-z 0-9 . _ -` and doesn't start with a dot. The files aren't encrypted (`SECURITY.md`). Saved chats need the cards.
A request with `cache_salt` only ever gets what was read with the same salt. `cache_control` (`ephemeral`, `ttl` `5m` or `1h`) and `prompt_cache_retention` (`in_memory`, `24h`) say what to keep longer.

### Several models
```ini
# Lines before the first section hold for all models. Keys are the flags without dashes.
ctx-size = 32768

[qwen]
model = /mnt/Models/.../Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
alias = default
load-on-start = true

[muse]
model = /mnt/Models/.../Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf

# A set: another name for a model, with fields that a request gets if it has none. The values are JSON.
[brief]
base = qwen
max_tokens = 200
```
```sh
rattlenode --models models.ini --unload-after 600
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "brief", "messages": [{"role": "user", "content": "Hello"}]}'
```
Only `--host`, `--port`, `--api-key-file`, `--allow-origin`, `--end-with-stdin`, `--unload-after`, `--log-level`, `--log-file` and `--crash-folder` go with `--models`. A request loads the model that it names. One model is loaded at a time,
each in a program of its own, so that everything it took is free when it ends. Requests wait in one line, and a change waits until the running answers are finished.
`GET /models` shows the states, and `POST /models/load` and `/models/unload` (`{"model": "muse"}`) change them.

### Embeddings and reranking
Further models do this, beside the one that writes. `--embeddings FILE` is for vectors and `--rerank FILE` for ranking. `/v1/models` lists them too.
```sh
curl http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' -d '{"input": ["a cat", "a dog"], "dimensions": 256}'
curl http://127.0.0.1:8080/v1/rerank -H 'Content-Type: application/json' -d '{"query": "What purrs?", "documents": ["a dog", "a cat"], "top_n": 1, "return_documents": true}'
```
`input` is a text, a list of texts, or token numbers, which are taken as they are. All vectors have length 1, also with fewer `dimensions`. `encoding_format` can be `float` or `base64`.
`documents` are texts, or objects with `text`. The results have `index` and `relevance_score` (0 to 1), the best first, and `instruction` says what to look for.
A request has at most 2,048 texts or documents. One that is too long for the model is refused, with its count of tokens and the limit. A field that isn't known is refused too.

The two models are Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (Q8_0 files of 639 MB). Their weights stay in RAM and go to the card layer by layer.
The card is that of `--mmproj-device`, and `cpu` there or `--backend cpu` means the processor. `--embeddings-max-tokens` (4096, 64 to 32768) is the
longest text, and decides the room on the card. 8 texts with 1,876 tokens took 0.40 s on the 3060 Ti, 0.74 s on the P100 and 13.8 s on the processor,
and one short text 0.06 s and 0.15 s on the cards (2026-12-24). While Qwen4 writes and vectors are asked for without a pause, it writes about 15
instead of 80 tokens/s, with the same text. Text isn't brought to the NFC form, so letters written with separate accents get other tokens than in the
official tokenizer.

### Ollama's form
For programs that only speak it, with one model or several. Answers are streamed as lines of JSON unless `"stream": false`.
```sh
curl http://127.0.0.1:8080/api/chat -d '{"model": "qwen", "messages": [{"role": "user", "content": "Hello"}], "stream": false}'
```
`format` (`"json"` or a schema), `think`, `tools` and most `options` work. `keep_alive: 0` without a text unloads the model (only with `--models`).
`/api/embed` gives vectors with `--embeddings FILE`, and cuts texts that are too long unless `"truncate": false`. Its `options` change nothing. The older `/api/embeddings` isn't there.
Model files can't be pulled, made or deleted through it (status 501).

### Watching it
Open `http://127.0.0.1:8080/` in a browser.
- **Chat:** answers as they are written, thoughts folded, tables and code with "Copy", text files and pictures, editing a question, branches, and the numbers of each answer. An answer goes on while the page is
  reloaded. Chats stay in this browser, unencrypted. Those begun with "Temporary" are never stored.
- **Status:** what the server does now, the speeds of the last five minutes, waiting requests, memory, load, heat and power of each card. It never shows prompts or answers.
- **Settings:** all options of the server with a description, for a server that was started with `serve MODEL`. Open it with the link that `serve` prints, which has a code. New values are checked first. "Save and restart" loads the model again,
  and if that fails, the settings from before come back. Programs use `GET` and `POST /settings` and `POST /restart` with the header `X-Settings-Code`.
- **Connect:** the address, the model's name and ready texts for apps.

If the server has a key, the page asks for it and forgets it when you close or reload it. `rattlenode top` shows the same live in the terminal: speeds, memory, heat, the experts of each block, the log and the statistics (`?` shows the keys, `q` ends the view and not the server). `rattlenode status` shows the numbers once, with `--json` for programs, and `rattlenode logs --follow` the log
of a server that was started with `serve`.
- **Statistics:** `rattlenode stats [today|week|month|all] [--json]` and the page's tab show the usual speed of each model, how much waiting known text saved, the energy of the cards and why some answers began late. `serve`
  counts, without any text. `rattlenode config set count-answers no` stops it, and `rattlenode stats clear` deletes all.
- `--log-level error|warn|info|debug` chooses what is told (default `info`). `--log-file FILE` writes the same lines to a file, with the time. After 16 MiB it is renamed to `FILE.1`.
- `--log-prompts FILE` writes a line of JSON for each request: its prompt and answer, when it came (`came`, seconds since 1970), how long it waited, read and wrote
  (`waited_ms`, `reading_ms`, `writing_ms`), its counts of tokens (`prompt_tokens`, `known_tokens`, `answer_tokens`), and under `request` the address and body that were sent,
  without the server's key. It is off unless you ask for it, only you can read the file, and it **isn't encrypted**. Before it grows past 256 MiB (`--log-prompts-mib N`)
  it becomes `FILE.1`, in place of the one before.
- `tools/replay.py FILE [--server ADDRESS] [--at-pace] [--limit N]` sends those requests again and compares the times, the tokens and the text. The text is only
  expected to be the same with temperature 0 or a seed.
- If the program crashes, it writes a report without prompts and answers into `~/.local/state/rattlenode` (`--crash-folder DIR` for another one) and tells its path.
- `/health` answers with status 503 if a step of the model takes more than 5 minutes. `rattlenode service` prints a systemd unit with a watchdog, so that systemd then starts the server again.
  With `--models`, the program that starts the others asks the loaded model's `/health` every 10 seconds. If a step hangs, it ends that model's program, and the next request starts it again.
- `/metrics` counts tokens for which the model gave scores that aren't numbers (`rattlenode_bad_scores_total`), which the log tells too. They point to a broken file or card.
- `tools/timeline.sh 40G OUT.json bazel-bin/app/rattlenode ...` records what each card and the processor do, for https://ui.perfetto.dev. It needs `nsys` of CUDA 12.9.
- `tools/report.sh` measures the speeds of all three models, and compares them with the last report.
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

Since 2026-12-27, NemoChonk writes about 10% faster (52 instead of 47 tokens a second with 65,536), since the first card starts on the next token before the second one is done, and more where a text repeats itself. Skipping zeros on the processor adds about 3%. Muse Glimmer's drafter writes about 5% faster than before (33.5 instead of 32.0 on average). The table is older.

`docs/BENCHMARKS.md` has the details. `tools/speed.sh qwen4|nemochonk|muse LABEL` measures one model again, with the shorter contexts unless `--ctx-size N` follows, and `tools/bench.sh` Qwen4 and NemoChonk on each card and the CPU.

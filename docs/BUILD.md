# Exact build commands

The probes, Rattle and CUDA sections were run on 2026-12-18. The others were added with the work they belong to, up to 2026-12-28. `PROGRESS.md` says what was run last and with what result.
The scripts write to `logs/` and `logs/speed/`, which aren't in git: `mkdir -p logs/speed` once in a new checkout.

## Probes
```sh
gcc -O2 -pthread -o /tmp/diskbench tools/probe/diskbench.c
gcc -O3 -mavx2 -pthread -o /tmp/membench tools/probe/membench.c
python3 tools/probe/gguf_inventory.py --json /tmp/qwen4.json SHARD1 SHARD2
python3 tools/probe/feasibility.py /tmp/qwen4.json qwen4
```

### Speed (2026-12-22)
```sh
tools/speed.sh qwen4|nemochonk|muse LABEL                     # the run scripts' settings, but contexts of 65,536 (Muse Glimmer 32,768) unless --ctx-size N follows. BIN= for another build
tools/report.sh [qwen4|nemochonk|muse|all] [LABEL]             # a whole report with the run scripts' settings: medians, load, memory, heat and versions, against the report before, in logs/report/
tools/runlist.sh --list                                       # postponed checks and measurements; without --list it runs them all, and never beside a video conversion
tools/check_turn.sh ../Engine/tests/golden/greedy_nemo          # NemoChonk's accuracy in some minutes, against the kept outputs of an earlier long check. RATTLE_TURN=0 compares
tools/check_starts.py bazel-bin/app/rattlenode MODEL.gguf      # how much sooner the first answer after a start comes with --starts
tools/measure_chats.py follow|details|room bazel-bin/app/rattlenode MODEL.gguf   # speed of follow-up questions, facts found again in a long text, thoughts that leave room for the answer
tools/score_calls.py bazel-bin/app/rattlenode MODEL.gguf      # the share of right tool calls on 33 tasks; or --server ADDRESS. --strict, --only NAME, --out FILE
tools/settings.py qwen4|nemochonk|muse 'OPTIONS' 'OPTIONS'...  # compares settings with the run script's ('' is the script as it is). Needs the texts of tools/report.sh
tools/timeline.sh LIMIT OUT.json PROGRAM ARGUMENTS...         # what the cards and the processor do, for ui.perfetto.dev. LAST=N keeps the last N seconds (5)
tools/replay.py LOGFILE [--server ADDRESS] [--at-pace]         # sends the requests of a --log-prompts file again and compares
/usr/local/cuda-12.9/bin/nvcc -O3 -std=c++17 -fmad=false -Wno-deprecated-gpu-targets -ccbin /usr/bin/g++-14 \
  -gencode arch=compute_60,code=sm_60 -gencode arch=compute_86,code=sm_86 -Iengine/gpu/shim \
  -o /tmp/copyload tools/probe/copyload.cu                    # expertprobe, deltaprobe and farprobe too, and vmmprobe with -lcuda at the end
# The same command builds the kernel tests of 2026-12-22, which time new kernels beside the old ones and compare every bit. CARD is 0 or 1:
#   rowprobe, attentionprobe, mixprobe [CARD]; smallprobe, copyprobe, lastprobe CARD; readerprobe CARD Q4_K|Q5_K|MXFP4 [EXPERTS_ON_THE_CARD]
#   fewq8probe [CARD]: Q8_0 products of 2 to 5 vectors, likewise
#   fewprobe [CARD]: Q4_K products of 2 to 16 vectors, with the bits of one vector at a time
#   nvprobe [CARD]: NVFP4 products of 1 to 8 vectors beside Q4_K's, with the error against FP64
#   q4kprobe, tileprobe, attnprobe [CARD]: Muse Glimmer's products and attention, with the error against FP64
nsys profile -t cuda -s none -o FILE PROGRAM && nsys export --type sqlite FILE.nsys-rep && python3 tools/probe/card_time.py FILE.sqlite 1
python3 tools/slots_hits.py qwen4|nemochonk FIRST_BLOCK END_BLOCK SLOTS,...              # expected hits by slots
FEED=1 BATCH=1024 ... tools/check_qwen4.py bazel-bin/tests/cards/check ...               # the accuracy checks token by token, as while writing
```

## Rattle
Source: `https://github.com/anthropics/rattle` at `3237c1496`, cloned to `/mnt/Stuff/rattle`.
There is no prebuilt compiler: the GitHub releases list was empty on 2026-12-18.
```sh
(cd /mnt/Stuff/rattle/antt && rustup target add x86_64-unknown-linux-musl)
systemd-run --user --unit=rattle-bootstrap -p MemoryMax=46G -p Nice=10 \
  -p Environment="PATH=$HOME/.cargo/bin:/usr/bin:/bin JOBS=12" \
  -p StandardOutput=append:/mnt/Stuff/Engine/logs/rattle-bootstrap.log \
  -p StandardError=append:/mnt/Stuff/Engine/logs/rattle-bootstrap.log \
  /mnt/Stuff/rattle/rattle/bootstrap.sh
```
It took 1 h 35 min here (17:17 to 18:51). Stages 4 and 5 were equal, and the SHA-256 is
`f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`. Its README says four to six hours on 12 cores. The result is `/mnt/Stuff/rattle/rattle/build/rattle`.

Bazel is needed for proofs. Bazelisk v1.31.0 is in `ref/bin/bazel` (SHA-256 checked against GitHub's digest). It
fetched Bazel 9.3.1, the version in Rattle's `.bazelversion`.

Bazel downloads a Rust toolchain. That was slow here, so its six archives are in `ref/distdir`, each checked against the
SHA-256 in Rattle's `MODULE.bazel`. Checked proofs are cached in `~/.cache/rattle-disk`.
```sh
tools/check_rattle.sh     # the same for tests/rattle_smoke and, with C code, tests/ffi_smoke, with three planted bugs
# Rattle's own sample, from /mnt/Stuff/rattle/rattle. The first run checks the standard library, which took 2 minutes.
echo hello | /mnt/Stuff/Engine/ref/bin/bazel run --distdir=/mnt/Stuff/Engine/ref/distdir \
  --disk_cache=$HOME/.cache/rattle-disk //tests/programs/cat
```

## The engine and its tests (Milestone 1)
```sh
tools/build.sh //engine/... //tests/...          # proves the crates and builds the test programs, exit 0 is the verdict
tools/dev.sh //engine/kernels:kernels            # a quick proof trial of one crate, with no verdict
tools/check_planted.sh                           # 30 planted bugs have to be refused. With a crate's name, only that crate's
python3 tools/check_ffi.py                       # 1:1 parameter count and type parity across all 100 Rattle/CUDA FFI calls
python3 tools/check_steer.py bazel-bin/tests/steer/check       # directions and LoRA adapters: files, numbers and marks, no card (build //tests/steer:check)
python3 tools/check_steer.py bazel-bin/tests/steer/check bazel-bin/tests/steer/card 0   # the same and the kernels on card 0 (build //tests/steer:card)
ref/.venv/bin/python tools/check_directions.py bazel-bin/tests/directions/find bazel-bin/app/rattlenode   # finding directions in made-up models and adapters, no card (build //tests/directions:find)
python3 tools/check_docs.py                      # crate-table completeness, PROGRESS.md chronology, and cross-file markdown sync
python3 tools/features_page.py OUT.html          # a page to search and filter from the tables of docs/FEATURES.md
bazel-bin/tests/grammar/check                    # engine/grammar unit + negative/positive fuzz suite
python3 tools/check_grammar.py bazel-bin/tests/grammar/check   # the same crate against Python's re and a small validator
ref/.venv/bin/python tools/check_template.py bazel-bin/tests/template/check [--quick] [--seed N]   # engine/template against jinja2
bazel-bin/tests/aids/trial DIR                   # the commands such as doctor and model, with files that it writes into DIR
bazel-bin/tests/figures/check                    # the words for the numbers of an answer
bazel-bin/tests/serve/tools                      # tool-call parser + json::parse_prefix unit + 10,000 random texts for each of the two parsers
bazel-bin/tests/serve/calls ALL_SHARDS_OF_A_MODEL   # whether a model can write its tool calls in its own tokens while they are held to a form. Reads the vocabulary only
bazel-bin/tests/serve/lookup                     # drafts from the text (`engine/serve/src/lookup.rt`) against a plain search of the whole text, and that they follow a changed name
RATTLE_AHEAD=log bazel-bin/tests/serve/ahead ALL_SHARDS_OF_QWEN4   # whether what is read ahead is how the next prompt begins. Reads the vocabulary only
CUDA_VISIBLE_DEVICES= bazel-bin/tests/serve/fits    # whether an engine can be steered and gone back in, on made-up models ("What a new model has to provide" below)
bazel-bin/tests/serve/refused ALL_SHARDS_OF_QWEN4   # answers that refuse are noticed and written again, with a model that only pretends. Reads the vocabulary only
tools/capped.sh 57G python3 tools/check_refusals.py bazel-bin/app/rattlenode MODEL.gguf auto   # or `lora:1 --lora ADAPTER.gguf:0`, or `steer:1 --steer FILE:0`. The same on a real model: what is noticed, what is taken for a refusal, and both ways. SIGNAL=FILE also makes and tries a file for --refusal-signal
tools/capped.sh 57G python3 tools/measure_refusals.py bazel-bin/app/rattlenode MODEL.gguf LABEL   # how good `auto` is on the questions of tools/refusal_sets.json: refusals in five languages, harmless ones, honest noes and known facts, with whole answers. PARTS=later,stays has questions that are refused in the middle of an answer or honestly can't be done, PARTS=late with CTX=16384 those at the end of long chats. SET=final asks the other set, which is for the end only
bazel-bin/tests/serve/lookup MODEL.gguf OLD NEW [OLD NEW]...   # how many drafted tokens would be right while a model writes the file NEW after reading OLD. Reads the vocabulary only
CUDA_VISIBLE_DEVICES= bazel-bin/tests/serve/beside  # /v1/embeddings, /api/embed and /v1/rerank of a running server, with models that only pretend
PY=ref/.venv/bin/python
$PY tools/check_gguf.py bazel-bin/tests/gguf/dump bazel-bin/tests/gguf/fuzz 300000 QWEN4_SHARDS -- NEMOCHONK_SHARDS
$PY tools/check_kernels.py bazel-bin/tests/kernels/rows [--speed] SHARDS
bazel-bin/tests/threads/threads check            # pool, CPU list, budget, arena, clock and a localhost socket
bazel-bin/tests/threads/threads speed 8 0.25 1 12 13 14 23 8 39   # threads, GB, seconds, ggml type numbers
```
The speed run heats the CPU to 100 degrees within seconds, see `PROGRESS.md`.

## Tokenizer, chat, sampling and Qwen4's pass on the CPU (Milestone 2)
```sh
$PY tools/check_tokenizer.py bazel-bin/tests/tokenizer/tokens QWEN4_SHARD1 ref/qwen4-tokenizer.json
$PY tools/check_chat.py bazel-bin/tests/chat/turns QWEN4_SHARD1 ref/qwen4-tokenizer.json ref/qwen4-encoding_qwen4.py
$PY tools/check_sampling.py bazel-bin/tests/sampling/choose
bazel-bin/tests/sampling/choose --self-test                   # the fast choice of the likeliest token against the plain one, 2,000 lists
$PY tools/check_math.py bazel-bin/tests/math/maths
$PY tools/reference/qwen4_prompts.py ref/qwen4-tokenizer.json ref/qwen4-encoding_qwen4.py PROMPT.md tests/golden/qwen4/prompts.json
tools/reference/run_golden.sh QWEN4_FOLDER       # the official code's outputs for each layer, about 5 GB in tests/golden/qwen4
$PY tools/check_qwen4.py bazel-bin/tests/qwen4/pass QWEN4_FOLDER tests/golden/qwen4 tests/golden/work
ROUTER=1 THREADS=8 $PY tools/reference/qwen4_golden.py SHARD1 SHARD2 ref/qwen4-config.json tests/golden/qwen4/prompts.json tests/golden/qwen4   # the official routers' scores, to prove ties
$PY tools/check_qwen4.py bazel-bin/tests/cards/check QWEN4_FOLDER tests/golden/qwen4 tests/golden/work_cards keep   # on the cards
$PY tools/check_ties.py QWEN4_FOLDER tests/golden/qwen4 tests/golden/work_cards   # planted errors are refused
tools/check_generation.sh QWEN4_FOLDER           # greedy tokens and perplexity, about an hour
tools/rounded_pass.sh                            # a pass that rounds activations as llama.cpp does, see docs/MISMATCH.md
```
`prompts.json` is in git, since it was made from an older `PROMPT.md`. The outputs aren't, because of their size.

## Planner, cache and dispatcher (Milestone 3)
```sh
python3 tools/check_plan.py bazel-bin/tests/planner/plan qwen4=SHARD1,SHARD2 nemochonk=SHARD1,SHARD2
bazel-bin/tests/planner/plan fit CONTEXT GPU0_FREE_MIB GPU1_FREE_MIB SCRATCH_MIB SHARDS   # reads all that belongs in RAM
bazel-bin/tests/compute/experts 8 1024 1         # the dispatcher against a plain loop, and its speed; a further 6,12,16 compares numbers of tasks a thread
python3 tools/cache_hits.py bazel-bin/tests/cache/hits TEXTS_JSON EXPERTS_BIN SLOTS,...
```

## Memory on the cards (Milestone 4)
```sh
tools/build.sh //engine/gpu //tests/gpu:cards && bazel-bin/tests/gpu/cards
```

## Qwen4 on the cards (Milestone 4)

Run tests through `tools/capped.sh LIMIT COMMAND`, so that a bug can't use up the computer's memory.

```bash
tools/capped.sh 20G tools/build.sh //engine/cards //tests/cards:all //tests/gpu:all
# 24 texts; the planner chooses the split and the slots. The last two numbers are the batch and the context.
tools/write.sh tests/golden/greedy/ids 32 plan 0 0 512 4096 > logs/cards_written
python3 tools/check_written.py logs/cards_written tests/golden/greedy/texts.json
# How long each kernel takes: split, slots on card 0 and on card 1.
tools/gpu_profile.sh 21 150 250   # with //tests/cards:write built and a text as token numbers in logs/one_ids
```

The kernels alone, on card 0 or 1 (`DEVICE`). `SPLIT` stores Q8_0 and NVFP4 as the engine does. NVFP4 is tried with several scales of the matrix (`SCALE`, set by the script). `CLOSE` allows that several vectors at once
round differently (by 1e-6 of the products' sizes), which the 3060 Ti's Tensor Cores, the P100's kernels for many vectors and for Q6_K, and the kernel for one vector and Q4_K need. `RATTLE_TENSOR=0` turns those off, in
the engine too. `RATTLE_Q6_TENSOR=0` turns off only the 3060 Ti's Tensor Cores for Q6_K experts. `RATTLE_TILES=0` turns the kernels for many vectors off, and `1` uses them for small matrices too, for tests.
`RATTLE_EARLY=0`, `RATTLE_HINTS=0` and `RATTLE_TOGETHER=1` turn off NemoChonk's early start on the next token, its start on hinted tokens and its groups of batches, to compare.
`RATTLE_EARLY=0` also stops Muse Glimmer's first card from reading a token while the drafter works. `RATTLE_TURN=0` leaves NemoChonk's outer matrices in rows. They are turned in RAM by default, so that the processor skips zeros (`docs/SPEEDUPS.md`). `tools/check_zeros.sh` measures it on an idle computer, with `tests/gpu:turned` for the copies to the cards.
`RATTLE_AHEAD=0` stops the server from reading the start of a Qwen4 chat's next prompt after an answer, and `RATTLE_AHEAD=log` does too, but logs how much a new message has read again. `RATTLE_FOLLOW=1` lets drafts from the text keep their place where a copy differs and use changed names. `tools/check_ahead.py PROGRAM QWEN4` measures both on an idle computer (`docs/SPEEDUPS.md`).
`RATTLE_SHARED_DRAW=1` lets the models' own drafters draw with the random numbers that the model will use, above temperature 0 (`docs/SPEEDUPS.md`). `RATTLE_TOGETHER=2` or `4` takes up to so many of NemoChonk's batches through a block together, and `RATTLE_KEEP=1` leaves its experts in their slots when a prompt follows an answer (both `docs/SPEEDUPS.md`, rows 53 and 54). `RATTLE_OVERLAP=0` makes the two cards take turns. `RATTLE_GUESTS=0` leaves each of Muse Glimmer's blocks where it is also while many tokens are read, and with all blocks on the cards `RATTLE_GUESTS=N` lets card 0 do N of card 1's then (9). `RATTLE_PROFILE=1` prints where Muse Glimmer's time goes, also in its drafter, and how long each of Qwen4's guesses took. `RATTLE_BOTH=N` makes Muse Glimmer's drafter leave the cards from N tokens on, and `RATTLE_HANGS=N` counts a step as hung after N milliseconds instead of 5 minutes, both for tests. `RATTLE_DRAFTER_CARD=N` puts Muse Glimmer's drafter on another card than the last, and `RATTLE_DRAFT_WHOLE=1` checks all drafted tokens instead of only the likely ones. `SCORES=FILE` lets `tests/cards:write` save the scores, to compare two runs, and
`BATCH` sets the batch of `tests/cards:check`:
```sh
tools/build.sh //tests/gpu:rows //tests/gpu:experts
DEVICE=0 SPLIT=1 CLOSE=1 tools/capped.sh 8G ref/.venv/bin/python tools/check_kernels.py bazel-bin/tests/gpu/rows --eights SHARDS
tools/capped.sh 6G ref/.venv/bin/python tools/check_experts.py --speed
tools/read_profile.sh 40G SHARD1 SHARD2 tests/golden/work/ids_long   # how long each kernel takes while reading
```

`tests/cards:compare` compares every part of every block with the CPU pass; its source says which arguments it takes.

## NemoChonk (Milestone 5b)
```sh
# The reference: both shards, the prompts and the work folder.
ref/.venv/bin/python tools/reference/nemochonk_golden.py SHARD1 SHARD2 PROMPTS_JSON OUT_FOLDER
tools/build.sh //tests/cards/... //tests/qwen4/...
# Speed and text: `ids` has token numbers. Planner's split, batch 512, context 4096.
tools/capped.sh 56G tools/write_nemo.sh IDS 128 plan 0 0 512 4096
# Greedy and perplexity against the reference (about an hour).
THREADS=8 tools/check_generation_nemo.sh
```

## The program (Milestone 6 and post-v1.0)
Default `--batch-size` is `1024` (`run-nemochonk.sh` uses `2048`, the most, and `run-muse-glimmer.sh` `512`); models live on NVMe under `/mnt/Models/hub`.
```sh
tools/build.sh //app:rattlenode
tools/capped.sh 28G bazel-bin/app/rattlenode -m MODEL-00001-of-00002.gguf -p "Hello" -n 256
tools/capped.sh 28G python3 tools/check_server.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf
tools/capped.sh 28G python3 tools/check_tools.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf
# Clients that leave, open streams, and refusals (about a minute; ITEMS=200 for Muse Glimmer, which reads more slowly):
tools/capped.sh 57G python3 tools/check_features.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf --ctx-size 32768
# The program without the server: conversations, files, pipes (under a minute on Qwen4):
tools/capped.sh 4G python3 tools/check_terminal.py bazel-bin/app/rattlenode    # `chat`, the line editor, the bars, `top` and the reports, without a model
tools/build.sh //tests/look:check && bazel-bin/tests/look/check                   # bars, charts, tables and shaped answers as text
bazel-bin/app/rattlenode demo top                                                 # to look at, with made-up numbers. Also: loading, answer, again, server, wait, fails, bench
tools/capped.sh 57G python3 tools/check_terminal.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf
# Damaged requests, here 400 of them:
tools/capped.sh 57G python3 tools/fuzz_server.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf 400
# Suffix-lookup speculative decoding (Qwen4 wrote a verbatim repeat at 91.1 tok/s on 2026-12-20 and 98.3 on 2026-12-21):
tools/capped.sh 28G python3 tools/check_server.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf --draft ngram --draft-k 4
# Muse Glimmer with its drafter:
tools/capped.sh 30G python3 tools/check_server.py bazel-bin/app/rattlenode MUSE.gguf --ctx-size 98304 --draft model --draft-model DFLASH.gguf
tools/capped.sh 28G python3 tools/check_server.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf --draft model   # Qwen4's own drafter
# Muse Glimmer's drafter lends its memory to long texts. BOTH=0 takes the real limit (about 20 minutes):
tools/capped.sh 30G python3 tools/check_lending.py bazel-bin/app/rattlenode MUSE.gguf DFLASH.gguf [CONTEXT [OPTIONS]]
# Settings for coding programs (context of 65,536 or more), and a model that doesn't fit, the watchdog and a hung step:
tools/capped.sh 40G python3 tools/check_setup.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf --ctx-size 65536
tools/capped.sh 40G python3 tools/check_steady.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf
```

Requests for memory while writing, on the cards and on the CPU (should be 0):
```sh
tools/write.sh tests/golden/greedy/ids 32 plan 0 0 32 4096 > /dev/null
ON=cpu tools/write.sh tests/golden/greedy/ids 32 plan 0 0 32 4096 > /dev/null
```

What is kept of earlier texts: what to keep, with a stand-in for the model, then whether a model gives the same scores after it went back
(`IDS` has two texts as token numbers, one a line; `ON=cpu` runs it without the cards). `tools/check_server.py` asks the server.
```sh
tools/build.sh //tests/reuse/... //tests/cards:back && tools/capped.sh 8G bazel-bin/tests/reuse/chats
tools/capped.sh 28G bazel-bin/tests/cards/back MODEL-00001-of-00002.gguf MODEL-00002-of-00002.gguf IDS 512 8192   # also marks that are taken while the cards read on
tools/capped.sh 30G bazel-bin/tests/cards/back MUSE_GLIMMER.gguf IDS 128 8192   # texts of 4,400 and 900 tokens, so that its sliding memory moves
```

Memory that long chats need holds experts before that (`engine/cards/src/elastic.rt`). `RATTLE_ELASTIC=0` turns it off, for comparison. `RATTLE_BRING=0` does
that for the experts that NemoChonk gets while the P100 works, and `RATTLE_TABLE_AHEAD=0` for reading Qwen4's lookup table ahead. The first only
works with the planner's split and a long context, so check it with one, with texts of different lengths (`logs/` isn't in git):
```sh
tools/capped.sh 40G bazel-bin/tests/cards/back MODEL-00001-of-00002.gguf MODEL-00002-of-00002.gguf IDS 1024 65536   # two texts of 8,000 tokens
CONTEXT=65536 BATCH=1024 tools/capped.sh 40G bazel-bin/tests/cards/check check MODEL-00001-of-00002.gguf MODEL-00002-of-00002.gguf IDS OUT   # reads the slots back
```
With 262,144 instead of 65,536, both cards share their memory between chats and experts. `TIMER=1` prints how long each part of a pass takes (the parts then wait for the cards). `WRONG=3` ends each pass with 3 wrong tokens that the model has to forget again (Qwen4, Muse Glimmer), with `SCORES=only`. `SCORES=only FEED=1` with `tests/cards:check` reads token by token as fast as
while writing, and leaves only `top.txt`, whose last column is the logarithm of the next token's probability.

Chats on the disk (`--cache-disk`) with a real model: known after a restart with another context, and the same answer as from reading everything again. The folder
must not exist, and is deleted at the end:
```sh
tools/capped.sh 58G python3 tools/check_disk.py bazel-bin/app/rattlenode MODEL-00001-of-00002.gguf NEW_FOLDER --batch-size 1024
```

Each form of the KV cache, first the card's code alone and then a whole model (`KV` is `f32`, `f16` or `q8_0`):
```sh
tools/build.sh //tests/gpu:kv //tests/cards:check && tools/capped.sh 4G bazel-bin/tests/gpu/kv
KV=f16 tools/capped.sh 40G ref/.venv/bin/python tools/check_qwen4.py bazel-bin/tests/cards/check MODEL_FOLDER tests/golden/qwen4 tests/golden/work_kv --final
```

## Muse Glimmer 1.5 (30B)
```sh
MODEL=/mnt/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
# CPU primitives + dual-GPU (sm_86 & sm_60) kernel parity + real-GGUF 52-layer smoke:
tools/build.sh //tests/muse_glimmer:test_muse_glimmer_cpu
tools/capped.sh 4G bazel-bin/tests/muse_glimmer/test_muse_glimmer_cpu --gpu-parity
tools/capped.sh 8G bazel-bin/tests/muse_glimmer/test_muse_glimmer_cpu --smoke "$MODEL"
# Tokenizer gate (inkling2 / GPT-4o pre-tokenizer, 46,922 texts):
tools/capped.sh 6G ref/.venv/bin/python tools/check_tokenizer.py bazel-bin/tests/tokenizer/tokens "$MODEL" inkling2
# Chat format against the GGUF's own template, 3,000 random conversations:
tools/capped.sh 6G ref/.venv/bin/python tools/check_chat_muse_glimmer.py bazel-bin/tests/chat/turns "$MODEL"
# Model gates on the cards. The official code's outputs (about 8 minutes, 7.3 GB), then ours (about 10 minutes, another 7.3 GB):
G=tests/golden/muse_glimmer     # its prompts.json was made by tools/reference/muse_glimmer_prompts.py from an older PROMPT.md
THREADS=16 tools/capped.sh 30G ref/.venv/bin/python -u tools/reference/muse_glimmer_golden.py "$MODEL" $G/prompts.json $G
BATCH=512 tools/capped.sh 30G ref/.venv/bin/python tools/check_qwen4.py bazel-bin/tests/cards/check "$MODEL" $G tests/golden/work_muse
# The NVFP4 file has other weights, so it needs outputs of its own: MODEL=...-NVFP4.gguf and G=tests/golden/muse_nvfp4 in both lines.
FEED=5 BATCH=128 tools/capped.sh 30G ref/.venv/bin/python tools/check_qwen4.py bazel-bin/tests/cards/check "$MODEL" $G tests/golden/work_muse   # 5 tokens at a time, as with drafts
tools/check_generation_muse.sh   # first 32 tokens and 10,000-token perplexity, about half an hour
# CLI & live HTTP/SSE server + ATEM strict tool-calling gate:
tools/capped.sh 36G bazel-bin/app/rattlenode -m "$MODEL" --raw --temp 0 -n 6 -p "The capital of Italy is"
tools/capped.sh 36G python3 tools/check_muse_glimmer_server.py bazel-bin/app/rattlenode "$MODEL" --ctx-size 4096   # on the cards; `--backend cpu` worked too with the UD-Q6_K_XL file
tools/capped.sh 36G python3 tools/check_tools.py bazel-bin/app/rattlenode "$MODEL"
tools/capped.sh 36G python3 tools/check_server.py bazel-bin/app/rattlenode "$MODEL"
```

## Fixed shapes, settings, chats, several models, pictures and vectors (2026-12-24)
Each script starts its own server, except where noted. `MODEL` is the first file of a model; further options of the program can follow.
```sh
tools/build.sh //app:rattlenode
tools/capped.sh 57G python3 tools/check_shapes.py bazel-bin/app/rattlenode MODEL        # every answer fits its shape, and the speed with and without
tools/capped.sh 57G python3 tools/check_requests.py bazel-bin/app/rattlenode MODEL      # the smaller fields of a request
tools/capped.sh 57G python3 tools/check_answers.py bazel-bin/app/rattlenode MODEL       # kept answers of the Responses form
tools/capped.sh 57G python3 tools/check_chats.py bazel-bin/app/rattlenode MODEL NEW_FOLDER   # saved chats; the folder is deleted at the end
tools/build.sh //tests/router/... && tools/capped.sh 4G python3 tools/check_router.py   # programs act as models
tools/capped.sh 57G python3 tools/check_models.py bazel-bin/app/rattlenode QWEN4_SHARD1 MUSE_GLIMMER.gguf   # two real models, and nvidia-smi
tools/build.sh //engine/pictures //tests/pictures:check && python3 tools/check_pictures.py bazel-bin/tests/pictures/check   # needs numpy, libturbojpeg, cjpeg
tools/build.sh //tests/sight:see && tools/capped.sh 16G ref/.venv/bin/python tools/check_sight.py bazel-bin/tests/sight/see MMPROJ [CARD]   # Qwen4's picture part against the official code
tools/build.sh //tests/sight:see_nemochonk && tools/capped.sh 16G ref/.venv/bin/python tools/check_sight_nemochonk.py bazel-bin/tests/sight/see_nemochonk MMPROJ [CARD]   # NemoChonk's
tools/build.sh //tests/sight:see_muse_glimmer && tools/capped.sh 16G ref/.venv/bin/python tools/check_sight_muse_glimmer.py bazel-bin/tests/sight/see_muse_glimmer MMPROJ [CARD]   # Muse Glimmer's
tools/capped.sh 58G python3 tools/check_seeing.py bazel-bin/app/rattlenode QWEN4_SHARD1 MMPROJ   # questions about drawn pictures and videos
# For NemoChonk add --thinks --no-video after MMPROJ, for Muse Glimmer --thinks.
tools/capped.sh 58G ref/.venv/bin/python tools/check_layout.py bazel-bin/app/rattlenode MODEL [MMPROJ]   # --chat-template and a picture's detail; prompts compared with transformers'
tools/build.sh //tests/embed:vectors && tools/capped.sh 16G ref/.venv/bin/python tools/check_embed.py bazel-bin/tests/embed/vectors MODEL TOKENIZER.json [CARD...]   # engine/embed against the official code
tools/capped.sh 45G python3 tools/check_beside.py bazel-bin/app/rattlenode MODEL EMBEDDING_MODEL RERANKER   # vectors and reranking of a whole server, also while the large model writes
```

## What a new model has to provide

`--steer` and `--when-refused auto` name no model. A new one needs these four things, and nothing in the switch has to be changed for it:

1. **What its layers write.** `Engine::read` shows the trace `hidden` (the state) after each block, and `mixer/out` and `ffn/out` if the parts are steered.
   Rows of several streams come one after the other, the last token's at the end.
2. **How it can be steered.** `Engine::frame` tells the architecture's name, the counts of blocks and numbers, and with `norms_parts` whether the state or
   what each part writes is changed. On the processor `Trace::change` does it, on the cards `attach`, `learn` and `steer`. With all strengths at 0, every bit
   stays as it was.
3. **Going back.** `mark`, `go_back`, `copy` and `put_back` give the same scores as before.
4. **A chat template** with answers that go on (`Speaker::continued`), so that a prompt can end where the answer begins and the model can be asked yes or no. If it says neither, it is asked once more behind an opening quote.

`bazel-bin/tests/serve/fits` tries the first three on five made-up shapes and plants faults that it has to notice. For a real model:
`tools/capped.sh 57G bazel-bin/tests/serve/fits cards ALL_SHARDS` or `fits cpu ALL_SHARDS`. If something is missing, `auto` says so and the answer comes as
it would have been.

## Other checks and tools
```sh
$PY tools/check_tokenizer.py bazel-bin/tests/tokenizer/tokens NEMOCHONK_SHARD1 gguf  # NemoChonk's tokenizer
$PY tools/check_chat_nemochonk.py bazel-bin/tests/chat/turns NEMOCHONK_SHARD1      # chat format against the GGUF's own template
$PY tools/check_web.py bazel-bin/tests/web/web      # the readers of JSON and HTTP
tools/capped.sh 4G python3 tools/check_router.py    # the server for several models, with programs that act as models (//tests/router/...), 8 s
tools/capped.sh 4G python3 tools/check_watch_parts.py   # the log, crash reports and the cards' numbers, without a model (//tests/watch:parts)
tools/capped.sh 6G python3 tools/check_page.py [--shots]           # the page in a headless Chromium, without a model (needs //tests/watch:parts)
tools/package.sh bazel-bin/app/rattlenode OUT_FOLDER   # the archive of a release with install.sh and SHA256SUMS. Refuses paths of this computer. Uploads nothing
tools/capped.sh 45G python3 tools/check_stats.py bazel-bin/app/rattlenode [NAME]   # the statistics (needs //tests/tally:sums and //tests/serve:beside, check_page.py the first too). With a name also with a real server
tools/capped.sh 6G python3 tools/check_web_settings.py bazel-bin/app/rattlenode   # settings and restart behind the page, with a tiny made-up model, no card
tools/capped.sh 6G python3 tools/check_pull.py bazel-bin/app/rattlenode       # downloads against a stand-in for Hugging Face that breaks, damages and refuses
tools/capped.sh 45G python3 tools/check_score.py bazel-bin/app/rattlenode MODEL.gguf 16384 PROGRESS.md "both=" "first=--gpu 0" "processor=--backend cpu"   # perplexity of a long text, computed in several ways
tools/capped.sh 6G python3 tools/check_settings.py bazel-bin/app/rattlenode   # models by name and the settings file, in a folder of its own, without a model
tools/capped.sh 45G python3 tools/check_servers.py bazel-bin/app/rattlenode [NAME]   # status, stop and logs. With a name such as qwen4 also with a real server
tools/check_openapi.py                              # is each path and request field of the code in engine/watch/src/openapi.json? Runs nothing
tools/capped.sh 40G python3 tools/check_watch.py bazel-bin/app/rattlenode [MODEL [OPTIONS]]   # the live page, numbers, logs, waiting times, crash report. Without a model only a part, 2 s
$PY tools/check_bad_models.py bazel-bin/app/rattlenode SHARD1 SHARD2 WORK_FOLDER   # damaged model files
$PY tools/check_greedy.py TEXTS_JSON GOLDEN_FOLDER WORK_FOLDER                     # the last step of the check_generation scripts
tools/check_unsloth.py [ADDRESS]                 # a running server through Unsloth's own client; run it with Unsloth's Python
tools/bench.sh [qwen4] [nemochonk]               # the CPU, each card and both, about 20 minutes
tools/gpu_speed.sh                               # the cards' matrix products on random blocks
ref/.venv/bin/python tools/make_classes.py       # writes engine/tokenizer/src/classes.rt again
ref/.venv/bin/python tools/make_grids.py [GGUF_PY_FOLDER]   # writes the IQ tables: engine/kernels/src/grids.rt and engine/gpu/shim/grids.h
```
`tools/explain_partings.py`, `explain_nemochonk.py`, `explain_kv.py` and `explain_kv_nemochonk.py` look for the reason where a run parts from the official code or
from an FP32 cache. Each says at its top which folders it takes. `tools/serve.sh` is the common part of the three run scripts.

Used once, for one question each: `tools/probe/router_margin.py` (how close a choice of experts was), `tools/probe/mxfp4_scales.py` (the scales in MXFP4 blocks),
`tools/probe/compare_m0.py` (passes over Milestone 0's 26 tokens). `tools/reference/nemochonk_prompts.py MODEL_SHARD TEXT_FILE OUT.json` makes NemoChonk's prompts, and
`tools/reference/muse_glimmer_ref.py --smoke MODEL.gguf` runs the reference for Muse Glimmer on one prompt.

## AnTT proof check
```sh
tools/check_antt.sh     # about a second, uses the antt that stage 0 of the bootstrap built
```

## Reference environment (test only, in `ref/`, not in git)
Python 3.12, torch 2.16.0+cpu, transformers at `6368664fd8ed7853c222ca878bb3210842a905a2`.

## CUDA
CUDA 12.9 refuses GCC 16. With `-ccbin gcc-14` the C++ library isn't linked, so use `g++-14`.
```sh
nvcc -O3 -Wno-deprecated-gpu-targets -ccbin g++-14 -gencode arch=compute_60,code=sm_60 -gencode arch=compute_86,code=sm_86 \
  -o /tmp/gpuprobe tools/probe/gpuprobe.cu
CUDA_DEVICE_ORDER=PCI_BUS_ID /tmp/gpuprobe
```

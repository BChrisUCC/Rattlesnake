# Plan for the public release

Written 2026-12-27 from commit `411c626` (branch `capy-2026-12-27`), which contained all finished work. It was merged into `main` the same day. On the evening of that day the owner accepted all recommendations, and the building began on `release-2026-12-27`: the work list says what is done.
Easier use, apps, statistics and the chat page are in `docs/EASE_PLAN.md`, which changes decisions 3, 6 and 7 and adds decision 11.
No model was loaded for it. Marks: **ran** = tried today, **read** = seen in the code only, **estimate** = calculated. Sizes: small, medium, large.

## 1. Summary
This summary is the state before the work began on 2026-12-27. Sections 4 and 5 say what is done since then.

**How far it is.** The engine is nearly ready, and what surrounds it is not. Chat, tool calls, pictures, saved chats and four kinds of interfaces work and have checks. But a stranger can't get that far today: there is no download, no way to say "run qwen4", no settings file and no license.

**The biggest obstacles**
1. **No install.** Building needs Rattle's own compiler (1.5 to 6 hours), CUDA 12.9 at a fixed path and files that aren't in git. The good news: the finished program is one file of 37 MB (5.5 MB packed) that needs only the NVIDIA driver and a Linux version from 2022 or later.
2. **The good settings are in the owner's scripts, not in the program.** Started directly, Qwen4 allows 8,192 instead of 262,144 tokens and doesn't use its drafter. Models are found only by full path.
3. **No permission to use it.** Without a license, nobody else may use or change the public code. Notices for parts taken from llama.cpp and Rattle are incomplete.

**Two faults found on the way**
- After a mistyped file name, the program prints its error and then crashes while it ends. It left a crash report in about 9 of 10 tries (ran), and twice the crash was visible.
- A card that the kernels aren't built for (RTX 20, RTX 50) is refused by `cards` and `doctor`, but not when a model is loaded (read). The user would get a bare CUDA error.

**Order:** repair and permissions, then names and good defaults, then download and first start, then the package. The first step brings the owner the repaired tool calls and clean errors, the second replaces the three run scripts.

## 2. Decisions for the owner

All settled as recommended (owner, 2026-12-27). Renting a card (4) and each upload stay separate decisions.

| # | Question | Choices and what they cost | Recommendation |
|---|---|---|---|
| 1 | Which license, and whose name in it? | **Apache-2.0:** same as Rattle, protects against patent claims. **MIT:** shorter, two licenses in the project. **GPL-3.0:** changes must stay open, but may clash with NVIDIA's part inside the program. The name can be your legal name or the one on GitHub | Apache-2.0, with the GitHub name |
| 2 | What is the command called? | **`rattlesnake`:** matches the project, though many other projects have that name, one of them also written in Rattle. **`rattlenode`:** free everywhere we looked, but doesn't match | `rattlesnake`. `rattlenode` goes on working |
| 3 | Which speedups are on? | **Settled on 2026-12-27:** everything is merged, and *turn* (NemoChonk +4.6%) is on by default. Still off: *follow* (changed files 117 to 137 tokens/s), *ahead* (first word after long tool work 9.0 to 0.24 s) | **Settled on 2026-12-28:** *ahead* is on for Qwen4. *Follow* stays off, since it slows ordinary text by about 4% |
| 4 | Which cards does the first release support? | **A: GTX 10, RTX 30, RTX 40.** Only two cards are really tested, so rent an RTX 4090 for an evening. **B: also RTX 50 and RTX 20.** Two more build targets, more tests and rent (a few dollars per card by listed prices). **C: only what you own** | A for the first release, B as the first update. You decide on renting |
| 5 | May the program download models from Hugging Face? | **Yes, only on `pull` or after a yes:** the promise "opens no outside connection" becomes "only when you ask for a download". **No:** users fetch 16 to 53 GB by hand | Yes. The server itself stays offline |
| 6 | Is there a chat page in the browser? | **No:** today's rule in `PROMPT.md`. **Small page:** about 400 to 700 lines, chats gone on reload. **Full page:** settings and models too, much more to protect | **Asked for on 2026-12-27:** an own small page in the first release, with a tab for all of the server's settings (`docs/EASE_PLAN.md`, 4.1 and 4.2) |
| 7 | May other computers use the server? | **No:** as today. **Yes:** needs a key, encryption, limits per user and an outside review first | No. The guide shows an SSH tunnel. On this computer, apps such as Jan can be let in by name (`docs/EASE_PLAN.md`, 3.4) |
| 8 | Which form and version number? | **Archive with an install script**, no root. **Docker, AUR, deb:** more forms to test. The program calls itself 1.0, and a local tag `v1.0` exists | Archive and script. Version `1.1.0`, called a research preview |
| 9 | Is the mail address in the commits meant to be public? | It is in every commit, most of them public already. **Hide it from now on** with GitHub's address, or **start a new repository** with one first commit, which is only cheap before the announcement | Hide it from now on, keep the history |
| 10 | Is a small model needed for ordinary PCs? | The smallest useful PC is an 8 GB card with 32 GB RAM (estimate). A model of 4 to 8 GB would reach far more people, but a new model family is large work in the engine | Not for the first release. Decide on it first afterwards |

## 3. How it will feel

The screens are sketches, and their figures are examples. What fits on such PCs is calculated, not tried (section 7).

### The newcomer's first day
A PC with an RTX 4060 and 32 GB RAM.
```
$ curl -fsSL https://<release page>/install.sh | sh
Checking this computer ... Linux, processor and NVIDIA driver are fine.
Downloading Rattlesnake 1.1.0 (6 MB) ... checksum is right.
Installed in ~/.local/share/rattlesnake. No root was needed. Start with:  rattlesnake

$ rattlesnake
Your computer:  RTX 4060 (8 GB), 32 GB RAM, 410 GB free disk
  1  Qwen4 35B        35 GB   recommended: fits, and is the fastest of the three here
  2  Muse Glimmer     18 GB   works, but slow: part of it runs on the processor
     NemoChonk 95B    53 GB   needs 64 GB RAM
Download Qwen4 from huggingface.co/unsloth now? License: Apache-2.0. [Y/n] y
  12.4 of 35.2 GB   98 MB/s   4 minutes left     (Ctrl+C stops, the next start goes on from here)
Checksums are right. Loading ... 6 s
Qwen4 is ready. Chats can have 65,536 tokens, the most that fits here.

> What can you do?
```
If a card isn't supported or nothing fits, it says so before any download, and names what is missing.

### The coding user
```
$ rattlesnake serve qwen4
Qwen4 is ready at http://127.0.0.1:8080/v1   (only for this computer, no key)
Longest chat 262,144 tokens.  Page: http://127.0.0.1:8080
Connect an app:  rattlesnake connect claude-code          Stop: Ctrl+C

$ rattlesnake connect claude-code
This would add 12 lines to ~/.claude/settings.json, and keep the old file as settings.json.before-rattlesnake.
All Claude Code sessions would then use this server.  Show them [s], write them [y], only print them [N]? y
Written. Test: question ok, tool call ok, stream ok.      Undo:  rattlesnake connect claude-code --undo
```

### The expert
```
$ rattlesnake config show qwen4
ctx-size     131072   settings file, line 14
draft        model    automatic: the model has its own drafter
threads      6        environment, RATTLESNAKE_THREADS
port         8080     automatic
$ rattlesnake run ~/files/my-qwen4.gguf "question" --temp 0 --ctx-size 32768     (all present flags work)
$ rattlesnake serve --background          (shows the systemd service, installs it after a yes)
```

### Commands
| Command | What it does |
|---|---|
| `rattlesnake` | First start, or a menu of your models. Without a terminal: the short help |
| `run MODEL ["question"]` | Chat, or one answer. MODEL is a name (`qwen4`, `muse-glimmer`, `nemochonk`) or a file. A missing model is offered for download |
| `serve [MODEL]` | The server. Without MODEL: the one used last. `--background` makes it a service |
| `list`, `info M`, `pull M`, `remove M` | Models on this computer, facts and license, download, delete after a yes |
| `connect APP` | Set up Claude Code, Codex, OpenCode and others. `--undo` takes it back |
| `config show`, `set`, `edit`, `reset`, `check` | The settings |
| `status`, `stop`, `logs` | What runs, end it, its last lines |
| `doctor`, `report` | What is wrong and how to fix it, one file for a bug report without prompts, keys or personal paths |
| `help [TOPIC]`, `--help-all`, `--version`, `uninstall` | About ten lines of help first, all flags on request |

Soon after the release: `remove`, `update` (until then, the install script updates) and `--background`.
`ls`, `rm`, `show` and `ps` work too, since Ollama's users type them. Each question has a flag that answers it (`--yes`, `--no`). Without a terminal, nothing is asked: the program stops and names the flag.
All present flags, `cards`, `model`, `check`, `setup`, `chat`, `service`, the `run-*.sh` scripts and the port 8080 go on working.

### What the program chooses by itself
- **Models:** its own list of three, with files, sizes, checksums and best settings. It looks in the Hugging Face folder first, so files of llama.cpp and others are used without a second copy.
- **Context:** the script's value (262,144, or 163,840 for Muse Glimmer), or the longest that fits. Today's `--ctx-size auto` can't do this: with free cards it gave Qwen4 32,768 (ran). Under 32,768, it says that coding programs need more.
- **Drafts, batch, threads, RAM for chats:** the values of today's scripts, less where the memory is short. Drafter and picture files are found beside the model.
- **Cards:** those that the kernels support. If none is left, it says "runs on the processor, about ten times slower" before it loads.

### The settings file
`~/.config/rattlesnake/settings.ini`, in the form that `--models` reads today. Order: flag, environment (`RATTLESNAKE_...`), model's section, all models, automatic.
```ini
# Rattlesnake's settings. A line without # counts. Everything else is chosen automatically.
# See what is used, and why:  rattlesnake config show

# long: the longest chats that fit (automatic).  fast: 65536 tokens, reads long prompts faster.
# small: 32768 tokens, no drafter, 1 GiB for earlier chats.
# use = long

# port = 8080
# Where new models are stored. Others are found in the Hugging Face folder too.
# models-folder = ~/.cache/huggingface/hub
# Give the cards back after so many minutes without a question (0: never).
# unload-after = 0
# Keep chats after a restart. They are stored unencrypted.
# keep-chats = no

[qwen4]
# ctx-size = 131072
# temp = 0.7
```

### The most important messages
| Today (ran, unless marked) | In the release |
|---|---|
| `can't open the model: CantOpen("qwen")` | `There is no model or file "qwen". Did you mean qwen4?  See: rattlesnake list` |
| The same for a cut file | `This file is cut off: 12.1 of 23.7 GB. Go on with:  rattlesnake pull qwen4` |
| `docter needs a value, or isn't known. See --help` | `Unknown command "docter". Did you mean doctor?` |
| `--gpu 7` gives `can't load the model: this isn't possible: a card` | `There is no card 7. Cards here: 0 (RTX 3060 Ti), 1 (Tesla P100)` |
| `a card failed with CUDA's error N` (read) | `The RTX 5080 isn't supported yet. Without a card, answers take about ten times longer. Go on:  --backend cpu` |
| `doctor`: `CUDA can't be used (error 35)`. A start says nothing (read) | `No NVIDIA driver answers. Install version 525 or later, then restart. 580 is tested` |
| `can't listen on port 8080: Address already in use` | `Port 8080 is taken by another program. Use another one:  rattlesnake serve qwen4 --port 8081` |
| `the cards have too little free memory. At least 3.8 GiB more ...` | The same good text, and the names of the programs that hold the cards |

## 4. Work list

**Lanes** can be built at the same time, each in its own worktree: **P** program (`app/`, `engine/aids`, `engine/router`), **C** cards (`engine/cards`, `engine/gpu`), **B** build and package (`tools/`, build files), **D** documents. Within a lane, one after the other.

### Stage 1: repair and permissions (must)
| # | What the user gets | Today, with evidence | Change | Size, lane, needs | Risk | Done when |
|---|---|---|---|---|---|---|
| 1.1 | All finished work in one place | Merged on 2026-12-27, except 02edf01 of `ahead` (documents and checks only) | Merge that too | small, - | low | `git log main..ahead-2026-12-26` is empty |
| 1.2 **done** | Permission to use it | No `LICENSE` ever. No MIT text for `muse_draft.cu` and `muse_drafter.rt`, no notice in `grids.rt` and `grids.h`, no Apache text for three proofs | `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, corrected file heads | small, D, decision 1 | lawyer's points in section 7 | Each source in the notices has its text |
| 1.3 **done** | Errors without a crash | `app/src/main.rt:472` asks CUDA in a thread while `stop` ends the program. This cause is likely, not proven | Start it after the file is known to be good, or wait for it | small, P | low | 100 starts with a wrong name leave no crash report |
| 1.4 **done** | Unsupported cards are left out, and told | `runs()` is only used in `aids/cards.rt:65` and `doctor.rt:52`, not in `arrange.rt:29` or `muse_glimmer_pass.rt:1325`. `main.rt:583` takes any CUDA error as "no card" | One filter for all, at most two cards, a line about the processor | small, C then P | medium: the filter sits before all loading | Test with made-up cards. Later a real RTX 20 or 50 |
| 1.5 **done** | Errors in words | `main.rt:555` prints debug text. `doctor` and `model` know the reasons | Use their texts. Exit code 1 from `doctor` if something is bad | small, P | low | All messages of section 3 in a test |
| 1.6 **done** | No false hints | `serve.sh:24` promises `HOST=0.0.0.0`, which the program refuses. `README.md:117` is wrong about drafts. Four `*.bak-*` files are public | Correct and delete. `check_docs.py` expects those files, so change it too | small, D | none | `check_docs.py`, and a search for the texts |
| 1.7 **done** | Answers known to be right | No score comparison of Qwen4 past 8,192 tokens since its reading changed. NemoChonk's tool calls never scored. One card alone not checked since 2026-12-19 | Run these three checks on the merged program | medium, needs the cards | could find a fault: that's the purpose | Results in `PROGRESS.md` |

### Stage 2: names, defaults and settings (must). It replaces the run scripts for the owner
| # | What the user gets | Today, with evidence | Change | Size, lane, needs | Risk | Done when |
|---|---|---|---|---|---|---|
| 2.1 **done** | `run qwen4`, `serve qwen4`, `list`, `info` | Refused as unknown (ran) | A catalog in `engine/aids`: three models, files, sizes, checksums, license, defaults. Picture files are in the same Hugging Face folders (`mmproj-*.gguf`). Finds files in the Hugging Face folder, own folder and by path | medium, P, 1.5 | low | All three start by name, and a file by path |
| 2.2 **done** | Best speed without settings | Defaults only in `run-*.sh` | Options know "not set" (`main.rt:138-400`). Values by model, context by what fits | medium, P, 2.1 | medium: touches all flags | `--show-plan` by name equals that of the scripts on this PC. A small RAM limit gives a smaller context |
| 2.3 **done** | One settings file | Only `--models FILE` | Extend `engine/router/src/settings.rt`. `config` commands | medium, P, 2.2 | low | Each source wins in the right order, and a wrong line is named |
| 2.4 **done** | `status`, `stop`, `logs`, `--version` | None. Version is a fixed "1.0" (`main.rt:447`) | A file with the process number, a signal, version with commit and date | small, P | must never end a foreign process | Start, status, stop, twice |
| 2.5 **done** | Short help and "did you mean" | One text of about 110 lines | Topics. The shell completions are made from this text, so test them | small, P | low | Completion tests, five typing mistakes |
| 2.6 **done** | It says what it is doing | Nothing on the screen while loading (read) | Progress for loading and long prompts | small, P | low | Nothing silent for over 2 s |
| 2.7 **built** | `serve` with all models, loaded on request, and `unload-after` for one model | The router exists, but NemoChonk never ran in it | `serve` always goes through it. The website's settings need this | medium, P, 2.3 | a second program in between | `check_models.py` with all three |

### Stage 3: download and first start (must)
| # | What the user gets | Today, with evidence | Change | Size, lane, needs | Risk | Done when |
|---|---|---|---|---|---|---|
| 3.1 **done** | `pull qwen4` | Nothing. Rattle has no encryption for web connections and can't start programs, but the router's C code can | Start `curl`. Resume, compare SHA-256 (Hugging Face gives it), check free space first, show progress. Pinned file versions, shared folder layout | large, P, 2.1, decision 5 | Hugging Face changes its pages. Keep the by-hand way | Break off at half, go on, damage a byte: it is noticed |
| 3.2 **done**, with estimates instead of the planner | The guided first start | `which model? See --help` (ran) | Joins `doctor`, the plan and `pull`. The plan must also work for a model that isn't there yet, and for the processor alone | medium, P, 3.1 | A wrong recommendation costs 35 GB. So a cautious one | Made-up PCs give the right advice |
| 3.3 **done** | `connect claude-code` writes and tests | `setup` prints for 7 programs, `--check` tests | Write Claude Code's JSON with backup and undo. The others: print, then test | medium, P, 2.1 | harms a foreign file: backup, and refuse if it can't be read | Connect, undo: the file is as before to the byte |
| 3.4 **done** | A `doctor` that fits any PC | RAM needs are fixed numbers from this PC (`doctor.rt:15`) | Ask the planner, add the fix to each line. Explain locked memory, which most Linux versions limit | small, P, 3.2 | low | Plans for 4 made-up PCs |

### Stage 4: package and public page (must)
| # | What the user gets | Today, with evidence | Change | Size, lane, needs | Risk | Done when |
|---|---|---|---|---|---|---|
| 4.1 | A build that can be repeated | `logs/`, `ref/bin/bazel`, fixed CUDA and g++ paths, the lock file isn't in git | A container with fixed versions. Rattle at `3237c1496`, its compiler kept with its checksum | medium, B. Can start now | Build time from nothing isn't known | Two clean builds pass the checks |
| 4.2 **done**, tried in Debian 13 and on this computer | Install, update, uninstall | Nothing | `.tar.xz`, script and `SHA256SUMS`. It checks Linux, processor, driver. Keeps the version before. Uninstall asks about models and chats | medium, B, 4.1, 2.4 | **Never `strip` the program: it then crashes (ran)** | Clean containers of 7 Linux versions |
| 4.3 | It says honestly which cards work | Only an RTX 3060 Ti and a Tesla P100 were ever used | A test pack without a model (kernels against exact math), then one rented RTX 40. A GTX 10 from a volunteer | medium, C and B, decision 4 | A fault on other cards | Test pack passes. Until then: "should work" |
| 4.4 **front page done** | A page that a newcomer understands | `README.md` has 324 lines | One page, then guides for models, settings, apps, problems, building. Logs and plans to `docs/dev/` | medium, D, stages 2 and 3 | broken links: one commit, `check_docs.py` adapted | A stranger follows it (section 6) |
| 4.5 | Honest speeds | No current number for one card alone | Measure each model on one card and on two, and RAM, with the finished program | small, needs the cards, 4.1 | none | Table with settings and hardware |
| 4.6 (paths **done**) | Safe bug reports | Crash reports hold full paths, often with the login name | `report` and crash files shorten paths. Issue forms, private security reports on GitHub, change log | small, P and D | low | A report with a planted name doesn't show it |
| 4.7 | Checks on GitHub | None | Documents, notices, and starting the finished package. Building there isn't possible (16 GB RAM, 6 hours). Never a runner on the owner's PC | small, B | none | A planted mistake is found |

### Should have, soon after
| What | Why | Size |
|---|---|---|
| RTX 50, then RTX 20 and GTX 16 | New PCs have RTX 50. CUDA 12.9 can build for them, about 22 MB more. The compile wasn't tried | small to build, medium to test |
| `serve --background`, `update`, `remove` | Printed by hand today, or missing | small each |
| A known-answer check after installing | On an untested card, wrong numbers look like a bad model | small |
| Named choice `fast` for NemoChonk with `--prefer-loaded` | 47.5 to 53.5 tokens/s, but answers can't be repeated. Must be said | small |
| AUR, then Docker | Asked for by experts. Docker needs the server to listen inside the container | small, medium |

### Later
A small model for ordinary PCs (decision 10), several answers at once, short questions before long ones, models larger than the RAM, access from other computers, measuring the speed of unknown cards.

## 5. Feature table

"Finished" always means: on the owner's two cards. Proofs are in `PROGRESS.md` and the named tools, and weren't repeated.

| Feature | State | Proof, or what is missing |
|---|---|---|
| Right answers from the three models | Finished | v1 gates, Muse Glimmer again on 2026-12-27, and 1.7 |
| One card, or none | Partly | Speeds of 2026-12-19. Muse Glimmer on one card never recorded. Without a card: no pictures, saved chats or own drafters |
| Placement, lending memory, long prompts | Finished | `check_plan.py`, `tests/cards:back` |
| Drafts | Finished, on by default with a model's name | `check_server.py`, `check_lending.py`. 2.2 |
| Automatic context | Finished with a model's name | 2.2. `--ctx-size auto` alone stays too short for Qwen4 and NemoChonk |
| Chats kept in RAM, on disk, saved by name | Finished | `check_disk.py`, `check_chats.py` |
| Sampling, fixed answer shapes | Finished | `check_sampling.py`, `check_requests.py`, `check_shapes.py` |
| Tool calls | Partly | Work with all three. Right ones: Qwen4 27 of 33, Muse Glimmer 30 of 33, NemoChonk 31 of 33 |
| Pictures | Finished | `check_seeing.py`. Needs the file's path until 2.1 |
| Video | Partly | Frames only, not NemoChonk |
| OpenAI, Anthropic | Finished | `check_server.py`, 44 of 44 |
| Ollama's form | Partly | No download or delete through it |
| Vectors and ranking | Finished | `check_embed.py`. Tried beside Qwen4 only |
| Several models | Partly | `check_models.py` without NemoChonk. Needs a file written by hand |
| Set-up of coding programs | Partly | Only Claude Code has a recorded run |
| Terminal chat, live page, logs, crash report | Finished | `check_terminal.py`, `check_watch.py` |
| `doctor`, `cards`, `model`, completions | Finished | `tests/aids`. Limits: 1.5, 3.4 |
| Install, names, download, first start, settings, short help, version | Finished, not published | Stages 2 to 4. A whole model with `pull` wasn't tried |
| Page in the browser, statistics | Finished | `docs/EASE_PLAN.md`, `check_page.py` |
| License, guides | Finished | 1.2, 4.4 |
| Checks on GitHub, forms for reports | **Missing** | 4.6, 4.7 |

**Options that are off**
| Option | For the release |
|---|---|
| `--draft model` | On for Qwen4 (about 80 to 101 tokens/s), and for Muse Glimmer if its file is there |
| `RATTLE_FOLLOW`, `RATTLE_AHEAD` | `RATTLE_AHEAD` is on since 2026-12-28 (0 turns it off). `RATTLE_FOLLOW` stays off: ordinary text gets about 4% slower |
| `RATTLE_TURN` | On since 2026-12-27: its accuracy check passed |
| `--prefer-loaded` | Stays off: faster, but the same question can get another answer |
| `--starts`, `--cache-disk` | Stay off: they store text unencrypted. `keep-chats = yes` turns on both |
| `--close-thoughts`, `--note-repeats` | Stay off: no measured gain |
| `RATTLE_SHARED_DRAW` | Stays off: about 3%, one run |
| `RATTLE_KEEP`, and the steps for `RATTLE_FILL` and `RATTLE_TAPES` in `runlist.sh` | Remove: no gain |
| Other `RATTLE_...` switches | For tests only. The log names each one that is set |

**Left out of the first release**
| Feature | Why |
|---|---|
| Windows, macOS, AMD, ARM | Rattle only makes programs for x86-64 Linux. Windows through WSL2 is untested |
| Several answers at once | Large change in all three models. The page says: one answer at a time |
| Other model families | Decision 10 |
| Several models loaded, safetensors, LoRA | Each model nearly fills a PC, and GGUF files exist for all three. Nobody asked for an adapter |
| Web search, documents, MCP | The apps in front do this |
| Desktop app, speech, making pictures | Too large, or no model here does it |

## 6. Release test

Someone who doesn't know the project follows the public page on a clean computer. Nobody helps. Each line is pass or fail, and one fail stops the release. Lines with * can be tried in a container or with made-up hardware.

| # | Step | Pass |
|---|---|---|
| 1 | From the page to the first answer | One install step, one command, no file edited, no path typed |
| 2 | Stop at half of the download, start again | Goes on, checksums right |
| 3 | Chat, ask about a picture, end | Without looking anything up |
| 4 | Serve, connect Claude Code, let it change a file, undo | Works, and its settings are as before |
| 5 | Change the context, restart | Kept, and `config show` says from where |
| 6 | Change to a second model, stop from another window | Works, the cards are free afterwards |
| 7 | No card*, unsupported card*, driver too old | Says which, and what to do. No CUDA number alone |
| 8 | One card of two | Works, and a plan is shown |
| 9 | Too little RAM*, card memory or disk* | Refused before loading or downloading, with what is missing |
| 10 | Missing, cut, damaged or wrong file* | Four different messages, each with its fix |
| 11 | Port taken*, cards busy | Names the other program or another port |
| 12 | Wrong command, wrong setting* | "Did you mean", or the line number |
| 13 | Update from the version before, and back | Settings and saved chats still work. First release: from a test version |
| 14 | Uninstall* | Only what the user wanted to keep is left |
| 15 | `report` after a crash* | No name, prompt or key in it |
| 16 | Package on Ubuntu 22.04, 24.04, 26.04, Debian 12 and 13, Fedora, Rocky 9* | Starts, `doctor` and `--version` work |

Before that, on the owner's PC: all proofs, `check_server.py`, `check_tools.py` and the accuracy gates with each model, using the packaged program.

## 7. Not checked

| What | How to find out |
|---|---|
| Any card but the RTX 3060 Ti and Tesla P100. That GTX 10 and RTX 40 work follows from NVIDIA's rule for built code | 4.3 |
| Whether the kernels compile for RTX 20 and RTX 50 | One build |
| Memory needs on other PCs: 8 GB card and 32 GB RAM for Qwen4 with 65,536 tokens, 64 GB RAM for NemoChonk, a 16 GB card for all of Muse Glimmer. Calculated with the planner's own test, not run | Plans with a card limited in memory, then a real PC |
| Whether a long context slows writing on one 8 GB card more than on two cards | 4.5 |
| Drivers older than 580. By NVIDIA's rule 525 is enough | A rented PC |
| Other Linux versions. Only Debian 13 was tried, in a container without a card | 4.2 |
| What a processor without AVX2 does. It probably crashes before `doctor` can speak, so the install script checks it | An emulator |
| Time and disk space of a build from nothing, and whether two builds are equal | 4.1 |
| The live page in a browser, six of the seven programs of `setup`, WSL2 | By hand |
| Whether the trademark registers have the name | Search in the US and EU registers |

**For a lawyer, if the owner wants to be sure:** rights in code written largely with AI. NVIDIA's terms allow shipping its runtime part (`libcudart_static.a`), if our terms fit theirs. Notices for Rattle's and Rust's libraries inside the program. The JPEG reader, which follows libjpeg.
**Model licenses, to be shown before a download:** Qwen4 is Apache-2.0. NemoChonk needs a separate agreement with Mistral for offering it as a service or for very large companies. Muse Glimmer is Apache-2.0 with a usage policy of Meta. The wording must be read again at the source before it is quoted.

**Safety that stays as it is:** the server listens only on this computer, sends nothing out and needs no account. The page must say plainly that Rattle and its proofs are an unaudited research preview, that the proofs don't cover the card kernels, and that other accounts on the same computer can use the server unless a key is set.
**Support:** one person, best effort, no promised answer time. Small corrections are welcome, larger changes after an issue. This stands in `CONTRIBUTING.md`.

Other engines were compared on 2026-12-27 from their own pages: [Ollama](https://docs.ollama.com/cli.md) (`run`, `list`, `launch`), [LM Studio](https://lmstudio.ai/docs/cli) (memory estimate before loading) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/README.md) (install without root, shared Hugging Face folder, built-in chat page). Taken over: names, install without root, shared folder, one command to connect an app. Avoided: a small context that silently drops text, a service installed without asking, downloads without a checksum.

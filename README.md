# Rattlesnake

Talk with large language models on your own computer: in the terminal, in the browser, or with your apps. It is made for one or two NVIDIA cards that are too small for
the whole model. The parts that a model uses most lie on the cards, and the processor computes the others. Nothing leaves the computer.

```
rattlesnake                        shows which models fit this computer, gets one if you say yes, and starts it
rattlesnake run qwen4              talk with a model
rattlesnake serve qwen4            the same in the browser, http://127.0.0.1:8080, and for apps
```

**This is a research preview.** It is written from scratch in Rattle and CUDA. The readers for model files, JSON and HTTP and the checks before each kernel are proved. The numbers are only tested,
and Rattle itself is an unaudited preview. `TRUST.md` says what is proved, and `SECURITY.md` what the server protects against.

## What you need
- Linux on an x86-64 processor with AVX2, with glibc 2.38 or newer: Ubuntu 24.04, Debian 13, Fedora 39, Arch and others.
- An NVIDIA card with a driver from version 525 on. Only an RTX 3060 Ti (8 GB) and a Tesla P100 (12 GB) were ever used. GTX 10, RTX 30 and RTX 40 should work, and other cards are left out with a message.
  Without a card, models run on the processor alone, which is slow.
- Room for a model:

| Name | Model | Download | RAM | Good for |
|---|---|---|---|---|
| `qwen4` | Qwen4 35B A3B | 35 GB | 32 GB | the best start: fast, with pictures and tools |
| `muse-glimmer` | Muse Glimmer 1.5 30B | 18 GB | 16 GB, if two cards with 20 GB together hold it | the smallest. Slow where it doesn't fit on the cards |
| `nemochonk` | NemoChonk Nano 95B | 53 GB | 64 GB | the largest |

Other models are refused. Other GGUF files of these three work too, see [the guide](docs/GUIDE.md).

## Install
There is no release to download yet. Until then, build it (`docs/BUILD.md`), and install the archive for your user, without root:
```sh
tools/package.sh bazel-bin/app/rattlenode out
out/install.sh out/rattlesnake-linux-x86_64.tar.xz
```
`install.sh --back` returns to the version before, and `install.sh --remove` takes the program away, but no models, chats or settings.

## Start
```sh
rattlesnake pull qwen4                      # gets the model from Hugging Face, and compares its checksums. Ctrl+C stops, and the same command goes on
rattlesnake run qwen4                       # a conversation. /help shows its commands
rattlesnake serve qwen4                     # open http://127.0.0.1:8080
rattlesnake status                          # what runs, how fast, and the memory it takes
rattlesnake stop                            # ends it, and gives the cards back
rattlesnake doctor                          # if something doesn't work
```
Models that are here already are found in Hugging Face's folder, or in one that you name: `rattlesnake config set models-folder FOLDER`.
Or point to a file: `rattlesnake serve --model /path/to/model.gguf`.
The best settings for a model are chosen by themselves. `rattlesnake help` shows more, and `rattlesnake help WORD` what has to do with a word.

## Your apps
The server speaks the forms of OpenAI, Anthropic and Ollama. The page's tab "Connect" has the steps for each app, and so has the terminal:
```sh
rattlesnake connect claude-code             # writes the settings into Claude Code's file. connect --undo claude-code takes them back
rattlesnake setup zed                       # also codex, opencode, continue, aider, cline, unsloth, open-webui, jan and openai
```
Only this computer can reach the server.

## Settings
```sh
rattlesnake config                          # all settings, and where each comes from
rattlesnake config set qwen4 temp 0.7       # for one model
rattlesnake config set use fast             # for all: long (automatic), fast or small
```

## How fast is it?
Tokens a second with both cards named above, an Intel processor with 8 fast cores and 64 GB of RAM, measured from 2026-12-23 to 27 without drafts (`docs/BENCHMARKS.md`):

| | Qwen4 | NemoChonk | Muse Glimmer |
|---|---|---|---|
| Writing after a short prompt | 83 | 52 | 25 |
| Reading 8,000 tokens | 764 | 524 | 287 |

A second question in the same chat only reads what is new. One card alone is slower.

## More
| | |
|---|---|
| [The whole guide](docs/GUIDE.md) | all commands, options, the server's addresses, pictures, several models, drafts, logs |
| [Building it](docs/BUILD.md) | Rattle, CUDA, proofs and checks |
| `SECURITY.md`, `TRUST.md` | what is protected, and what is proved |
| `PROJECT.md`, `PROGRESS.md` | how it is built, what was measured, and what is left |

`engine/` has the parts, `app/` the program, `tests/` and `tools/` the checks, and `AGENTS.md` the rules for work with AI.

## License
Apache-2.0 (`LICENSE`). Work of others: `THIRD_PARTY_NOTICES.md`.

# Plan for easier use, apps and statistics

Written 2026-12-27 from `main` at `cf76c09`. It adds to `docs/RELEASE_PLAN.md`. The owner's answer of the same day is worked in: no speed card, and the website can change every setting of the server. On the evening of that day the owner accepted all recommendations, and the building began: section 5 says what is done. No model was run for the plan: what is said about today was read in the code, and what is said about other programs in their sources or documents. Screens are sketches with made-up figures. Sizes (small, medium, large) are estimates.

## 1. Summary

- **Much is there and isn't shown.** The program counts read, known and written tokens, times, accepted drafts and hits of experts for every answer. The terminal chat drops these numbers, and nothing is kept after a restart.
- **Most apps should work already.** Unsloth Studio connects as type llama.cpp and shows the server's own speeds. Four small gaps remain (3.1 to 3.3, and Jan in 3.4). One of them breaks Unsloth's "Continue" button.
- **The chat page is the largest piece**, but the server needs nothing new for it, not even to go on with an answer after the page is reloaded. Its settings tab does need new work: about 70 options, a settings file and a safe way to change it (section 5).
- **Do first:** the line of numbers under each answer, progress while loading and reading, and the small gaps for apps. They are small and the owner sees them every day.
- **The price:** the first release gets 22 more items, most of them small. The chat page, its settings tab, the statistics and the loading screen are the four that could delay it. If it should come sooner, the page moves to the first update.
- **What could set it apart:** saying in words why an answer was slow, and energy for each answer. A short search found energy for each answer in no other product.

## 2. Decisions

All settled as recommended (owner, 2026-12-27).

| # | Question | Recommendation |
|---|---|---|
| 6 (changes) | The chat website is now asked for. Own page, or llama.cpp's? Theirs (MIT) has far more functions, but also a large foreign program, and it probably needs looser page rules | **Own small page with a settings tab, in the first release.** The rule "no other Web UI" in `PROMPT.md` is then changed. "No TUI" too, if `top` (2.4) is built |
| 3 (partly settled) | Everything is merged, and *turn* is now on for NemoChonk | Open are only *follow* and *ahead*, as recommended before |
| 7 (one addition) | Jan is refused because it names itself as the sender (`Origin`). May an app be let in by its exact name? | **Yes, by `--allow-origin NAME`, with none allowed at the start.** Other computers stay locked out |
| 11 (new) | What is stored without asking? | **Chats of the page: in the browser**, unencrypted, with "temporary chat" and "delete all". **Terminal chats: only after `/save`. Numbers without any text: yes**, for `stats`, and they can be turned off |

## 3. Features, ranked

**Use** is 1 to 5, for newcomers and the owner together. **When:** R = first release, U = first update, L = later. Within a table, the best relation of use to effort comes first.

### 1. Terminal chat
| # | What you get | Today | Use | Size | When |
|---|---|---|---|---|---|
| 1.1 **done** | **A line of numbers under each answer** (section 4) | `main.rt` throws away the times at the end of an answer, `remote.rt` ignores them | 5 | small | R |
| 1.2 **done** | **Progress** while a long prompt is read, with the time left | The events come (`Event::Reading`) and are skipped | 5 | small | R |
| 1.3 **done** | `/help`, `/retry`, `/think LEVEL`, `/set temp 0.7`, `/system TEXT`, `/stats`, Tab for commands and file names | `/new`, `/back`, `/image`, `/quit`. An unknown command goes to the model as text | 5 | small | R |
| 1.4 **done** | `/file PATH` puts a text file into the message | Only `-f` at the start | 4 | small | R |
| 1.5 **done** | Pictures also in `chat` with a running server | "pictures only go with --chat" | 3 | small | R |
| 1.6 **done** | `/save NAME`, `/load NAME`, `/chats`, `/export FILE.md` | Only the server keeps chats, for clients | 4 | medium | U |
| 1.7 **done** | Bold text, lists, tables and coloured code | Plain text. Ollama and llama.cpp print it plain too | 4 | medium: text comes in pieces | U |
| 1.8 **done** | `/copy` for the last answer or its code, `/edit` for an own editor | None | 2 | small | U |

### 2. Loading, numbers and reports
| # | What you get | Today | Use | Size | When |
|---|---|---|---|---|---|
| 2.1 **done** | **Loading screen**: what is read, how far, where the model goes | Silent until it is loaded, then a table in bytes with up to 11 digits | 5 | medium: each of the three models has to tell how far it is | R |
| 2.2 **done** | **"Why was that slow?"** in one line of words | The facts exist: waited, read again, room for experts, swap | 5 | small to medium | R |
| 2.3 **done** | `status`: model, address, memory on cards and in RAM, chats, speed now | `/numbers` has it all, no command shows it | 4 | small | R (is 2.4 in the release plan) |
| 2.4 **done** | `top`: the same live, with curves, in the terminal | Only the page in the browser | 3 | small to medium | U |
| 2.5 **done** | `stats`: today, week, all time, by model, records, time saved by known text | 5 minutes of history, lost at the end | 5 | medium | R |
| 2.6 **done** | `bench MODEL`: three text lengths, three runs, and a comparison with the last time | `--bench` needs files with token numbers. `tools/report.sh` does it for the owner | 4 | medium | U |
| 2.7 **done** | **Energy**: watt-hours for each answer, tokens for each watt-hour, costs if a price is set | The cards' power is asked each second while the page is open, else every 10 | 3 | small. Only the cards: Linux usually lets only root read the processor's | R |
| 2.8 | A sound or message when an answer took over 30 s | None | 2 | small | U |

### 3. Apps and API servers
| # | What works afterwards | Today | Use | Size | When |
|---|---|---|---|---|---|
| 3.1 **done** | **"Continue" in Unsloth Studio** and Open WebUI | Both send two fields that get status 400 (`wishes.rt`), though the server can continue answers | 5 | small | R |
| 3.2 **done** | **Tools in Zed, all levels of thinking in Unsloth Studio** | `/props` lacks `chat_template` and `chat_template_caps` | 5 | small. Unsloth then repairs tool calls by the template, so run `check_unsloth.py` after it | R |
| 3.3 **done** | Cherry Studio and Chatbox know how long a chat may be | `/v1/models` has two other names for it, not `context_length` | 3 | small | R |
| 3.4 **done** | **Jan** can connect | Refused with 403, since only pages of this computer pass | 3 | small, decision 7 | R |
| 3.5 (`setup` for Unsloth Studio, Open WebUI, Jan and Zed **done**, `connect` writes for Claude Code) | `connect` also for Unsloth Studio, Open WebUI, Jan, Zed, VS Code, Goose and Roo, and a list of tested apps | `setup` knows seven programs, one with a recorded run | 4 | small each | R: the first four |
| 3.6 | Open WebUI and others in Docker | A container can't reach the server. On Linux, Docker's `--network host` solves it without a change here | 4 | small: a guide and one test | R |
| 3.7 | Unsloth Studio with very many tools (`chat_template_kwargs.tools`) | Refused | 2 | medium | U |
| 3.8 | llama-swap in front | Probably refused: it passes on its own port in `Host` | 2 | small, touches the protection | L |
| 3.9 | Web pages from elsewhere that ask directly (CORS) | No | 2 | medium, touches the protection | L |

### 4. The chat website

The design, with a clickable version, is in [WEB_DESIGN.md](WEB_DESIGN.md).

| # | What you get | Today | Use | Size | When |
|---|---|---|---|---|---|
| 4.1 **done** | **Basic page**: answers as they are written, stop, thoughts folded, code blocks with "copy", new chat, list of chats, edit and ask again, pictures and text files, level of thinking, system text, numbers under each answer | The live page shows only the server | 5 | medium to large, about 900 to 1,300 lines | R |
| 4.2 **done** | **Settings tab: every option of the server**, with search, plain explanations, today's value and where it comes from | None. Options are only flags, or lines in the file of `--models` | 5 | large | R |
| 4.3 **done** | An answer goes on if the page is reloaded | The server can do it: `/v1/responses` with `background`, and `starting_after` | 4 | small, with 4.1 | R |
| 4.4 **done** | "Connect an app" with address, model name and ready texts | None | 4 | small | R |
| 4.5 **done** | Change the model on the page | `/models/load` exists with `--models` | 4 | small, comes with 4.2 | R |
| 4.6 | Search, rename, export and import of chats | - | 3 | small | U |
| 4.7 **done** | **Statistics page** (asked for by the owner): use, speeds, waiting and its causes, energy, records, and whether a changed setting helped. See [WEB_DESIGN.md](WEB_DESIGN.md), section 4 | The live page has the last 5 minutes | 5 | medium | R |
| 4.8 | Two answers side by side, or colours for how sure the model was of each word | `logprobs` exist | 2 | medium | L |

**Left to other apps:** search in own documents, web search, running code, MCP, voice, accounts. Unsloth Studio and Open WebUI do these, and they connect.

## 4. Main screens

**Loading**
```
$ rattlesnake run qwen4
Qwen4 35B   ━━━━━━━━━━━━━━━━━━━━━━━╸━━━━━━━   24.6 of 32.8 GB   5.1 GB/s   2 s left

  RTX 3060 Ti   ██████████████████░░   7.1 of  8.0 GB   blocks 0 to 17
  Tesla P100    ██████████████████░░  10.9 of 12.0 GB   blocks 18 to 47, drafter
  RAM           ███████░░░░░░░░░░░░░  21.0 of 64.0 GB   other experts, earlier chats

Ready in 6.4 s. Chats can have 262,144 tokens.  /help shows the commands, Ctrl+D ends.
```

**An answer.** The second line only comes if there is something to say, and the words follow from counted facts.
```
> /file src/parse.c  Why does this crash?
  reading  ━━━━━━━━━━━━━━╸━━━━━   22,400 of 31,200 tokens   5 s left

  The loop runs one step too far: ...

  412 tokens   82 tokens/s   first word 14.1 s   1% known   drafts 71% right   chat 12% full
  Slow start: the file was new, so 31,000 tokens had to be read. The next question starts at once.
```
Other such lines: "waited 4.2 s for another answer", "the app changed the start of the chat, so 18,000 tokens were read again", "the memory is short: 1.2 GB are in swap", "61% of the experts were on the cards, usually 80%".
`/stats` shows everything about the last answer, and `/set numbers off|short|all` chooses the line.

**`rattlesnake stats`**
```
            answers   written   read     known   tokens/s   first word   energy
Today           48     31,204   212 k     87%     81.6         0.4 s     0.03 kWh
This week      310    204,900   1.9 M     84%     79.8         0.5 s     0.19 kWh
                                                          (times: the middle value)
Writing, 7 days   ▃▅▂▇█▄▆      Known text saved 12 minutes of reading this week.
Fastest answer 126 tokens/s (Qwen4, Tuesday).    Only numbers are stored, no text.  Delete: stats --clear
```

**`rattlesnake bench qwen4`** prints reading speed, writing speed and first word for the three lengths, each with the change since the last run.

**The website:** on the left the chats and "new chat". In the middle the chat with the folded thoughts, and the same line of numbers under each answer. On top the model, how full the chat is, and four tabs: Chat, Server (today's live page), Settings, Connect an app. On a phone, the list is behind a button.

**The settings tab**
```
Search: [ context            ]          Model: Qwen4 35B       [ Undo ]  [ Save and reload the model ]

Longest chat          [ 131,072 ]   was 262,144, automatic         needs a reload, about 7 s
  Longer chats take more memory. This saves 4 GB of RAM.
Creativity (temp)     [ 0.7 ]       from the model file            counts from the next answer
Port                  [ 8080 ]      automatic                      counts after the next start
Fits: 7.0 of 8.0 GB, 9.8 of 12.0 GB, 17 GB of RAM
```

## 5. How it is built

- **One line, three places.** One function in a shared crate makes the numbers and the sentence of 2.2 from the facts of an answer. Terminal, `chat` and page use it, so that they never disagree. Its rules are tested with made-up facts, without a model.
- **Storage of 2.5:** one line of numbers for each answer in `~/.local/state/`, only readable for the user, at most 64 MiB. Model, time, counts, energy, and the name of the app's program, which the statistics page needs to compare apps. Never text, names of chats, addresses or paths.
- **Colours** only in a terminal, never in a pipe. `NO_COLOR` and `--plain` turn them off. `--json` for `status`, `stats` and `bench`.
- **The page** keeps today's strict rules: no code from elsewhere, and text of a model never becomes HTML. Pictures need one more permission, for the browser's own memory (`blob:`). Another program on this computer that takes the same port later could read the chats kept in the browser. `SECURITY.md` has to say so.
- **The settings tab** covers every option that a server has, in seven groups. The page builds its fields from one list in the program (name, kind, limits, explanation, when it counts), which `--help` uses too, so no option can be missing on the page.

| Group | Options | When a change counts |
|---|---|---|
| Answers | the 24 for drawing tokens (`--temp` to `--samplers`), thoughts (`--think-end`, `--answer-room`, `--close-thoughts`, `--note-repeats`) | Next answer |
| Model and pictures | model, other names, chat template, picture part and its limits, vectors, ranking | Model is loaded again |
| Memory and chats | longest chat, batch, precision of stored keys, RAM limits, order in which chats go | Model is loaded again |
| Cards and processor | backend, card, blocks, slots, spare memory, threads, cores | Model is loaded again |
| Speed | drafts, *follow*, *ahead*, `--prefer-loaded` | Model is loaded again |
| Stored on disk | saved chats, chats on disk, `--starts`, log of prompts | Model is loaded again. Each says that it isn't encrypted |
| Server | port, address, key, unload when idle, log, crash reports | Next start |

- **How a change works:** it is written into the settings file of the release plan (2.3), so the terminal and the page always agree. The part that serves several models already starts and ends the model's program with given flags, and fills missing fields of requests. `serve` therefore always goes through it, and only changed models are loaded again. Before a reload, the planner says whether it fits. If loading fails, the last working settings come back by themselves.
- **Who may change settings:** without a key, any program on this computer can reach the server. With settings it could switch on the log of prompts or write files. So changing needs a code that is in the link printed at the start. The page never shows a key, it can only replace it. The address stays limited to this computer, on the page too.
- **No loss of speed:** numbers are made after an answer, and power is asked by the thread that does it today. One comparison with `tools/speed.sh` shows it.

**Order, and what can go side by side**
| Step | Work | Files | Needs |
|---|---|---|---|
| A (**done**, 2026-12-27) | 3.1, 3.2, 3.3, 3.4 | `engine/serve`, `engine/router` | nothing. 3.4: decision 7 |
| B (**done**, 2026-12-27) | 1.1 to 1.5, 2.2 | `app/`, `engine/aids`, a new small crate | nothing |
| C (**done**, 2026-12-27) | 4.1, 4.3, 4.4 | `engine/watch` (own page) | decisions 6 and 11. The line of B |
| D (2.1 and 2.3 **done**) | 2.1, 2.3, 3.5, 3.6 | `app/`, `engine/cards`, `engine/aids` | after B, together with stage 2 of the release plan |
| F **done** | 4.2, 4.5 | `engine/router`, `engine/watch`, `app/` | C, and the settings file (2.2, 2.3 of the release plan) |
| G **done** | 2.5, 2.7, 4.7 | `engine/serve`, `engine/watch`, `app/` | C and decision 11. 2.5 first, since numbers can only be shown from the day on which they are kept |
| E | all marked U | - | after the release |

A, B and C touch different files, so they can be built at the same time, beside stage 1 of the release plan. B and that stage's 1.3 to 1.5 both change `main.rt`: one after the other.

**Done when**
| Part | Check |
|---|---|
| Apps | `check_unsloth.py` with new tests for "Continue" and for the levels of thinking, both types. Zed, Jan and Open WebUI in a container once by hand: a question, a tool, a picture |
| Terminal | `check_terminal.py` with each new command. In a pipe, the output is the same as today |
| Numbers | The line, `/numbers` and `timings` agree for the same answer. Energy against `nvidia-smi` for one long answer |
| Page | A browser test: ask, stop, reload while it writes, edit, picture, delete all. Hostile text from a model (HTML, links, scripts) stays text. On a phone's width too |
| Settings | The list on the page has every option of `--help` that a server takes. Each group changed once and seen in `config show`. A setting that doesn't fit is refused before the reload, and one that fails goes back. Without the code: refused. All three models, since NemoChonk never ran behind this part yet |
| Storage | A planted word from a prompt is found in no file of 2.5 |

## 6. More suggestions

1. **A smaller model** remains the step that would reach the most people (decision 10). No function here replaces it.
2. **Several answers at once.** Coding programs start helpers that now wait in line. The "waited" numbers of 2.2 and 2.5 will show whether it is worth the large work.
3. **Ready roles**: `run qwen4 --as reviewer`, a system text with settings in a small file. Small, later.
4. **A list "works with"** on the public page, with date and version of each tested app. It answers the question newcomers ask first.
5. **Use from a phone**: only through an SSH tunnel or a private network such as Tailscale, and only if decision 7 changes. The page would be ready for it.

**Not worth it now:** a public list of speeds (sends data out), a speed card to share (the owner doesn't want it), themes and languages, characters, plugins.

## 7. Not checked

- No app was connected for this plan. Jan's refusal, Unsloth's "Continue" and Zed's missing tools follow from reading both sides' code. For Chatbox and llama-swap it is only likely.
- `README.md` says that Unsloth's type Custom doesn't send the switch for thinking. Checked on 2026-12-27: it does, and `check_unsloth.py` and the guide say so now.
- Not every app's whole request was compared with the list of allowed fields. An unknown field gives status 400, so more small gaps may appear.
- Statistics of LM Studio, Jan and Open WebUI come partly from other people's descriptions.

**Main sources (2026-12-27):** Unsloth Studio's installed code and [connections](https://unsloth.ai/docs/integrations/connections.md), llama.cpp's [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [chat page](https://github.com/ggml-org/llama.cpp/blob/master/ui/apps/chat/README.md) and [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md), Ollama's [terminal chat](https://github.com/ollama/ollama/blob/main/cmd/interactive.go), [LM Studio's command line](https://lmstudio.ai/docs/cli), [Open WebUI](https://docs.openwebui.com/features/), and the code of Jan, Zed, Chatbox, Cherry Studio and llama-swap on GitHub.

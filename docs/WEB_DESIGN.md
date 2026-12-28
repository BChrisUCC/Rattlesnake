# Design of the web interface

Written 2026-12-27. A plan: nothing of it is in the engine yet. It details items 4.1 to 4.7 of [EASE_PLAN.md](EASE_PLAN.md). [design/web.html](design/web.html) is a clickable version with made-up answers and figures. It needs no server: open the file in a browser.

About 15 interfaces were compared by reading their sources, documents and pictures. None was run here. How each looks on a phone is mostly read from the source.

## 1. The page

Five places in a rail on the left, at the bottom on a phone: **Chat, Status, Statistics, Settings, Connect**. Status is about now, Statistics about days and weeks. The model and its state are always at the top left. `Ctrl+K` finds any chat, setting, model, app or command.

| Place | What it has |
|---|---|
| Chat | Chats with search, a temporary chat that is never stored, files, level of thinking, folded thoughts, code with "copy", stop, continue, try again, edit, branch, delete. One quiet line of numbers under each answer, and all of them on a click. A plain sentence when something was slow, with the reason. A ring that shows how full the chat is |
| Status | Four figures with the last minute as a curve, what fills each card and the RAM, the last answers with the app that asked, the experts found on a card, the log |
| Statistics | What was written, how fast, how long you waited and why, and what it cost in energy: for today, 7 days, 30 days or all, for each model and app (section 4) |
| Settings | All 76 server options in seven groups, plus "Common" with three presets, and the memory each choice needs |
| Connect | Address, model and key to copy, steps for each app, a test, and when each app last asked |

## 2. What is taken from where

| From | Taken | Avoided |
|---|---|---|
| llama.cpp | Ring for the length of the chat, numbers under each answer, mark and way back for each changed value | Its page once replaced the server's own sampling values (issue 16201). Ours sends only what the user changed in this chat |
| TabbyAPI | Rows made from the server's own list of options. Each says where its value comes from, groups count changes, "only changed" | - |
| oMLX | A mark on each option that needs a reload, status with known text, apps with ready commands | The restart button is far from "Save" (issue 1288), and bad settings are half applied (issue 6331) |
| LocalAI | Memory for each choice, "does not fit", settings shown as a command, loading with a reason and a hint | Two levels of menus |
| KoboldCpp | Few common settings first, settings as a file | Page and server disagree on the length of the chat (issue 2142) |
| text-generation-webui | Thoughts folded into one line, memory that follows the settings | Raw option names as labels |
| SwarmUI | Search over all settings, "Show 12 more" with the number | - |
| llama-swap | History of requests, and cards over time | Its page can't change the settings (issue 590) |
| LM Studio, Jan, Open WebUI, Unsloth Studio, Msty and others | Model picker with size and fit, one box to begin with, edit and branch, connection steps for each app | Hidden layers of overrides, "delete all" beside "import", numbers that are gone after a reload, too many features |

No source had the reason for a slow start in plain words, or the hits of each block of experts, so these are our own.

## 3. Rules for settings

1. The list comes from the server, so page, `--help` and settings file can't disagree.
2. Each row: plain name, one to three short sentences, value with its unit, where it comes from (automatic, saved, start command, not saved yet), when it counts (works at once, reloads the model, needs a restart), the way back, and the option's name.
3. An option given in the start command wins and is locked on the page, with that reason.
4. All changes wait in one bar: review with old and new value, discard, save. Its button says what happens: "Save", "Save and reload, 7 s" or "Save and restart".
5. The server checks all values before it writes any. The old file is kept, and the last working settings come back if loading fails. A file that can't be read is never overwritten.
6. A choice that doesn't fit the memory can't be saved. The figures come from the planner, not from the page.
7. The texts are for somebody who never ran a model. Each says what the setting does for the user, then what more or less of it changes, then which value turns it off. Units stand beside the field, choices have names ("Exact" for `f32`), and expert settings that belong together stand under one heading. A drawback is always said: changed answers, more memory, unencrypted files. The texts are in `design/web.html`, checked against `--help` and the code on 2026-12-27.
8. Keys are never shown again after they are saved, and are left out of "Show as a file".

## 4. Statistics

The owner asked for this page on 2026-12-27.

| Part | What it answers |
|---|---|
| Large figure and four tiles | How much was written, the usual speed of the most used model, the usual wait, the waiting saved by known text, the energy. Each is compared with the same time before |
| Columns for each day | Tokens, answers, working time or energy, by model |
| Writing speed over time | The middle value for each model. Numbered lines mark the settings that were changed |
| **Did your changes help?** | Speed in the 7 days before and after each changed setting. It was found in none of the programs compared |
| Where the time went | Waiting, reading, thinking, writing |
| Why some answers started late | A new file, an app that changed the start of the chat, another answer, loading |
| Speed and length of the chat, wait for the first word | What to expect from a long chat, and how often an answer starts at once |
| When you use it | Answers for each hour of the week |
| Compared, records | Apps and models side by side. Fastest and longest answer, longest thinking and chat, most waiting saved, busiest day |

- The time, model and app chosen at the top count for every part, except "Did your changes help?", which says so.
- Usual means the middle value (median), so one very slow answer doesn't change it. The speed of different models is never mixed in the tile.
- A comparison is only shown if the whole time before was counted. Less than 3% (5% for a changed setting) is called no difference, and fewer than 10 answers on a side are called too few. A changed setting is no proof of the cause, and the page says that.
- Saved waiting is an estimate: known tokens divided by the model's usual reading speed.
- Every chart has a table. Colours belong to the model and don't change with the choice. They were checked for colour-blind readers.
- No card to share (the owner's decision). The numbers can be saved as a table, deleted, and the counting turned off.

**What is kept:** a line for each answer, without any text: time, model, app, tokens (chat, known, written, thoughts), times (waiting, loading, reading, thinking, writing), cause of a slow start, drafts, hits of experts, energy, and how it ended. Beside it, a line for each changed setting.

**Built** (`engine/tally`, `page/stats.js`). The lines are in `~/.local/state/rattlenode/stats`, a file for each month, at most 64 MiB, after which the oldest month goes. How it counts:

| Part | Rule |
|---|---|
| App | First word of the `User-Agent` field, without the version. The own page is "Web page", browsers are "Browser", apps that send none are "Other" |
| Speed | Only answers of 16 tokens or more, and for the usual reading speed only prompts with 512 new tokens or more |
| Energy | The power of the cards that the model is on, read once a second while an answer is written. Answers that end before the second reading have none, and the page says for how many it is known |
| Changed settings | Compared at each start with the last start of the same model. The 7 days before and after end at the next change of that model |
| Speed of an app that used several models | Not shown, unless a model is chosen |

## 5. Rules for the look

- White or warm dark, as the system is set. One green for actions, sand from the snake pattern on the rail, amber only for warnings, red only for errors. Colour is never the only sign.
- Plain words first, technical names small beside them. No outside fonts, pictures or code, as `SECURITY.md` and the page's rules demand. Text from a model never becomes HTML.
- The page follows an answer only while the reader is at the end.
- Works from 390 pixels wide, with the keyboard, and with reduced motion.
- No speed card (the owner's decision).

## 6. What the server still needs

| Part | Missing in the server |
|---|---|
| Settings | List of options with name, sentence, kind, limits, value and source. Saving, checking and falling back. Memory figures for values that aren't used yet |
| Status | History of answers with the name of the app (2.5), reasons for slow starts (2.2), the log on the page |
| Statistics | Turning the counting off from the page. Today it shows the line for the terminal |
| Connect | "Last asked" for each app |
| Chat | "Continue" with `continue_final_message` (refused today with 400) |

Order: Chat and Connect with step C of the plan, Settings with step F, and the simple Status page from today's live page. Statistics come with step G. Experts map, branches and import can follow after the release.

## 7. Not checked

- The prototype was tried in one browser only (Chromium), with 1280, 1024 and 390 pixels, light and dark. No screen reader was used.
- All speeds and memory figures in the prototype are made up, except those in the descriptions. The start values are those of Qwen4 with `run-qwen4.sh`. The real page takes them from the server.
- The statistics in the prototype are calculated from one made-up list of answers over 90 days, with the times of UTC. All 48 choices of time, model and app (for the apps: all, and two of the four) were tried for empty or broken figures.
- SGLang and vLLM seem to have no page of their own. Only a search was made.

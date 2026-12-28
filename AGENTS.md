# Working on Rattlesnake (`rattlenode`)

Rattlesnake (`rattlenode`) is a standalone, GGUF-only local LLM inference engine written in Anthropic's **Rattle** (with **AnTT** formal verification proofs) and **CUDA 12.9** for x86-64 Linux.

## Session startup (mandatory)
1. Read `PROJECT.md` (high-level state and layout) and the top sections of `PROGRESS.md` (`Goal`, `Decisions`, `Environment facts`, `Milestone status`, `Open issues / blockers`, `Next step`).
2. Before editing `.rt` or `.antt` files, read `docs/RATTLE_CHEATSHEET.md` and the Rattle/AnTT skills in `/mnt/Stuff/rattle/skills/rattle/SKILL.md` and `/mnt/Stuff/rattle/skills/antt/SKILL.md`. Never guess Rattle or AnTT syntax.
3. Before updating documentation or finishing a task, follow the documentation matrix below (or load `.agents/skills/update-docs/SKILL.md`) and run `python3 tools/check_docs.py`.

## Working rule: no wasted time, no mistakes (owner, 2026-12-22)
- **Fewest tests:** run the smallest check that could prove the change wrong. Run the long accuracy gates once for a group of math changes, not after each one.
- **Work side by side:** keep working while builds and tests run, and run independent steps at once. Only one program uses the cards at a time, so check that they are free.
- **Read only what is needed:** search before opening long files, and send long output to a log file.
- **No mistakes:** look facts up instead of guessing, and claim no result without its evidence. Where these rules conflict, correctness comes first.

## How AI agents and subagents are used in this project
- **Primary agent responsibilities (never delegate):**
  - Architecture and placement decisions, `.rt` implementation, AnTT contracts/proofs (`specs/`, `proofs/`), SIMD and CUDA kernel math, numerical gate debugging, and final verification of raw command outputs.
- **Subagent delegation (model-agnostic — fast/read-only or bounded workers):**
  - **Codebase & log research:** searching crates, summarizing long benchmark/build/profiler logs, inspecting GGUF metadata, or checking reference implementations under `ref/`.
  - **Capped test & benchmark execution:** running builds or test scripts wrapped in `tools/capped.sh <LIMIT> <CMD>` (never run uncapped heavy tests; check GPU/RAM availability via `nvidia-smi` and `free -h` first) and returning exact exit codes and numbers.
  - **Documentation drift audit:** after any code, flag, proof, or benchmark change, use a subagent (or a dedicated verification pass) to cross-check all affected `.md` files against the matrix below and run `python3 tools/check_docs.py`.
- **Evidence rule:** a subagent's summary is never proof on its own. Inspect real exit codes, gate outputs, and `git diff` before recording numbers in `PROGRESS.md` or claiming a check passed.

## Markdown documentation map & mandatory sync matrix
Every user-visible, architectural, proof, or performance change **must** update all affected markdown files in the same work unit — never update `PROGRESS.md` alone while leaving overview or spec files stale:

| File | Role | Update whenever... |
|---|---|---|
| `PROGRESS.md` | Canonical engineering log & status | Any milestone, feature, bugfix, measurement, decision, or blocker occurs |
| `PROJECT.md` | 1-page executive snapshot & directory map | Headline speeds/load times, feature status, crate folders under `engine/`, or open priorities change |
| `PROMPT.md` | Living specification & AI workflow protocol | Scope, CLI/server flags, proved-crate list, acceptance gates, or AI workflow rules evolve |
| `README.md` | The front page for newcomers, short | Requirements, install, the first commands or headline speeds change |
| `docs/GUIDE.md` | End-user CLI & server guide | CLI flags, run scripts, HTTP/SSE endpoints, tool-calling behavior, or headline load/decode speeds change |
| `TRUST.md` | Formal verification & FFI trust table | A crate under `engine/` is added/changed, proof coverage shifts, or CUDA shim FFI / async ordering changes |
| `SECURITY.md` | Network, parser, and sandboxing rules | HTTP/JSON/GGUF/grammar limits, tool validation, or network bindings change |
| `LICENSE`, `NOTICE` | The project's license (Apache-2.0) and its short notice | The owner changes the license, or a part's notice has to be passed on |
| `THIRD_PARTY_NOTICES.md` | Work of others that is copied, followed or linked, with copyright lines and license texts | Code, data or text of others is added or removed, a library that is linked changes, or one of its versions does |
| `docs/BENCHMARKS.md` | Reproducible speed & memory tables | Load, prefill, decode, speculative-draft, cache-hit, or KV-precision benchmarks are measured |
| `docs/SPEEDUPS.md` | Optimization backlog & completed designs | A speedup item is measured, partially/fully implemented, or newly proposed |
| `docs/KERNEL_PLAN.md`, `docs/PERFORMANCE_PLAN.md` | Where the time goes, what was tried, and why ideas were kept or dropped | A card kernel or a speed idea is tried |
| `docs/MEMORY_INSTRUCTIONS.md` | Instructions for work on memory and transfers: measured speeds, rules, how to prove a gain | A path is measured again, or a memory idea is kept or dropped |
| `docs/MISMATCH.md`, `docs/MISMATCH_MUSE_GLIMMER.md` | Where the models differ from the specification | A model file changes, or a difference is found |
| `docs/FEATURES.md` | Every feature of inference engines, which are here, and the order of work | A feature is added, refused or dropped |
| `docs/RELEASE_PLAN.md` | Plan for the public release: decisions, design, work list, release test | A decision is made, or an item is done or changed |
| `docs/EASE_PLAN.md` | Plan for easier use, apps, statistics and the chat page | A decision is made, or an item is done or changed |
| `docs/WEB_DESIGN.md`, `docs/design/` | Design of the web interface and its clickable version | The design changes, or a part is built |
| `docs/BUILD.md` | Exact build, proof, and gate commands | A new test target, checker script (`tools/check_*.py`), or build flag is added |
| `docs/FORMATS.md` | The block layouts of the weight formats | A weight format is added |
| `docs/FEASIBILITY.md`, `docs/HOST_PROBE.md`, `docs/inventory/` | Records of a date: first estimates, the computer, the tensors of the model files (written by a tool) | Hardware or a model file changes. Otherwise only add a dated note |
| `docs/RATTLE_CHEATSHEET.md` | Verified Rattle & AnTT syntax notes | New Rattle/AnTT patterns or workarounds are compiled (upgrade `D` entries to `C`) |

## Rules for updating `PROGRESS.md`
To keep `PROGRESS.md` readable across sessions and context resets:
1. **Top summary stays current:** Keep `Goal`, `Decisions`, `Model files`, `Environment facts`, `Milestone status` (plus the `Post-v1.0 work` summary table), `Open issues / blockers`, and `Next step` at the **top** of `PROGRESS.md`, updated in place with the current date (`YYYY-MM-DD`).
2. **Append detailed entries strictly chronologically at the bottom:** Under `## Detailed chronological log`, never insert new sections in the middle of older dates. Always append new dated `### <Title> (YYYY-MM-DD)` entries at the **end** of the file.
3. **Record real numbers & exact provenance:** Every entry must include exact commands/scripts run (`tools/build.sh`, `tools/check_*.py`), real measurements (with swap delta, batch/context settings, and commit hashes where applicable), and any negative/measure-first findings so future sessions do not re-run dead ends.
4. **Verify before finishing:** Run `python3 tools/check_docs.py` and `git status -sb` before reporting completion.

---
name: update-docs
description: >-
  Checklist and automated verification procedure for logging engineering progress
  in PROGRESS.md and synchronizing PROJECT.md, PROMPT.md, README.md, TRUST.md,
  SECURITY.md, and docs/*.md after code, proof, server, or benchmark changes.
---

# Documentation & Progress Sync Workflow

Use this skill whenever completing a feature, optimization, bug fix, benchmark run, proof update, or documentation review in `/mnt/Stuff/Engine`.

## Step 1: Identify affected `.md` files
Check every change in `git status -sb` and `git diff` against the project's documentation graph:

1. **Always update `PROGRESS.md`:**
   - Update the top summary tables (`Post-v1.0 work`, `Open issues / blockers`, `Next step`) with the current date.
   - Append a dated `### <Work Title> (YYYY-MM-DD)` section **at the very bottom** of `## Detailed chronological log` (never insert between older dated entries).
   - Include real measurements, exact test gate counts (`check_ffi.py`, `check_planted.sh`, `check_server.py`, `check_tools.py`, etc.), and measure-first negative results.
2. **If headline speeds, load times, feature status, or `engine/` crates changed:**
   - Update `PROJECT.md` (`Where it stands` table, `Done` table, `Still to do`, `The parts of the engine` crate list, and top `as of YYYY-MM-DD` date).
   - Update `docs/BENCHMARKS.md` (top `updated YYYY-MM-DD` date + dated update section) and `docs/SPEEDUPS.md` (top status table + dated section).
   - Update `docs/GUIDE.md` (and `README.md`, the short front page) if user-visible load times, tok/s claims, CLI flags, or API behavior changed.
3. **If `engine/` crates, AnTT proofs, or CUDA FFI / async invariants changed:**
   - Update `TRUST.md` (ensure every directory under `engine/` appears in the first table, and document any new FFI or async stream assumptions under `Trusted without proof`).
   - Update `SECURITY.md` if parser caps, grammar limits, tool validation, or network checks changed.
4. **If CLI/server capabilities, scope, or build/test commands changed:**
   - Update `PROMPT.md` (`<role_and_mission>`, `<verification_policy>`, `<performance_and_serving_requirements>`, `<phased_milestones>` status line) and `docs/BUILD.md`.
5. **If a feature was added, refused or dropped:** Update its row in `docs/FEATURES.md`, and the counts there and in `PROJECT.md`.
6. **If a card kernel or a speed idea was tried:** Update `docs/KERNEL_PLAN.md` or `docs/PERFORMANCE_PLAN.md` with the result, also if it was dropped.
7. **If a memory path was measured or a memory idea was tried, or a run script's context changed:** Update `docs/MEMORY_INSTRUCTIONS.md`.
8. **If a model file changed, or a difference to the specification was found:** Update `docs/MISMATCH.md` or `docs/MISMATCH_MUSE_GLIMMER.md`.
9. **If new Rattle/AnTT syntax or compiler workarounds were verified:**
   - Update `docs/RATTLE_CHEATSHEET.md` (mark compiled patterns `C`).

## Step 2: Delegate or run a cross-file consistency audit
For multi-file changes, either run the audit directly or invoke a read-only subagent to check for:
- Contradictory numbers across `PROJECT.md`, `README.md`, `docs/BENCHMARKS.md`, `docs/SPEEDUPS.md`, and `PROGRESS.md`.
- Features listed as `"Not planned"` or `"Out of scope"` in `PROJECT.md` or `PROMPT.md` that have since been implemented.
- Missing `engine/<crate>` entries in `PROJECT.md` or `TRUST.md`.

## Step 3: Run the automated doc checker
Execute:
```sh
python3 tools/check_docs.py
```
Fix all errors or warnings reported by `tools/check_docs.py` before finishing or committing.

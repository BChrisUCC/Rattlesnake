#!/usr/bin/env python3
"""Verify markdown documentation consistency across the Rattlesnake repository.

Checks:
1. Required markdown and AI rule/skill files exist and are non-empty, and each
   file in `docs/` is in the list here and in the map of `AGENTS.md`.
2. Every crate directory under `engine/` is documented in both `PROJECT.md`
   ("The parts of the engine") and `TRUST.md` (verification table).
3. `PROGRESS.md` keeps its required top-level sections in canonical order and
   its `## Detailed chronological log` headings in non-decreasing date order.
4. Historical `*.bak-*` files remain untouched in git working tree.
5. Known contradiction patterns (e.g. implemented features still listed as
   unplanned, or vendor-locked agent rules) do not regress.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    ".agents/skills/update-docs/SKILL.md",
    "PROJECT.md",
    "PROMPT.md",
    "PROGRESS.md",
    "README.md",
    "TRUST.md",
    "SECURITY.md",
    "docs/BENCHMARKS.md",
    "docs/BUILD.md",
    "docs/FEASIBILITY.md",
    "docs/FEATURES.md",
    "docs/FORMATS.md",
    "docs/HOST_PROBE.md",
    "docs/KERNEL_PLAN.md",
    "docs/MEMORY_INSTRUCTIONS.md",
    "docs/MISMATCH.md",
    "docs/MISMATCH_MUSE_GLIMMER.md",
    "docs/PERFORMANCE_PLAN.md",
    "docs/RATTLE_CHEATSHEET.md",
    "docs/RELEASE_PLAN.md",
    "docs/EASE_PLAN.md",
    "docs/WEB_DESIGN.md",
    "docs/SPEEDUPS.md",
]

REQUIRED_PROGRESS_SECTIONS = [
    "## Goal",
    "## Decisions",
    "## Model files",
    "## Environment facts",
    "## Milestone status",
    "## Open issues / blockers",
    "## Next step",
    "## Detailed chronological log",
]


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)


def check_required_files(errors: list[str]) -> None:
    for rel in REQUIRED_FILES:
        path = ROOT / rel
        if not path.is_file():
            fail(errors, f"missing required doc/rule file: {rel}")
        elif path.stat().st_size == 0:
            fail(errors, f"empty doc/rule file: {rel}")

    agents_text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for path in sorted((ROOT / "docs").glob("*.md")):
        rel = f"docs/{path.name}"
        if rel not in REQUIRED_FILES:
            fail(errors, f"{rel} is missing from REQUIRED_FILES in tools/check_docs.py")
        if f"`{rel}`" not in agents_text:
            fail(errors, f"{rel} is missing from the documentation map in AGENTS.md")

    agents_size = (ROOT / "AGENTS.md").stat().st_size if (ROOT / "AGENTS.md").is_file() else 0
    if agents_size > 24_000:
        fail(errors, f"AGENTS.md exceeds 24,000-byte workspace rule cap ({agents_size} bytes)")


def check_engine_crates(errors: list[str]) -> None:
    engine_dir = ROOT / "engine"
    crates = sorted(
        p.name for p in engine_dir.iterdir()
        if p.is_dir() and (p / "BUILD.bazel").is_file()
    )

    project_text = (ROOT / "PROJECT.md").read_text(encoding="utf-8")
    parts_match = re.search(
        r"### The parts of the engine\n(.*?)(?:\n## |\Z)",
        project_text,
        flags=re.S,
    )
    parts_section = parts_match.group(1) if parts_match else ""

    trust_text = (ROOT / "TRUST.md").read_text(encoding="utf-8")
    trust_top = trust_text.split("## Trusted without proof", 1)[0]

    for crate in crates:
        if not re.search(rf"`{re.escape(crate)}(?:/[^`]*)?`", parts_section):
            fail(errors, f"engine/{crate} is missing from PROJECT.md '### The parts of the engine'")
        if not re.search(rf"`engine/{re.escape(crate)}`", trust_top):
            fail(errors, f"engine/{crate} is missing from TRUST.md verification table")


def check_progress_structure(errors: list[str]) -> None:
    text = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    positions: list[tuple[str, int]] = []
    for prefix in REQUIRED_PROGRESS_SECTIONS:
        match = re.search(rf"^{re.escape(prefix)}\b", text, flags=re.M)
        if not match:
            fail(errors, f"PROGRESS.md missing required section starting with '{prefix}'")
        else:
            positions.append((prefix, match.start()))

    for (prev_name, prev_pos), (curr_name, curr_pos) in zip(positions, positions[1:]):
        if curr_pos < prev_pos:
            fail(
                errors,
                f"PROGRESS.md section order violation: '{curr_name}' appears before '{prev_name}'",
            )

    log_split = re.split(r"^## Detailed chronological log\b.*$", text, maxsplit=1, flags=re.M)
    if len(log_split) == 2:
        log_body = log_split[1]
        dated_headings: list[tuple[str, str]] = []
        for line in log_body.splitlines():
            if line.startswith("### "):
                m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", line)
                if not m:
                    fail(errors, f"PROGRESS.md chronological log heading missing (YYYY-MM-DD) date: {line}")
                else:
                    dated_headings.append((m.group(1), line))
        for (d1, h1), (d2, h2) in zip(dated_headings, dated_headings[1:]):
            if d2 < d1:
                fail(
                    errors,
                    f"PROGRESS.md chronological order violation: '{h2}' ({d2}) follows '{h1}' ({d1})",
                )


def check_stale_contradictions(errors: list[str]) -> None:
    project_text = (ROOT / "PROJECT.md").read_text(encoding="utf-8")
    for line in project_text.splitlines():
        if line.startswith("**Not planned") and "forced `tool_choice`" in line:
            fail(errors, "PROJECT.md still lists forced `tool_choice` under 'Not planned'")

    prompt_text = (ROOT / "PROMPT.md").read_text(encoding="utf-8")
    if "Begin with **Milestone 0**" in prompt_text:
        fail(errors, "PROMPT.md still instructs agents to 'Begin with Milestone 0'")
    if 'tool_choice: "auto"|"none")' in prompt_text:
        fail(errors, 'PROMPT.md still restricts server spec to tool_choice: "auto"|"none" only')
    if "engine/grammar" not in prompt_text:
        fail(errors, "PROMPT.md does not mention AnTT-proved engine/grammar")

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    if "~21–23 s from NVMe" in readme_text:
        fail(errors, "README.md still cites pre-parallel NVMe cold load time (~21–23 s)")


def check_backups_clean(errors: list[str]) -> None:
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", "*.bak-*"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        fail(errors, f"historical backup files modified in working tree:\n{res.stdout.strip()}")


def main() -> int:
    errors: list[str] = []
    check_required_files(errors)
    check_engine_crates(errors)
    check_progress_structure(errors)
    check_stale_contradictions(errors)
    check_backups_clean(errors)

    if errors:
        print(f"check_docs.py: FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("check_docs.py: OK (all markdown files, crate tables, and chronological logs consistent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""tools/check_watch_parts.py: what watches the server, without a model: the log's file, the report of a crash, the numbers and the cards' own.
Build //tests/watch:parts first. It only reads from the cards' driver."""
import json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = f"{ROOT}/bazel-bin/tests/watch/parts"


def check(is_right, what, seen=""):
    if not is_right: raise SystemExit(f"WRONG: {what}\n{seen}")
    print(f"ok    {what}")


def run(*words): return subprocess.run([PARTS, *words], capture_output=True, text=True, timeout=60)


def mode(path): return os.stat(path).st_mode & 0o777


with tempfile.TemporaryDirectory() as home:
    # An older file that others may read. It is closed to them.
    open(f"{home}/told", "w").close(); os.chmod(f"{home}/told", 0o644)
    ran = run("check", home)
    check(ran.returncode == 0 and ran.stdout.endswith("all right\n"), "the pure functions", ran.stdout + ran.stderr)
    numbers = json.loads(ran.stdout.splitlines()[0])
    check(numbers["model"] == 'a "name"' and numbers["state"] == "idle" and numbers["experts"]["hits"] is None and numbers["memory"]["ram"] > 0, "the numbers are JSON", numbers)
    new, old = open(f"{home}/log").read(), open(f"{home}/log.1").read()
    check(sorted(os.listdir(home)) == ["log", "log.1", "told"], "only one older file is kept", os.listdir(home))
    check(new.splitlines()[-1] == "1970-01-01T00:00:04.000Z warn  its second?[2J line" and "line 3" in old + new and "line 0" not in old + new, "the file turns over", old + "---\n" + new)
    check(all(len(text) <= 200 for text in (new, old)), "and isn't longer than it may be")
    check([mode(f"{home}/{name}") for name in ("log", "log.1", "told")] == [0o600] * 3, "nobody else can read them")
    told = [line.split(" ", 1)[1] for line in open(f"{home}/told").read().splitlines()]
    check(told == ["warn  told", "info  always told", "debug a detail"] and ran.stderr == "told\nalways told\na detail\n", "the levels", (told, ran.stderr))

    for kind, reason in dict(message="this went wrong: 14", index="a panic that tells nothing", result="Err", option="a panic", thread="a panic that tells nothing", card="CudaError(700)").items():
        folder = f"{home}/new/{kind}"
        ran = run("crash", folder, kind)
        files = os.listdir(folder) if os.path.isdir(folder) else []
        check(len(files) == 1 and re.fullmatch(r"rattlenode-crash-\d{8}T\d{6}Z\.txt", files[0]), f"{kind}: a report", (files, ran.returncode, ran.stderr[-600:]))
        path = f"{folder}/{files[0]}"; text = open(path).read()
        check(path in ran.stdout + ran.stderr and mode(path) == 0o600 and mode(folder) == 0o700, f"{kind}: its path is told, and nobody else can read it", ran.stderr[-600:])
        check(ran.returncode == (0 if kind == "card" else -4), f"{kind}: the program ends as before", ran.returncode)
        check(reason in text.split("reason: ")[1].split("\n\n")[0] and "SECRET" not in text and "version: a test" in text and "VmRSS" in text and "card 0 a card" in text, f"{kind}: what is in it", text)
        lines = text.split("last lines of the log:\n")[1].splitlines()
        check(lines == [f"line {number}" for number in range(10, 60)], f"{kind}: the last 50 lines", lines)
        if kind in ("message", "index"): print(text.split("last lines")[0])

    ran = run("cards"); print(ran.stdout)
    try: smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,power.limit,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
    except FileNotFoundError: smi = []
    if not smi: check(ran.returncode == 0, "no driver, no numbers and no error", ran.stderr)
    for line in smi:
        name, total, limit, driver = line.split(", ")
        own = [own for own in ran.stdout.splitlines() if name in own]
        check(own and f"of {total} MiB" in own[0] and f"of {int(float(limit))} W" in own[0] and "?" not in own[0] and driver in ran.stdout, f"{name} as nvidia-smi has it", ran.stdout)
print("all ok")

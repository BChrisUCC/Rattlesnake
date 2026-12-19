#!/bin/bash
# tools/check_generation.sh SHARD_FOLDER: our engine writes 32 tokens after each golden prompt. Then the official code reads
# those texts and the perplexity sample once, which shows whether it would have written the same. Takes up to an hour.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=ref/.venv/bin/python out=tests/golden/greedy pass=${PASS:-bazel-bin/tests/qwen4/pass}
mkdir -p "$out"
# With 45 GB of free RAM the whole model is loaded, and both passes run at once.
KEEP='' LIMIT=2800M
if [ "$(awk '/MemAvailable/ {print int($2 / 1e6)}' /proc/meminfo)" -gt 45 ]; then KEEP=keep LIMIT=28G MEM=8G AT_ONCE=8 THREADS=2; export MEM AT_ONCE THREADS; fi
held() { systemd-run --user --scope -q -p MemoryMax="$1" -p MemorySwapMax=0 "${@:2}"; }
$PY -c "import json
for p in json.load(open('tests/golden/qwen4/prompts.json')): print(*p['ids'])" > "$out/ids"
held "$LIMIT" $pass write "$1"/*-00001-of-*.gguf "$1"/*-00002-of-*.gguf "$out/ids" 32 $KEEP > "$out/written"
$PY tools/reference/qwen4_sample.py ref/qwen4-tokenizer.json tests/golden/qwen4/prompts.json "$out/written" "$out/texts.json" \
  /usr/share/doc/xz/xz-file-format.txt /usr/share/doc/man-db/man-db-manual.txt /usr/lib/python3.14/argparse.py \
  /mnt/Stuff/rattle/rattle/docs/GUIDE.md PROMPT.md
cp "$out/texts.json" "$out/prompts.json"
rm -f "$out"/parts_*.npz "$out"/hidden_*.bin
run() { held "$LIMIT" $PY tools/check_qwen4.py $pass "$1" "$out" "$out/work" --only-run --final $KEEP; }
reference() { LAST_ONLY=1 tools/reference/run_golden.sh "$1" "$out/texts.json" "$out"; }
if [ -n "$KEEP" ]; then run "$1" & reference "$1"; wait $!; else run "$1"; reference "$1"; fi
$PY tools/check_qwen4.py $pass "$1" "$out" "$out/work" --reuse --final

$PY tools/check_greedy.py "$out/texts.json" "$out" "$out/work"

#!/bin/bash
# tools/check_generation_muse.sh: check_generation_nemo.sh for Muse Glimmer on the cards. Our engine writes 32 tokens after each golden
# prompt and reads those texts and the perplexity sample, while the official code reads them once. Takes about half an hour.
# REUSE=1 keeps the written tokens.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MUSE_GLIMMER:-/mnt/Stuff/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf}
PY=ref/.venv/bin/python out=tests/golden/greedy_muse
mkdir -p "$out" logs
$PY -c "import json
for p in json.load(open('tests/golden/muse_glimmer/prompts.json')): print(*p['ids'])" > "$out/ids"
[ -n "${REUSE:-}" ] || tools/capped.sh 30G bazel-bin/tests/cards/write "$M" "$out/ids" 32 plan 0 0 512 4096 > "$out/written"
$PY tools/reference/muse_glimmer_sample.py "$M" tests/golden/muse_glimmer/prompts.json "$out/written" "$out/prompts.json" \
  /usr/share/doc/xz/xz-file-format.txt /usr/share/doc/man-db/man-db-manual.txt /usr/lib/python3.14/argparse.py \
  /mnt/Stuff/rattle/rattle/docs/GUIDE.md PROMPT.md
LAST_ONLY=1 THREADS=16 tools/capped.sh 30G $PY -u tools/reference/muse_glimmer_golden.py "$M" "$out/prompts.json" "$out" > logs/muse_greedy_reference.log 2>&1 & reference=$!
tools/capped.sh 30G $PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" "$out" "$out/work" --only-run --final
wait $reference
$PY tools/check_qwen4.py x "$M" "$out" "$out/work" --reuse --final
$PY tools/check_greedy.py "$out/prompts.json" "$out" "$out/work"

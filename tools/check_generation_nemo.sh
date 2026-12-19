#!/bin/bash
# tools/check_generation_nemo.sh: check_generation.sh for NemoChonk on the cards. Our engine writes 32 tokens after each golden prompt
# and reads those texts and the perplexity sample. Then the reference reads them once, which takes about an hour.
set -euo pipefail
cd "$(dirname "$0")/.."
M=/mnt/Stuff/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL
PY=ref/.venv/bin/python out=tests/golden/greedy_nemo shards=("$M"/*.gguf)
mkdir -p "$out"
$PY -c "import json
for p in json.load(open('tests/golden/nemochonk/prompts.json')): print(*p['ids'])" > "$out/ids"
[ -n "${REUSE:-}" ] || tools/write_nemo.sh "$out/ids" 32 plan 0 0 32 4096 > "$out/written"
$PY tools/reference/nemochonk_sample.py "${shards[0]}" tests/golden/nemochonk/prompts.json "$out/written" "$out/prompts.json" \
  /usr/share/doc/xz/xz-file-format.txt /usr/share/doc/man-db/man-db-manual.txt /usr/lib/python3.14/argparse.py \
  /mnt/Stuff/rattle/rattle/docs/GUIDE.md PROMPT.md
tools/capped.sh 57G $PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" "$out" "$out/work" --only-run --final
DETAIL='' LAST_ONLY=1 tools/capped.sh 24G $PY -u tools/reference/nemochonk_golden.py "${shards[@]}" "$out/prompts.json" "$out" > logs/nemo_greedy_reference.log
$PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" "$out" "$out/work" --reuse --final || true
$PY tools/check_greedy.py "$out/prompts.json" "$out" "$out/work"

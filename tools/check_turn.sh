#!/bin/bash
# tools/check_turn.sh REFERENCE: the accuracy of NemoChonk with RATTLE_TURN=1 (or RATTLE_TURN=0, to compare) against the kept outputs of an earlier tools/check_generation_nemo.sh
# (a folder tests/golden/greedy_nemo, only read), which saves the reference's hour. Needs both cards, 46 GiB of free RAM and some minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
from=$(realpath "$1") out=logs/turn PY=ref/.venv/bin/python
M=/mnt/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL
export RATTLE_TURN=${RATTLE_TURN:-1}; out+=$RATTLE_TURN; mkdir -p $out
tools/build.sh //tests/cards:write //tests/cards:check
tools/write_nemo.sh "$from/ids" 32 plan 0 0 32 4096 > $out/written 2> $out/write.err || { tail -5 $out/write.err; exit 1; }
[ $RATTLE_TURN = 0 ] || grep 'inner values' $out/write.err || { echo "FAILED: nothing was turned"; exit 1; }
# The reference read these very texts, so other ones need tools/check_generation_nemo.sh.
cmp $out/written "$from/written" && echo "ok: the same 24 texts as without it"
# The gates, which leave out what follows a proven tie between two experts.
tools/capped.sh 57G $PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" tests/golden/nemochonk $out/gates 2> $out/gates.err || { tail -5 $out/gates.err; exit 1; }
tools/capped.sh 57G $PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" "$from" $out/work --final 2> $out/check.err || echo "(with --final no tie is looked for, so its line with the worst cosine can fail; the last two lines decide)"
grep 'inner values' $out/check.err || echo "(the check program doesn't say how much it skipped)"
$PY tools/check_greedy.py "$from/prompts.json" "$from" $out/work

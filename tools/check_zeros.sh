#!/bin/bash
# tools/check_zeros.sh: whether NemoChonk writes faster with turned experts (RATTLE_TURN=1, docs/SPEEDUPS.md). Needs both cards, 52 GiB of
# free RAM and an idle computer, and about ten minutes. It doesn't start while a video conversion runs or a program is on the cards.
# First the copies to each card, then the CPU alone, then the model, without, with, with and without. Output in logs/zeros/.
cd "$(dirname "$0")/.." || exit 1
if pgrep -x 'ffmpeg|HandBrakeCLI' > /dev/null || pgrep -f 'tv_standardize\.py' > /dev/null; then echo "a video conversion runs"; exit 1; fi
busy=$(nvidia-smi --query-compute-apps=name --format=csv,noheader) || exit 1
[ -z "$busy" ] || { echo "the cards are in use: $busy"; exit 1; }
[ "$(free -g | awk '/^Mem:/ {print $7}')" -ge 52 ] || { echo "less than 52 GiB of RAM are free"; exit 1; }
out=logs/zeros; mkdir -p $out
tools/build.sh //tests/gpu:turned //tests/compute:experts //tests/cards:write || exit 1
for card in 0 1; do echo "card $card"; DEVICE=$card tools/capped.sh 4G bazel-bin/tests/gpu/turned || exit 1; done
tools/capped.sh 8G bazel-bin/tests/compute/experts 8 64 1 6 > $out/cpu || { cat $out/cpu; exit 1; }
sed -n '/most inner values zero/,$p' $out/cpu
python3 -c "import json
for p in json.load(open('tests/golden/nemochonk/prompts.json'))[:4]: print(*p['ids'])" > $out/ids
run=0
for turn in 0 1 1 0; do
    run=$((run + 1))
    RATTLE_TURN=$turn tools/write_nemo.sh $out/ids 256 plan 0 0 2048 65536 > $out/$run.written 2> $out/$run.err || { tail -5 $out/$run.err; exit 1; }
    echo "RATTLE_TURN=$turn: $(grep -E '^read|inner values|had a slot' $out/$run.err | tr '\n' ' ')"
done
# Rounding may choose another token where two are nearly as likely. Two runs of one kind have to be equal.
cmp $out/1.written $out/4.written && cmp $out/2.written $out/3.written || { echo "FAILED: the same setting wrote two texts"; exit 1; }
paste -d '|' $out/1.written $out/2.written | awk -F'|' '{n = split($1, a, " "); split($2, b, " "); for (i = 1; i <= n && a[i] == b[i]; i++); print "text " NR ": the same up to token " i - 1 " of " n}'
echo "If it is faster: RATTLE_TURN=1 tools/check_generation_nemo.sh for the accuracy (about an hour), then make it the default."

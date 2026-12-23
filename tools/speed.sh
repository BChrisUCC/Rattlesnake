#!/bin/bash
# tools/speed.sh qwen4|nemochonk|muse LABEL [OPTIONS]: loads a model once with its run script's settings (but the shorter context of before 2026-12-23, to compare with older numbers) and prints each answer's speeds.
# The texts are lines of token numbers in IDS (default logs/speed/MODEL_ids), and TOKENS (64) are written after each.
# BIN is another build of the program to compare with. Repeat a text in IDS to get several runs. The first answer after a start is slower. The output is kept in logs/speed/.
cd "$(dirname "$0")/.."
H=/mnt/Models/hub
case $1 in
qwen4) m=($H/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113*/UD-Q4_K_M/*-00001-of-*.gguf); s="--ctx-size 65536 --batch-size 1024 --threads 8"; ram=40G;;
nemochonk) m=($H/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e957*/UD-Q4_K_XL/*-00001-of-*.gguf); s="--ctx-size 65536 --batch-size 2048 --threads 8"; ram=57G;;
muse) m=($H/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b68*/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf); s="--ctx-size 32768 --batch-size 512 --threads 16"; ram=40G;;
*) echo "qwen4, nemochonk or muse"; exit 1;;
esac
busy=$(nvidia-smi --query-compute-apps=name --format=csv,noheader); [ -z "$busy" ] || { echo "the cards are in use: $busy"; exit 1; }
log=logs/speed/$1-$2; ids=${IDS:-logs/speed/${1}_ids}
( while sleep 2; do echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg) $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1) $(awk '/MHz/ {if ($4 > m) m = $4} END {print m}' /proc/cpuinfo) $(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits | tr '\n' ';')"; done > "$log.watch" ) & watch=$!
trap 'kill $watch 2>/dev/null' EXIT
start=$(date +%s.%N)
# shellcheck disable=SC2086
tools/capped.sh $ram "${BIN:-bazel-bin/app/rattlenode}" -m "${m[0]}" --backend cuda --cores all-fast --temp 0 --draft none $s -n "${TOKENS:-64}" --bench "$ids" "${@:3}" > "$log.out" 2> "$log.err"
code=$?
grep -E '^read|loaded|rror' "$log.err" | sed -E 's/, 0 more were known//'; cat "$log.out"
echo "exit $code, $(echo "$(date +%s.%N) - $start" | bc | cut -c1-5) s in all, hottest CPU sensor $(awk '{print $3}' "$log.watch" | sort -n | tail -1)"
exit $code

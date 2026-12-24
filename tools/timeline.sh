#!/bin/bash
# tools/timeline.sh LIMIT OUT.json PROGRAM ARGUMENTS...: records what each card and the processor do while a program runs, for a viewer of
# traces (https://ui.perfetto.dev opens the file without sending it anywhere; so does chrome://tracing). LIMIT is the most memory, as in tools/capped.sh.
# LAST=N keeps only the last N seconds (default 5, 0 for all), as a file with minutes is too large for the viewers. Needs nsys of CUDA 12.9.
# Kernels are recorded one by one, so the program is a little slower than without.
[ $# -ge 3 ] || { sed -n '2,5s/^# //p' "$0"; exit 2; }
here=$(dirname "$(readlink -f "$0")"); limit=$1; out=$2; shift 2
raw=$(mktemp -d "${TMPDIR:-/tmp}/timeline.XXXXXX"); trap 'rm -rf "$raw"' EXIT
"$here/capped.sh" "$limit" /usr/local/cuda-12.9/bin/nsys profile --trace=cuda,nvtx --cuda-event-trace=false --sample=none --cpuctxsw=none -o "$raw/t" --export=sqlite "$@"
[ -f "$raw/t.sqlite" ] || { echo 'nsys recorded nothing' >&2; exit 1; }
python3 "$here/timeline.py" "$raw/t.sqlite" "$out" "${LAST:-5}"

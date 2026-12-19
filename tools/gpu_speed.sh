#!/bin/bash
# The speed of the cards' matrix products, on random blocks.
cd "$(dirname "$0")/.."
for d in 0 1; do echo "== card $d"; DEVICE=$d tools/capped.sh 6G ref/.venv/bin/python tools/check_kernels.py bazel-bin/tests/gpu/rows --eights --speed | grep -v '^ok' | sed 's/^ *//'; done

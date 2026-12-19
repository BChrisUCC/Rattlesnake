#!/bin/bash
# tools/reference/run_golden.sh SHARD_FOLDER [PROMPTS_JSON OUT_FOLDER]: the reference run, held below 2.8 GB so that it can't make the machine swap.
cd "$(dirname "$0")/../.."
prompts=${2:-tests/golden/qwen4/prompts.json} out=${3:-tests/golden/qwen4}
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=1000000
for try in 1 2 3 4 5 6; do   # a run that was stopped for its memory goes on where it was
  systemd-run --user --scope -q -p MemoryMax=${MEM:-2800M} -p MemorySwapMax=0 ref/.venv/bin/python -u \
  tools/reference/qwen4_golden.py "$1"/*-00001-of-*.gguf "$1"/*-00002-of-*.gguf ref/qwen4-config.json "$prompts" "$out" && exit
done
exit 1

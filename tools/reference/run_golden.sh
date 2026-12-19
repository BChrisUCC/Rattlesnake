#!/bin/bash
# tools/reference/run_golden.sh SHARD_FOLDER [PROMPTS_JSON OUT_FOLDER]: the reference run, held below 3.2 GB so that it can't make the machine swap.
cd "$(dirname "$0")/../.."
prompts=${2:-tests/golden/qwen4/prompts.json} out=${3:-tests/golden/qwen4}
MALLOC_ARENA_MAX=2 exec systemd-run --user --scope -q -p MemoryMax=3200M -p MemorySwapMax=0 ref/.venv/bin/python -u \
  tools/reference/qwen4_golden.py "$1"/*-00001-of-*.gguf "$1"/*-00002-of-*.gguf ref/qwen4-config.json "$prompts" "$out"

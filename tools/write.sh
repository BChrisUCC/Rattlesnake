#!/bin/bash
# tools/write.sh IDS COUNT SPLIT SLOTS0 SLOTS1 BATCH CONTEXT [time]: Qwen4 on the cards, held below 36 GB without swap.
cd "$(dirname "$0")/.."
M=/mnt/Stuff/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M
exec systemd-run --user --scope -q -p MemoryMax=36G -p MemorySwapMax=0 bazel-bin/tests/cards/write $M/*-00001-of-*.gguf $M/*-00002-of-*.gguf "$@"

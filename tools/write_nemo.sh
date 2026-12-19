#!/bin/bash
# tools/write_nemo.sh IDS COUNT SPLIT SLOTS0 SLOTS1 BATCH CONTEXT [time]: NemoChonk on the cards, held below 56 GB without swap.
cd "$(dirname "$0")/.."
M=/mnt/Stuff/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL
exec tools/capped.sh 56G bazel-bin/tests/cards/write $M/*-00001-of-*.gguf $M/*-00002-of-*.gguf "$@"

#!/bin/bash
# Serves NemoChonk-Nano-95B-A7B on http://127.0.0.1:8080/v1, for Unsloth and other programs that speak OpenAI's API.
# PORT=8081 ./run-nemochonk.sh uses another port, CONTEXT=65536 ./run-nemochonk.sh is faster and takes less RAM, for shorter chats,
# CACHE=4 ./run-nemochonk.sh sets RAM for earlier chats (GiB), BATCH=512 changes prefill batch size,
# and DRAFT=ngram enables suffix-lookup speculative decoding.
NAME="NemoChonk-Nano-95B-A7B-Preview"
MODEL=${NEMOCHONK:-/mnt/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
CONTEXT_DEFAULT=262144
CACHE_DEFAULT=2
BATCH_DEFAULT=2048
DRAFT_DEFAULT=none
DRAFT_K_DEFAULT=4
. "$(dirname "$(readlink -f "$0")")/tools/serve.sh"

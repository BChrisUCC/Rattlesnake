#!/bin/bash
# Serves Qwen4-35B-A3B on http://127.0.0.1:8080/v1, for Unsloth and other programs that speak OpenAI's API.
# PORT=8081 ./run-qwen4.sh uses another port, CONTEXT=65536 ./run-qwen4.sh is faster and takes less RAM, for shorter chats,
# CACHE=4 ./run-qwen4.sh sets RAM for earlier chats (GiB), BATCH=512 changes prefill batch size,
# and DRAFT=none disables suffix-lookup speculative decoding.
NAME="Qwen4-35B-A3B"
MODEL=${QWEN4:-/mnt/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
CONTEXT_DEFAULT=262144
CACHE_DEFAULT=8
BATCH_DEFAULT=1024
DRAFT_DEFAULT=ngram
DRAFT_K_DEFAULT=4
. "$(dirname "$(readlink -f "$0")")/tools/serve.sh"

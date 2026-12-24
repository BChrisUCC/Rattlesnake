#!/bin/bash
# Serves Qwen4-35B-A3B on http://127.0.0.1:8080/v1, for Unsloth and other programs that speak OpenAI's API.
# PORT=8081 ./run-qwen4.sh uses another port, CONTEXT=65536 ./run-qwen4.sh is faster and takes less RAM, for shorter chats,
# CACHE=4 ./run-qwen4.sh sets RAM for earlier chats (GiB), BATCH=512 changes prefill batch size,
# and DRAFT=none turns drafts off. By default the model's own drafter guesses 2 tokens at a time, which writes 6 to 48% faster with the same answers,
# and DRAFT=ngram drafts only what the text repeats, which leaves 0.7 GB more free on the second card.
NAME="Qwen4-35B-A3B"
MODEL=${QWEN4:-/mnt/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
CONTEXT_DEFAULT=262144
CACHE_DEFAULT=8
BATCH_DEFAULT=1024
DRAFT_DEFAULT=model
DRAFT_K_DEFAULT=2
[ "$DRAFT" != ngram ] || DRAFT_K_DEFAULT=4
. "$(dirname "$(readlink -f "$0")")/tools/serve.sh"

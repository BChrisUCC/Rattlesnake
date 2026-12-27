#!/bin/bash
# Serves Muse-Glimmer-1.5-30B on http://127.0.0.1:8080/v1, for Unsloth and other programs that speak OpenAI's or Anthropic's API.
# PORT=8081 ./run-muse-glimmer.sh uses another port, CONTEXT=262144 ./run-muse-glimmer.sh allows longer chats but halves the speed,
# CACHE=4 ./run-muse-glimmer.sh sets RAM for earlier chats (GiB), BATCH=512 changes prefill batch size,
# and DRAFT=none turns off drafts.
# It drafts with the dflash model beside the big one, if that file is there. That wrote 18 to 44% faster, but reads prompts about 12% slower and takes about 2.2 GB
# on the cards. A chat of more than about 84,000 tokens takes the 1.7 GB of its weights, and is written without drafts. For the next shorter one, the drafter comes back.
# DRAFT=ngram drafts only from the chat's own text, which helps when a text is given back.
NAME="Muse-Glimmer-1.5-30B"
MODEL=${MUSE_GLIMMER:-/mnt/Models/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}
# At most about 180,000 tokens fit with the whole model on the cards. With 262,144, 11 instead of 24 tokens/s are written.
CONTEXT_DEFAULT=163840
CACHE_DEFAULT=2
BATCH_DEFAULT=512
DRAFT_DEFAULT=ngram
DRAFT_K_DEFAULT=4
DRAFT_MODEL=${DRAFT_MODEL:-$(dirname "$MODEL")/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
if [ "$DRAFT" = model ] || { [ -z "$DRAFT" ] && [ -r "$DRAFT_MODEL" ]; }; then
    DRAFT_DEFAULT=model
    DRAFT_K_DEFAULT=2
fi
# Only matters for files that don't fit on the cards, such as UD-Q6_K_XL: layers on the processor are limited by the RAM's speed, and 16 threads get
# more of it than 8 (4.4 against 3.8 tokens/s). UD-Q4_K_XL lies on the cards as a whole.
THREADS=${THREADS:-16}
. "$(dirname "$(readlink -f "$0")")/tools/serve.sh"

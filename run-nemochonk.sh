#!/bin/bash
# Serves NemoChonk-Nano-95B-A7B on http://127.0.0.1:8080/v1, for Unsloth and other programs that speak OpenAI's API.
# PORT=8081 ./run-nemochonk.sh uses another port, CONTEXT=131072 ./run-nemochonk.sh allows longer chats.
NAME="NemoChonk-Nano-95B-A7B-Preview"
MODEL=${NEMOCHONK:-/mnt/Stuff/Models/hub/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
CONTEXT_DEFAULT=65536
. "$(dirname "$(readlink -f "$0")")/tools/serve.sh"

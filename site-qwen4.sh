#!/bin/bash
# Serves the site with Qwen4-35B-A3B on http://127.0.0.1:8080 and opens it in the browser.
# PORT=8081 ./site-qwen4.sh uses another port, OPEN=0 doesn't open the browser, and QWEN4=/path/to/model.gguf takes another file.
MODEL_FILE='models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-*.gguf'
OWN=$QWEN4
. "$(dirname "$(readlink -f "$0")")/tools/site.sh"

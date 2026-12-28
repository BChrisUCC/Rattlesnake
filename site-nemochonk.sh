#!/bin/bash
# Serves the site with NemoChonk-Nano-95B-A7B on http://127.0.0.1:8080 and opens it in the browser.
# PORT=8081 ./site-nemochonk.sh uses another port, OPEN=0 doesn't open the browser, and NEMOCHONK=/path/to/model.gguf takes another file.
MODEL_FILE='models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/*/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-*.gguf'
OWN=$NEMOCHONK
. "$(dirname "$(readlink -f "$0")")/tools/site.sh"

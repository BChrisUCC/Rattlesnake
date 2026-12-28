#!/bin/bash
# Serves the site with Muse-Glimmer-1.5-30B on http://127.0.0.1:8080 and opens it in the browser.
# PORT=8081 ./site-muse-glimmer.sh uses another port, OPEN=0 doesn't open the browser, and MUSE_GLIMMER=/path/to/model.gguf takes another file.
MODEL_FILE='models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/*/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
OWN=$MUSE_GLIMMER
. "$(dirname "$(readlink -f "$0")")/tools/site.sh"

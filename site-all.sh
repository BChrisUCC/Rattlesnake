#!/bin/bash
# Serves the site with all models on http://127.0.0.1:8080 and opens it in the browser. Choose the model on the site: it is loaded when you ask it something.
# PORT=8081 ./site-all.sh uses another port, and OPEN=0 doesn't open the browser.
. "$(dirname "$(readlink -f "$0")")/tools/site.sh"

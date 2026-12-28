#!/bin/bash
# Serves the site for one model or for all, and opens it in the browser. The site-*.sh scripts use it, with MODEL_FILE and OWN set,
# or MODEL_NAME for a model with a section in the settings file (site-all.sh sets none of them).
# The program chooses the best settings, and the site's Settings page can change them. Options after the script's name go to the program.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
program=$here/bazel-bin/app/rattlenode
models=${RATTLESNAKE_MODELS_FOLDER:-/mnt/Models/hub}
port=${PORT:-8080}

[ -x "$program" ] || { echo "The program isn't built yet. Build it with: cd $here && tools/build.sh //app:rattlenode" >&2; exit 1; }
if [ -n "$MODEL_FILE" ]; then
    # The newest download, if there are several.
    file=${OWN:-$(ls -t "$models"/$MODEL_FILE 2>/dev/null | head -n 1)}
    [ -r "$file" ] || { echo "The model file is missing: ${file:-$models/$MODEL_FILE}" >&2; exit 1; }
    chosen=(--model "$file")
    echo "Model file: $file" >&2
elif [ -n "$MODEL_NAME" ]; then
    chosen=("$MODEL_NAME")
else
    [ -d "$models" ] || { echo "The folder with the models is missing: $models" >&2; exit 1; }
    export RATTLESNAKE_MODELS_FOLDER=$models
    chosen=()
fi
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Something already answers on port $port. Stop it first, or choose another port: PORT=8081 $0" >&2
    exit 1
fi

site=http://127.0.0.1:$port
echo "The site: $site (Ctrl+C here stops it)" >&2
# Opens the browser as soon as the site answers. OPEN=0 leaves that out. "exec" below keeps this process's number, so that waiting ends with the server.
if [ "${OPEN:-1}" != 0 ] && [ -n "$DISPLAY$WAYLAND_DISPLAY" ] && command -v xdg-open >/dev/null; then
    (
        while kill -0 $$ 2>/dev/null; do
            if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then exec xdg-open "$site" >/dev/null 2>&1; fi
            sleep 0.5
        done
    ) &
fi
exec "$program" serve "${chosen[@]}" --port "$port" "$@"

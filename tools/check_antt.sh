#!/bin/bash
# Checks the AnTT smoke project from scratch, and that a planted bug is refused. Usage: tools/check_antt.sh [ANTT]
set -euo pipefail
antt=${1:-/mnt/Stuff/rattle/rattle/build/cargo/x86_64-unknown-linux-musl/release/antt}
here=$(cd "$(dirname "$0")/../tests/antt_smoke" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export ANTT_CACHE_DIR=$work/cache; mkdir "$ANTT_CACHE_DIR"
(cd "$here" && "$antt" check --no-cache src)
mkdir "$work/bad"; cp -r "$here/." "$work/bad"
sed -i 's/align32 n < n + 32/align32 n < n + 31/' "$work/bad/src/Lib.antt"
if (cd "$work/bad" && "$antt" check --no-cache src > "$work/out" 2>&1); then echo "FAIL: the planted bug was accepted"; exit 1; fi
grep -q 'align32_bounds' "$work/out" || { cat "$work/out"; echo "FAIL: refused for another reason"; exit 1; }
echo "OK: the project is accepted, and the planted bug is refused"

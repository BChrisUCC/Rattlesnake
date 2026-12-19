#!/bin/bash
# Proves and runs tests/rattle_smoke, then checks that Rattle refuses two copies with a planted bug.
set -euo pipefail
cd "$(dirname "$0")/.."
BAZEL=${BAZEL:-ref/bin/bazel}
options=(--disk_cache="$HOME/.cache/rattle-disk" --color=no --curses=no)
[ ! -d ref/distdir ] || options+=(--distdir="$PWD/ref/distdir")

"$BAZEL" build "${options[@]}" //tests/rattle_smoke
status=0; bazel-bin/tests/rattle_smoke/rattle_smoke || status=$?
[ "$status" = 42 ] || { echo "error: the program exited with $status, not 42" >&2; exit 1; }
echo "ok: proved, and exits with 42"

planted=tests/rattle_planted
trap 'rm -rf "$planted"' EXIT
plant() { # NAME SED-SCRIPT EXPECTED-TEXT [PROGRAM]
  local program=${4:-rattle_smoke}
  rm -rf "$planted"; mkdir -p "$planted"
  cp -r "tests/$program" "$planted/$1"
  sed -i "$2" "$planted/$1/src/main.rt"
  ! cmp -s "$planted/$1/src/main.rt" "tests/$program/src/main.rt" || { echo "error: no bug was planted" >&2; exit 1; }
  if "$BAZEL" build "${options[@]}" "//$planted/$1:$program" > "$planted/log" 2>&1; then
    echo "error: $1 was accepted" >&2; exit 1
  fi
  grep -q "$3" "$planted/log" || { cat "$planted/log" >&2; echo "error: $1 failed for another reason" >&2; exit 1; }
  echo "ok: $1 is refused:"; grep -m 3 "$3" "$planted/log"
}
plant overflow 's/if base > file {/if false {/' 'fits'
plant smallest 's/if most < x {/if most > x {/' 'largest'

# The same for a program that calls C. Its verdict takes the C function's contract as an axiom.
"$BAZEL" build "${options[@]}" //tests/ffi_smoke
bazel-bin/tests/ffi_smoke/ffi_smoke && echo "ok: proved with C behind it, and exits with 0"
grep '^axiom' bazel-bin/tests/ffi_smoke/*.axioms
plant ffi_unchecked 's/ || from.len() > to.len() - at {/ {/' 'copy' ffi_smoke

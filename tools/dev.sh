#!/bin/bash
# tools/dev.sh //PACKAGE:NAME [--only PREFIX]: rechecks a crate's proofs while editing. It gives no verdict.
cd "$(dirname "$0")/.."
target=$1; shift
ref/bin/bazel run --distdir="$PWD/ref/distdir" --disk_cache="$HOME/.cache/rattle-disk" --color=no --curses=no "$target.dev" -- "$@" > logs/dev.log 2>&1
status=$?
grep -vE '^$|Analyzing|mapping|^Loading|^INFO|Checking the' logs/dev.log
exit $status

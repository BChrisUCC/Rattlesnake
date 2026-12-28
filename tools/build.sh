#!/bin/bash
# tools/build.sh TARGET...: proves and builds. Exit 0 is the verdict. The whole output is in logs/build.log.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
ref/bin/bazel build --distdir="$PWD/ref/distdir" --disk_cache="$HOME/.cache/rattle-disk" --color=no --curses=no "$@" > logs/build.log 2>&1
status=$?
grep -E -A8 '^error|^ERROR|^Error' logs/build.log
echo "exit $status"
exit $status

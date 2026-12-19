#!/bin/bash
# tools/capped.sh LIMIT COMMAND...: runs a command that is stopped if it, with all that it starts, needs more memory than LIMIT
# (such as 6G). Run every test this way: one with a bug once used up all 64 GB and took the desktop's programs with it.
limit=$1; shift
exec systemd-run --user --scope -q -p MemoryMax="$limit" -p MemorySwapMax=0 "$@"

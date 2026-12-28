#!/bin/bash
# tools/package.sh PROGRAM OUT_FOLDER: the archive of a release, SHA256SUMS and install.sh. Reproducible for the same commit and program. Nothing is uploaded.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 2 ] || { echo "Usage: $0 PROGRAM OUT_FOLDER" >&2; exit 2; }
program=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2"); name=rattlesnake-linux-x86_64
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; own=$work/$name; mkdir -p "$own/completions"
# Never strip it: the program reads its own symbols, and crashes without them.
install -m 755 "$program" "$own/rattlenode"
ln -s rattlenode "$own/rattlesnake"
for shell in bash fish zsh; do "$own/rattlesnake" completion $shell > "$own/completions/rattlesnake.$shell"; done
install -m 644 LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md SECURITY.md TRUST.md "$own/"
install -Dm 644 docs/GUIDE.md "$own/docs/GUIDE.md"
install -m 755 tools/install.sh "$own/install.sh"
# No path of the computer that built it, which often has a login name.
user_esc=$(printf '%s' "$(id -un)" | sed 's/[][\.^$*+?(){}|]/\\&/g')
pwd_esc=$(printf '%s' "$PWD" | sed 's/[][\.^$*+?(){}|]/\\&/g')
if grep -aoE "/home/[A-Za-z0-9._-]+|${pwd_esc}|${user_esc}@" -r "$own" | sort -u | head -5 | grep .; then echo "These private paths are in the package." >&2; exit 1; fi
date=$(git log -1 --format=%ct)
tar --sort=name --mtime="@$date" --owner=0 --group=0 --numeric-owner -C "$work" -cf - $name | xz -T0 -6 --block-size=16MiB > "$out/$name.tar.xz"
install -m 755 tools/install.sh "$out/install.sh"
(cd "$out" && sha256sum $name.tar.xz install.sh > SHA256SUMS && ls -l && cat SHA256SUMS)

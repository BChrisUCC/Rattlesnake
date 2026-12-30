#!/bin/sh
# Installs Rattlesnake for this user, without root: install.sh [[--skip-checksum] ARCHIVE]. Without a file, the newest release is loaded and its checksum compared.
# The version before stays beside it. `install.sh --back` returns to it, and `install.sh --remove` takes the program away, but no models, chats or settings.
set -eu
WHERE=${RATTLESNAKE_FROM:-https://github.com/BChrisUCC/Rattlesnake/releases/latest/download}
NAME=rattlesnake-linux-x86_64.tar.xz
[ -n "${HOME:-}" ] || { echo "HOME isn't set, so there is no place for the program." >&2; exit 1; }
own=${XDG_DATA_HOME:-$HOME/.local/share}/rattlesnake bin=$HOME/.local/bin
say() { printf '%s\n' "$@"; }
fail() { printf 'Not installed: %s\n' "$*" >&2; exit 1; }

# The files outside of the program's own folder. Each is only touched if it is ours.
links() {
    data=${XDG_DATA_HOME:-$HOME/.local/share}
    printf '%s\n' "$bin/rattlesnake" "$bin/rattlenode"
    printf '%s\n' "$data/bash-completion/completions/rattlesnake" "${XDG_CONFIG_HOME:-$HOME/.config}/fish/completions/rattlesnake.fish" "$data/zsh/site-functions/_rattlesnake"
}
is_ours() { [ -L "$1" ] && case $(readlink "$1") in "$own"/*) true ;; *) false ;; esac; }

case ${1:-} in
--remove)
    [ -d "$own" ] || { say "Rattlesnake isn't installed in $own."; exit 0; }
    links | while IFS= read -r file; do if is_ours "$file"; then rm -f "$file"; fi; done
    rm -rf "$own"
    say "The program is gone. These stay, if they are there, until you delete them yourself:" "  settings            ${XDG_CONFIG_HOME:-$HOME/.config}/rattlesnake" "  chats, logs, numbers ${XDG_STATE_HOME:-$HOME/.local/state}/rattlenode" "  models              ~/.cache/huggingface/hub, or the folder you chose"
    exit 0 ;;
--back)
    [ -L "$own/before" ] && [ -x "$own/before/rattlenode" ] || fail "there is no version before."
    now=$(readlink "$own/current") before=$(readlink "$own/before")
    ln -sfn "$before" "$own/current"; ln -sfn "$now" "$own/before"
    say "This is $("$own/current/rattlenode" version) now."
    exit 0 ;;
--skip-checksum) ;;
-*) fail "it takes a file, --back or --remove, or --skip-checksum before a file." ;;
esac

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail "it only runs on Linux with an x86-64 processor."
for word in avx2 fma bmi2; do grep -qm1 "^flags.* $word\b" /proc/cpuinfo || fail "the processor lacks ${word}, which it needs (Intel from 2013 on, AMD from 2017 on)."; done
libc=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed 's/.* //') || true
case $libc in
'') fail "this Linux doesn't use glibc." ;;
*) [ "$(printf '%s\n' 2.38 "$libc" | sort -V | head -n1)" = 2.38 ] || fail "it needs glibc 2.38 (Ubuntu 24.04, Debian 13, Fedora 39 or newer), and here is $libc." ;;
esac
command -v xz >/dev/null || fail "the program xz is missing (package xz-utils or xz)."
if [ -r /proc/driver/nvidia/version ]; then say "Linux, processor and NVIDIA driver are fine."; else say "Linux and processor are fine. No NVIDIA driver is loaded: without it, models run on the processor alone, which is slow."; fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; trap 'rm -rf "$work"; exit 130' INT TERM
skip_checksum=0
if [ "${1:-}" = "--skip-checksum" ]; then skip_checksum=1; shift; fi
if [ $# -gt 0 ]; then
    [ -f "$1" ] || fail "there is no file $1."
    file=$1 sums=$(dirname "$1")/SHA256SUMS
else
    command -v curl >/dev/null || fail "the program curl is missing."
    say "Loading $WHERE/$NAME"
    file=$work/$NAME sums=$work/SHA256SUMS
    curl -qfL --proto '=https' --proto-redir '=https' --progress-bar -o "$file" "$WHERE/$NAME" || fail "the archive couldn't be loaded."
    curl -qfsSL --proto '=https' --proto-redir '=https' -o "$sums" "$WHERE/SHA256SUMS" || fail "the checksum couldn't be loaded."
fi
if [ -f "$sums" ]; then
    want=$(sed -n "s/^\([0-9a-f]\{64\}\)  $NAME\$/\1/p" "$sums") have=$(sha256sum < "$file" | cut -d' ' -f1)
    [ -n "$want" ] && [ "$want" = "$have" ] || fail "the archive's checksum is wrong. It may be damaged, so load it again."
    say "The checksum is right."
elif [ "$skip_checksum" = 1 ]; then
    say "Skipping SHA256SUMS comparison (--skip-checksum)."
else
    fail "there is no SHA256SUMS beside the archive (pass --skip-checksum to install without verifying)."
fi

mkdir -p "$work/new" "$own" "$bin"
tar -xJf "$file" -C "$work/new" --no-same-owner --strip-components=1 || fail "the archive can't be unpacked."
[ -x "$work/new/rattlenode" ] || fail "the archive has no program."
version=$("$work/new/rattlesnake" version) || fail "the program doesn't start on this Linux."
number=$(printf '%s' "$version" | cut -d' ' -f2 | tr -cd '0-9A-Za-z.-')
# A folder of its own for each build, so that a running server keeps its files.
folder=$own/$number-$(sha256sum < "$work/new/rattlenode" | cut -c1-8)
if [ ! -d "$folder" ]; then staging="$folder.new.$$"; rm -rf "$staging"; cp -R "$work/new" "$staging"; mv "$staging" "$folder"; fi
now=$(readlink "$own/current" 2>/dev/null || true)
if [ -n "$now" ] && [ "$now" != "$folder" ]; then ln -sfn "$now" "$own/before"; fi
ln -sfn "$folder" "$own/current"
# Only this version and the one before stay.
for old in "$own"/*; do
    if [ -d "$old" ] && [ ! -L "$old" ] && [ "$old" != "$folder" ] && [ "$old" != "$(readlink "$own/before" 2>/dev/null || true)" ]; then rm -rf "$old"; fi
done
put() {
    if [ -e "$2" ] || [ -L "$2" ]; then is_ours "$2" || { say "$2 is there already and isn't from here, so it stays as it is."; return 0; }; fi
    mkdir -p "$(dirname "$2")" && ln -sfn "$1" "$2"
}
put "$own/current/rattlenode" "$bin/rattlesnake"
put "$own/current/rattlenode" "$bin/rattlenode"
put "$own/current/completions/rattlesnake.bash" "${XDG_DATA_HOME:-$HOME/.local/share}/bash-completion/completions/rattlesnake"
put "$own/current/completions/rattlesnake.fish" "${XDG_CONFIG_HOME:-$HOME/.config}/fish/completions/rattlesnake.fish"
put "$own/current/completions/rattlesnake.zsh" "${XDG_DATA_HOME:-$HOME/.local/share}/zsh/site-functions/_rattlesnake"
say "Installed: $version, in $own."
case :$PATH: in *":$bin:"*) say "Start with:  rattlesnake" ;; *) say "Start with:  $bin/rattlesnake" "$bin isn't in PATH yet. Most Linux versions add it at the next login." ;; esac

#!/bin/bash
# Starts the server for one model. run-qwen4.sh and run-nemochonk.sh use it, with MODEL and NAME set.
# Options after the script's name go to the program, and win over those here.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
program=$here/bazel-bin/app/rattlenode
port=${PORT:-8080}
context=${CONTEXT:-$CONTEXT_DEFAULT}
cache=${CACHE:-$CACHE_DEFAULT}
batch=${BATCH:-${BATCH_DEFAULT:-1024}}
draft=${DRAFT:-${DRAFT_DEFAULT:-none}}
draft_k=${DRAFT_K:-${DRAFT_K_DEFAULT:-4}}
threads=${THREADS:-8}
drafter=()
[ "$draft" != model ] || [ -z "$DRAFT_MODEL" ] || drafter=(--draft-model "$DRAFT_MODEL")
disk_shown=off
disk=()
if [ -n "$CACHE_DISK" ]; then
    disk_shown="$CACHE_DISK, up to ${CACHE_DISK_GIB:-20} GiB"
    disk=(--cache-disk "$CACHE_DISK" --cache-disk-gib "${CACHE_DISK_GIB:-20}")
fi

[ -x "$program" ] || { echo "The program isn't built yet. Build it with: cd $here && tools/build.sh //app:rattlenode" >&2; exit 1; }
[ -r "$MODEL" ] || { echo "The model file is missing: $MODEL" >&2; exit 1; }
# HOST=0.0.0.0 lets other computers use the server. Give it a key then, see SECURITY.md.
host=${HOST:-127.0.0.1}
case $host in 0.0.0.0) check_host=127.0.0.1 ;; ::) check_host=::1 ;; *) check_host=$host ;; esac
case $check_host in *:*) shown_host="[$check_host]" ;; *) shown_host=$check_host ;; esac
if (exec 3<>"/dev/tcp/$check_host/$port") 2>/dev/null; then
    echo "Something already answers on port $port, maybe the other model. Stop it first, or choose another port: PORT=8081 $0" >&2
    exit 1
fi
# Another program on the cards, such as a model loaded in Unsloth, leaves too little room.
busy=$(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader 2>/dev/null | sort -u)
[ -z "$busy" ] || printf 'These programs already use memory on the cards. If loading fails or is slow, close them first:\n%s\n\n' "$busy" >&2

cat >&2 <<END
Loading $NAME. It takes a minute or two. Questions asked before that wait.

  Address for Unsloth   http://$shown_host:$port/v1
  Model name            $NAME
  API key               none, leave it empty
  Longest chat          $context tokens
  RAM for past chats    $cache GiB
  Past chats on disk    $disk_shown
  Prefill batch size    $batch tokens
  Draft decoding        $draft (k=$draft_k)
  CPU threads           $threads (all-fast)

Ctrl+C stops it.

END
exec "$program" -m "$MODEL" --serve --host "$host" --port "$port" --ctx-size "$context" --cache-gib "$cache" --batch-size "$batch" --threads "$threads" --cores all-fast --draft "$draft" --draft-k "$draft_k" "${drafter[@]}" "${disk[@]}" "$@"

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
# The server only takes this computer's addresses: HOST=127.0.0.1, ::1 or localhost. See SECURITY.md.
host=${HOST:-127.0.0.1}
case $host in
    *:*) shown_host="[$host]"; busy_port=0 ;;
    *) shown_host=$host; (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null && busy_port=1 || busy_port=0 ;;
esac
if [ "$busy_port" = 1 ]; then
    echo "Something already answers on port $port, maybe the other model. Stop it first, or choose another port: PORT=8081 $0" >&2
    exit 1
fi
# Another program on the cards, such as a model loaded in Unsloth, leaves too little room.
busy=$(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader 2>/dev/null | sort -u)
[ -z "$busy" ] || printf 'These programs already use memory on the cards. If loading fails or is slow, close them first:\n%s\n\n' "$busy" >&2

api_key_shown="none, leave it empty"
if [ -n "${RATTLENODE_API_KEY:-}" ]; then api_key_shown="set via RATTLENODE_API_KEY"; fi
for arg in "$@"; do
    case $arg in --api-key-file|--api-key-file=*) api_key_shown="from --api-key-file" ;; esac
done

cat >&2 <<END
Loading $NAME. It takes a minute or two. Questions asked before that wait.

  Address for Unsloth   http://$shown_host:$port/v1
  Model name            $NAME
  API key               $api_key_shown
  Longest chat          $context tokens
  RAM for past chats    $cache GiB
  Past chats on disk    $disk_shown
  Prefill batch size    $batch tokens
  Draft decoding        $draft (k=$draft_k)
  CPU threads           $threads (all-fast)

Ctrl+C stops it.

END
exec "$program" -m "$MODEL" --serve --host "$host" --port "$port" --ctx-size "$context" --cache-gib "$cache" --batch-size "$batch" --threads "$threads" --cores all-fast --draft "$draft" --draft-k "$draft_k" "${drafter[@]}" "${disk[@]}" "$@"

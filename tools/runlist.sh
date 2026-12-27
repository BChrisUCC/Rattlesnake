#!/bin/bash
# tools/runlist.sh [--list | NAME...]: runs the postponed checks and speed measurements one after the other, with nobody there.
# Without names, all steps that haven't passed yet; with names, only those, again if need be. It stops before a step while a video
# conversion runs, a program is on the cards or too little RAM is free, and never stops another program. Start it again later.
# Each step builds its worktree's program first. The worktrees are Engine-review, -graphs and -fill beside this one.
# Output: logs/runlist/NAME.log, one line for each step in logs/runlist/results.txt, passed steps in logs/runlist/done/.
here=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
self=$here/tools/runlist.sh
base=$(dirname "$here")
review=$base/Engine-review graphs=$base/Engine-graphs fill=$base/Engine-fill
out=$here/logs/runlist
nvcc=${NVCC:-/usr/local/cuda-12.9/bin/nvcc}
P=bazel-bin/app/rattlenode

# name, free RAM needed (GiB), time limit, rough time where the documents give one
STEPS="qwen4-score    30  1h   -
qwen4-tools    30  1h   -
qwen4-serve    30  30m  -
tapes-probe    8   30m  seconds
tapes-scores   30  2h   -
tapes-speed    30  3h   -
fill-score     30  4h   -
fill-checks    30  3h   -
muse-setup     30  1h   -
muse-lending   30  2h   about_20_min
muse-written   45  2h   about_half_an_hour
report         51  3h   -
settings-qwen4 30  3h   -
settings-nemo  51  3h   -
settings-muse  30  3h   -
timeline-muse  30  1h   -
timeline-qwen4 30  1h   -
server-qwen4   30  2h   -
server-muse    30  2h   -
nemo-tools     51  2h   -
nemo-score     51  3h   -"

# The model files, as the run scripts name them.
models() {
    Q=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-qwen4.sh")
    N=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-nemochonk.sh")
    M=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-muse-glimmer.sh")
    D=$(dirname "$M")/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
}

# What each step does. It runs by itself (runlist.sh --step NAME), ends with its exit code and leaves its key line with `key`.
key() { echo "$*" > "$out/$step.key"; }
build() { cd "$1" || exit 1; mkdir -p logs/speed; tools/build.sh "${@:2}" || { key "the build failed, see $1/logs/build.log"; exit 1; }; }
# Runs a command and takes its last line that matches as the key line.
last() {
    local match=$1 code=0; shift
    "$@" 2>&1 | tee "$out/$step.out" || code=$?
    key "$(grep -E "$match" "$out/$step.out" | tail -n 1)"
    return $code
}
# The summary of a run of score_calls.py.
score() { echo "$(grep -E '^[0-9]+ of [0-9]+ right' "$1"), $(sed -n 's/.*tokens written, \([0-9]*\) s\..*/\1 s/p' "$1")"; }
seconds() { sed -n 's/.*tokens written, \([0-9]*\) s\..*/\1/p' "$1"; }
# The median speed of writing of the answers after the first.
writing() { sed -n 's/^read .* wrote [0-9]* at \([0-9.]*\)\/s.*/\1/p' "$1" | tail -n +2 | sort -n | awk '{a[NR]=$1} END {if (NR) printf "%.1f", (a[int((NR+1)/2)] + a[int(NR/2)+1]) / 2}'; }

step_qwen4_score() {
    build "$review" //app:rattlenode
    tools/capped.sh 40G tools/score_calls.py $P "$Q" --out "$out/$step.jsonl" 2>&1 | tee "$out/$step.out" || return
    key "$(score "$out/$step.out") (15 of 33 before)"
}
step_qwen4_tools() { build "$review" //app:rattlenode; last 'checks pass|FAILED' tools/capped.sh 40G python3 tools/check_tools.py $P "$Q"; }
step_qwen4_serve() {
    build "$review" //app:rattlenode
    local port=8123 server start=$SECONDS
    ! curl -sf --max-time 5 "http://127.0.0.1:$port/health" > /dev/null || { key "port $port already answers"; return 1; }
    HOST=127.0.0.1 PORT=$port QWEN4=$Q tools/capped.sh 40G ./run-qwen4.sh & server=$!
    while ! curl -sf --max-time 5 "http://127.0.0.1:$port/health"; do
        kill -0 $server 2>/dev/null || { key "serve.sh ended before /health answered"; return 1; }
        sleep 2
    done
    local code=0
    curl -sf --max-time 600 -H 'Content-Type: application/json' -d '{"prompt":"The capital of Italy is","max_tokens":6,"temperature":0}' "http://127.0.0.1:$port/v1/completions" || code=1
    kill $server; wait $server
    echo
    key "serve.sh: /health after $((SECONDS - start)) s, a completion $([ $code = 0 ] && echo answered || echo FAILED)"
    return $code
}

step_tapes_probe() {
    cd "$graphs" || return
    mkdir -p logs
    "$nvcc" -O3 -std=c++17 -fmad=false -Wno-deprecated-gpu-targets -ccbin /usr/bin/g++-14 -gencode arch=compute_60,code=sm_60 \
        -gencode arch=compute_86,code=sm_86 -Iengine/gpu/shim -o "$out/tapeprobe" tools/probe/tapeprobe.cu || { key "tapeprobe didn't compile"; return 1; }
    : > "$out/$step.out"
    local card
    for card in 0 1; do tools/capped.sh 4G "$out/tapeprobe" $card 2>&1 | tee -a "$out/$step.out" || { key "tapeprobe $card failed"; return 1; }; done
    # Go on only if on each card every group of 6 and 12 kernels is faster as a tape, on one of the two streams, and no bits differ.
    local verdict
    verdict=$(awk '/OTHER BITS/ {bits++}
        /^ *(6|12) kernels/ {all++; a = t = p = 0
            for (i = 1; i < NF; i++) { if ($i == "alone") a = $(i+1); if ($i == "tape" && $(i+1) == "apart") p = $(i+2); else if ($i == "tape") t = $(i+1) }
            if ((t && t < a) || (p && p < a)) faster++ }
        END {printf "%d of %d groups of 6 and 12 faster as a tape, %d lines with other bits: %s", faster, all, bits, (all == 8 && faster == all && !bits) ? "go on" : "STOP"}' "$out/$step.out")
    key "$verdict"
    [[ $verdict == *"go on" ]]
}
step_tapes_scores() {
    build "$graphs" //tests/cards:write
    python3 -c "import json
for p in json.load(open('tests/golden/qwen4/prompts.json')): print(*p['ids'])" > "$out/$step.ids" || return
    local t
    for t in 0 1 2; do
        rm -f "$out/$step.$t.bin"
        RATTLE_TAPES=$t SCORES=$out/$step.$t.bin tools/capped.sh 36G bazel-bin/tests/cards/write "$Q" "${Q/-00001-of-/-00002-of-}" \
            "$out/$step.ids" 32 plan 0 0 1024 4096 > "$out/$step.$t.written" || { key "write failed with RATTLE_TAPES=$t"; return 1; }
        [ -s "$out/$step.$t.bin" ] || { key "no scores with RATTLE_TAPES=$t"; return 1; }
    done
    local told='' code=0
    for t in 1 2; do
        if cmp -s "$out/$step.0.bin" "$out/$step.$t.bin"; then told+=" $t=equal"; else told+=" $t=DIFFERENT"; code=1; fi
    done
    key "scores with RATTLE_TAPES against without:$told"
    return $code
}
step_tapes_speed() {
    build "$graphs" //app:rattlenode
    # The texts of report.sh, which it makes when they are missing.
    [ -s logs/report/ids/qwen4_ids ] || tools/report.sh qwen4 runlist-texts || { key "no texts: report.sh failed"; return 1; }
    awk 'NR == 1 {print} {print; print}' logs/report/ids/qwen4_ids > "$out/$step.ids"
    local draft t told='' best=0 log base_speed speed
    for draft in none model; do
        told+="draft $draft:"
        for t in 0 1 2; do
            log=logs/speed/qwen4-runlist-tapes$t-$draft
            RATTLE_TAPES=$t IDS=$out/$step.ids tools/speed.sh qwen4 runlist-tapes$t-$draft --draft $draft --draft-k 2 || { key "speed.sh failed with RATTLE_TAPES=$t, draft $draft"; return 1; }
            speed=$(writing $log.err)
            [ -n "$speed" ] || { key "no speeds in $log.err"; return 1; }
            if [ $t = 0 ]; then base_speed=$speed; told+=" 0=$speed"
            else
                told+=" $t=$speed($(awk -v a="$speed" -v b="$base_speed" 'BEGIN {printf "%+.1f%%", 100 * (a / b - 1)}'))"
                cmp -s logs/speed/qwen4-runlist-tapes0-$draft.out $log.out || told+=" ANOTHER TEXT"
            fi
        done
        told+="; "
    done
    key "written tok/s by RATTLE_TAPES, ${told}keep only if 2% faster with the same text"
}

step_fill_score() {
    build "$fill" //app:rattlenode
    local name model f told='' a b same
    for name in muse qwen4; do
        if [ $name = muse ]; then model=$M; else model=$Q; fi
        for f in 0 1; do
            RATTLE_FILL=$f tools/capped.sh 40G tools/score_calls.py $P "$model" --out "$out/$step.$name$f.jsonl" 2>&1 | tee "$out/$step.$name$f.out" || { key "score_calls failed: $name, RATTLE_FILL=$f"; return 1; }
        done
        a=$(seconds "$out/$step.${name}0.out") b=$(seconds "$out/$step.${name}1.out")
        if cmp -s <(grep -E '^(right|WRONG)' "$out/$step.${name}0.out") <(grep -E '^(right|WRONG)' "$out/$step.${name}1.out"); then same="same verdicts"; else same="OTHER VERDICTS"; fi
        told+="$name: without $(score "$out/$step.${name}0.out"), with $(score "$out/$step.${name}1.out") ($(awk -v a="$a" -v b="$b" 'BEGIN {if (a) printf "%+.0f%% time", 100 * (b / a - 1)}'), $same); "
    done
    key "$told"
}
step_fill_checks() {
    build "$fill" //app:rattlenode
    local name model check code=0 told=''
    for name in muse qwen4; do
        if [ $name = muse ]; then model=$M; else model=$Q; fi
        for check in check_tools check_answers; do
            if RATTLE_FILL=1 tools/capped.sh 40G python3 tools/$check.py $P "$model"; then told+=" $name $check ok,"; else told+=" $name $check FAILED,"; code=1; fi
        done
    done
    key "RATTLE_FILL=1:${told%,}"
    return $code
}

step_muse_setup() { build "$review" //app:rattlenode; last 'third new chat|FAILED$' tools/capped.sh 40G python3 tools/check_setup.py $P "$M" --ctx-size 65536; }
step_muse_lending() { build "$review" //app:rattlenode; BOTH=0 last 'all ok|FAILED$' tools/capped.sh 30G python3 tools/check_lending.py $P "$M" "$D"; }
step_muse_written() { build "$review" //app:rattlenode //tests/cards:write //tests/cards:check; MUSE_GLIMMER=$M last . tools/check_generation_muse.sh; }
step_report() { build "$review" //app:rattlenode; last 'Kept in|FAILED' tools/report.sh all runlist; }

settings() {
    local name=$1; shift
    build "$review" //app:rattlenode
    [ -s "logs/report/ids/${name}_ids" ] || { key "no texts: run the report step first"; return 1; }
    local code=0
    tools/settings.py "$name" "$@" 2>&1 | tee "$out/$step.out" || code=1
    grep -q FAILED "$out/$step.out" && code=1
    key "$# settings, $(grep -c FAILED "$out/$step.out") failed, $(grep -c 'another text' "$out/$step.out") with another text; table in $step.log"
    return $code
}
step_settings_qwen4() { settings qwen4 '' '--batch-size 512' '--batch-size 2048' '--threads 6' '--threads 12' '--draft-k 4' '--draft none'; }
step_settings_nemo() { settings nemochonk '' '--batch-size 1024' '--batch-size 4096' '--threads 6' '--threads 12' '--draft ngram'; }
step_settings_muse() { settings muse '' '--batch-size 256' '--batch-size 1024' '--threads 8' '--threads 24' '--draft-k 2' '--draft-k 8'; }

timeline() {
    local name=$1 model=$2; shift 2
    build "$review" //app:rattlenode
    [ -s "logs/report/ids/${name}_ids" ] || { key "no texts: run the report step first"; return 1; }
    tools/timeline.sh 40G "$out/$step.json" $P -m "$model" --backend cuda --cores all-fast --temp 0 --draft none "$@" -n 128 --bench "logs/report/ids/${name}_ids" || return
    key "trace in $out/$step.json, $(du -h "$out/$step.json" | cut -f1)"
}
step_timeline_muse() { timeline muse "$M" --ctx-size 32768 --batch-size 512 --threads 16; }
step_timeline_qwen4() { timeline qwen4 "$Q" --ctx-size 65536 --batch-size 1024 --threads 8; }

step_server_qwen4() { build "$review" //app:rattlenode; last 'all checks pass|FAILED$' tools/capped.sh 28G python3 tools/check_server.py $P "$Q" --draft model; }
step_server_muse() {
    build "$review" //app:rattlenode
    RATTLE_BOTH=2048 last 'all checks pass|FAILED$' tools/capped.sh 30G python3 tools/check_server.py $P "$M" --ctx-size 98304 --draft model --draft-model "$D"
}
step_nemo_tools() { build "$review" //app:rattlenode; last 'checks pass|FAILED' tools/capped.sh 57G python3 tools/check_tools.py $P "$N"; }
step_nemo_score() {
    build "$review" //app:rattlenode
    tools/capped.sh 57G tools/score_calls.py $P "$N" --out "$out/$step.jsonl" 2>&1 | tee "$out/$step.out" || return
    key "$(score "$out/$step.out")"
}

# A step, in its own process.
if [ "$1" = --step ]; then
    step=$2
    set -o pipefail
    models
    "step_${step//-/_}"
    exit
fi

names() { awk '{print $1}' <<< "$STEPS"; }
needs() { case $1 in tapes-scores) echo tapes-probe;; tapes-speed) echo tapes-scores;; esac; }

if [ "$1" = --list ]; then
    while read -r name ram limit time; do
        state="not run"
        line=$(grep -s "^$name |" "$out/results.txt" | tail -n 1)
        [ -z "$line" ] || state="failed or skipped"
        [ ! -e "$out/done/$name" ] || state=passed
        printf '%-15s %-18s %s\n' "$name" "$state" "${time//_/ }"
    done <<< "$STEPS"
    exit
fi

for name in "$@"; do names | grep -qxF -- "$name" || { echo "no step is called $name; see --list" >&2; exit 2; }; done
mkdir -p "$out/done"
exec 9> "$out/lock"
flock -n 9 || { echo "another runlist.sh is running" >&2; exit 1; }

video() {
    local found=''
    pgrep -x ffmpeg > /dev/null && found+=" ffmpeg"
    pgrep -x HandBrakeCLI > /dev/null && found+=" HandBrakeCLI"
    pgrep -f 'tv_standardize\.py' > /dev/null && found+=" tv_standardize.py"
    echo "$found"
}
# Why a step that needs $1 GiB can't start now, or nothing.
blocked() {
    local found busy free
    found=$(video)
    [ -z "$found" ] || { echo "the video conversion runs:$found"; return; }
    busy=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader) || { echo "nvidia-smi failed"; return; }
    [ -z "$busy" ] || { echo "the cards are in use: ${busy//$'\n'/; }"; return; }
    free=$(free -m | awk '/^Mem:/ {print $7}')
    [ "$free" -ge $(($1 * 1024)) ] || echo "$((free / 1024)) GiB of RAM are free, $1 are needed"
}
result() { echo "$1 | $(date '+%F %T') | exit $2 | $3 s | $4" | tee -a "$out/results.txt"; }

child=
trap '[ -z "$child" ] || kill $child 2>/dev/null; exit 130' INT TERM HUP
failed=0
for name in $(names); do
    if [ $# -gt 0 ]; then
        [[ " $* " == *" $name "* ]] || continue
    else
        [ ! -e "$out/done/$name" ] || continue
    fi
    read -r _ ram limit _ <<< "$(grep "^$name " <<< "$STEPS")"
    need=$(needs "$name")
    if [ -n "$need" ] && [ ! -e "$out/done/$need" ]; then
        result "$name" - 0 "skipped: $need hasn't passed"; failed=1; continue
    fi
    why=$(blocked "$ram")
    if [ -n "$why" ]; then echo "stopped before $name: $why" | tee -a "$out/results.txt"; exit 1; fi

    rm -f "$out/done/$name" "$out/$name.key"
    echo "$name: running, at most $limit, output in $out/$name.log"
    start=$SECONDS
    # timeout gives the step its own group of processes, all of which the limit ends.
    timeout -k 60 "$limit" bash "$self" --step "$name" > "$out/$name.log" 2>&1 9>&- & child=$!
    wait $child; code=$?
    # What the step itself left running.
    kill -TERM -- -$child 2>/dev/null && sleep 5
    child=
    line=$(cat "$out/$name.key" 2>/dev/null)
    [ -n "$line" ] || line=$(grep -v '^ *$' "$out/$name.log" | tail -n 1)
    [ $code != 124 ] || line="time limit of $limit reached; $line"
    found=$(video)
    [ -z "$found" ] || line="NOT A RESULT, the video conversion ran at the end:$found; $line"
    result "$name" $code $((SECONDS - start)) "${line:0:600}"
    if [ $code = 0 ] && [ -z "$found" ]; then touch "$out/done/$name"; else failed=1; fi
done
exit $failed

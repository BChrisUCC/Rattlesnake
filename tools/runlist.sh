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
report         50  3h   -
starts         30  1h   2_min
server-qwen4   30  2h   10_min
setup-qwen4    30  1h   5_min
muse-accuracy  30  1h   6_min
muse-lending   30  1h   10_min
nemo-tools     50  1h   5_min
tapes          30  1h   1_to_10_min
fill           30  1h   6_min
joined-same    50  2h   -
joined-text    50  2h   4_min
joined-draw    30  2h   -
joined-lookup  30  1h   -
marks          50  1h   -
together-speed 50  4h   -
keep           50  2h   -
room           30  2h   -
turn           50  2h   some_minutes"

# The model files, as the run scripts name them.
models() {
    Q=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-qwen4.sh")
    N=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-nemochonk.sh")
    M=$(sed -n 's/^MODEL=.*:-\(.*\)}$/\1/p' "$review/run-muse-glimmer.sh")
    D=$(dirname "$M")/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
}

# What each step does. It runs by itself (runlist.sh --step NAME), ends with its exit code and leaves its key line with `key`.
key() { echo "$*" > "$out/$step.key"; }
# The build server ends before anything is measured, for its memory.
build() {
    cd "$1" || exit 1; mkdir -p logs/speed
    tools/build.sh "${@:2}" || { key "the build failed, see $1/logs/build.log"; exit 1; }
    ref/bin/bazel shutdown
}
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

# Shortened on 2026-12-27: what a passed step covers already, repeats and comparisons of settings are gone, and two ideas on branches of their own
# stop early if they gain too little. Their longer checks are due only if they gain enough.
tapes_probe() {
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
step_tapes() {
    tapes_probe || { [[ $(cat "$out/$step.key") == *STOP ]] && return 0; return 1; }
    build "$graphs" //app:rattlenode
    local told='' t
    for t in 0 1 2; do RATTLE_TAPES=$t IDS=$here/logs/report/ids/qwen4_ids pace run-tapes$t qwen4 --draft none || return; done
    key "$told worth its check of the scores only if 2% faster"
}
step_fill() {
    build "$fill" //app:rattlenode
    local f told=''
    for f in 0 1; do
        RATTLE_FILL=$f tools/capped.sh 40G tools/score_calls.py $P "$Q" --out "$out/$step.$f.jsonl" 2>&1 | tee "$out/$step.$f.out" || { key "failed with RATTLE_FILL=$f"; return 1; }
        told+=" RATTLE_FILL=$f: $(score "$out/$step.$f.out");"
    done
    cmp -s <(grep -E '^(right|WRONG)' "$out/$step.0.out") <(grep -E '^(right|WRONG)' "$out/$step.1.out") && told+=" same verdicts" || told+=" OTHER VERDICTS"
    key "$told; worth more checks only if 5% faster with the same verdicts"
}

step_setup_qwen4() { build "$review" //app:rattlenode; last 'third new chat|FAILED$' tools/capped.sh 40G python3 tools/check_setup.py $P "$Q" --ctx-size 65536; }
# The limit is lowered to 4,096 tokens: the same steps as with the real one, without the 20 minutes of reading.
step_muse_lending() { build "$review" //app:rattlenode; last 'all ok|FAILED$' tools/capped.sh 30G python3 tools/check_lending.py $P "$M" "$D"; }
# Muse Glimmer's accuracy against the kept outputs of the official code for the same texts, which saves its half hour.
step_muse_accuracy() {
    build "$review" //tests/cards:write //tests/cards:check
    local from=$base/Engine-kernels/tests/golden/greedy_muse PY=ref/.venv/bin/python code=0
    tools/capped.sh 30G bazel-bin/tests/cards/write "$M" "$from/ids" 32 plan 0 0 512 4096 > "$out/$step.written" || { key "write failed"; return 1; }
    cmp "$out/$step.written" "$from/written" || { key "OTHER TEXTS: tools/check_generation_muse.sh has to run"; return 1; }
    { tools/capped.sh 30G $PY tools/check_qwen4.py bazel-bin/tests/cards/check "$M" "$from" "$out/$step.work" --final || code=1
      $PY tools/check_greedy.py "$from/prompts.json" "$from" "$out/$step.work" || code=1; } > "$out/$step.out" 2>&1
    cat "$out/$step.out"
    key "the same 24 texts; $(tail -n 2 "$out/$step.out" | tr '\n' ' ')"
    return $code
}


step_report() { build "$review" //app:rattlenode; last 'Kept in|FAILED' tools/report.sh all runlist; }

timeline() {
    local name=$1 model=$2; shift 2
    build "$review" //app:rattlenode
    [ -s "logs/report/ids/${name}_ids" ] || { key "no texts: run the report step first"; return 1; }
    tools/timeline.sh 57G "$out/$step.json" $P -m "$model" --backend cuda --cores all-fast --temp 0 --draft none "$@" -n 128 --bench "logs/report/ids/${name}_ids" || return
    key "trace in $out/$step.json, $(du -h "$out/$step.json" | cut -f1)"
}
step_timeline_muse() { timeline muse "$M" --ctx-size 32768 --batch-size 512 --threads 16; }
step_timeline_nemo() { timeline nemochonk "$N" --ctx-size 65536 --batch-size 2048 --threads 8; }
step_timeline_qwen4() { timeline qwen4 "$Q" --ctx-size 65536 --batch-size 1024 --threads 8; }

step_server_qwen4() { build "$review" //app:rattlenode; last 'all checks pass|FAILED$' tools/capped.sh 28G python3 tools/check_server.py $P "$Q" --draft model; }
step_nemo_tools() { build "$review" //app:rattlenode; last 'checks pass|FAILED' tools/capped.sh 57G python3 tools/check_tools.py $P "$N"; }

# The program of before the joined speedups and of before this branch, for comparison.
old=$base/Engine-plan2/$P
# The texts of the report as single lines, or one long text of about $2 tokens made of them.
texts() { [ -s "logs/report/ids/$1_ids" ] || { key "no texts: run the report step first"; return 1; }; }
long_text() { awk -v most="$2" '{line = $0} END {n = split(line, own, " "); for (i = 0; i < most; i++) printf "%s ", own[i % n + 1]; print ""}' "logs/report/ids/$1_ids"; }
# Speeds of one run: its median of reading and of writing after the first answer.
reading() { sed -n 's/^read [0-9]* tokens at \([0-9.]*\)\/s.*/\1/p' "$1" | tail -n +2 | paste -sd/; }
# Runs speed.sh with a program and says how fast it was: LABEL MODEL OPTIONS. Its texts are IDS.
pace() {
    local label=$1 name=$2; shift 2
    tools/speed.sh "$name" "$label" "$@" || { key "speed.sh failed: $label"; return 1; }
    told+=" $label: read $(reading "logs/speed/$name-$label.err"), wrote $(writing "logs/speed/$name-$label.err");"
}
# Whether two runs wrote the same: --bench prints a fingerprint of each text. The build of before doesn't have it.
same() {
    local a b
    a=$(grep '^text ' "logs/speed/$1.err") b=$(grep '^text ' "logs/speed/$2.err")
    if [ -z "$a" ] || [ -z "$b" ]; then told+=" texts not compared;"; elif [ "$a" = "$b" ]; then told+=" same text;"; else told+=" ANOTHER TEXT;"; fi
}
step_joined_same() {
    build "$review" //app:rattlenode
    local told='' name draft heat
    export IDS TOKENS=256
    for name in qwen4 nemochonk; do
        texts $name || return
        IDS=logs/report/ids/${name}_ids
        for heat in 0 1; do
            BIN=$old pace run-old-t$heat $name --temp $heat --seed 7 && pace run-new-t$heat $name --temp $heat --seed 7 || return
            same $name-run-old-t$heat $name-run-new-t$heat
        done
    done
    BIN=$old pace run-old-draft qwen4 --temp 1 --seed 7 --draft model --draft-k 2 && pace run-new-draft qwen4 --temp 1 --seed 7 --draft model --draft-k 2 || return
    same qwen4-run-old-draft qwen4-run-new-draft
    key "$told"
}
# The words of answers from the build of before and this one, greedy and drawn.
step_joined_text() {
    build "$review" //app:rattlenode
    local told='' name model heat label bin plain
    { echo "Explain how the program below reads a long prompt, then list what could be faster."; head -c 9000 docs/PERFORMANCE_PLAN.md; } > "$out/$step.txt"
    for name in qwen4 nemochonk; do
        # Only the answer goes to stdout, and NemoChonk always thinks first.
        if [ $name = qwen4 ]; then model=$Q plain="--think off"; else model=$N plain=--raw; fi
        for heat in 0 1; do
            for label in old old2 new; do
                if [ $label = new ]; then bin=$P; else bin=$old; fi
                tools/capped.sh 57G "$bin" -m "$model" -f "$out/$step.txt" --ctx-size 65536 --batch-size 1024 --threads 8 --cores all-fast --draft none $plain --temp $heat --seed 7 -n 400 \
                    > "$out/$step.$label" 2> "$out/$step.$label.err" || { key "failed: $name $label"; return 1; }
            done
            [ $(stat -c %s "$out/$step.old") -gt 500 ] || { key "no text: $name"; return 1; }
            for label in old2 new; do
                told+=" $name temp $heat old-$label: $(cmp "$out/$step.old" "$out/$step.$label" > /dev/null && echo same || echo "differs at byte $(cmp "$out/$step.old" "$out/$step.$label" 2>&1 | sed 's/.*byte \([0-9]*\).*/\1/')");"
            done
        done
    done
    key "$told"
}
step_joined_draw() {
    build "$review" //app:rattlenode
    local told='' t
    texts qwen4 && texts muse || return
    export TOKENS=512 RATTLE_SHARED_DRAW
    for t in 0 1; do RATTLE_SHARED_DRAW=$t IDS=logs/report/ids/qwen4_ids pace run-shared$t qwen4 --temp 1 --seed 7 --draft model --draft-k 2 || return; done
    same qwen4-run-shared0 qwen4-run-shared1
    for t in 0 1; do RATTLE_SHARED_DRAW=$t IDS=logs/report/ids/muse_ids pace run-shared$t muse --temp 1 --seed 7 --draft model --draft-model "$D" --draft-k 2 || return; done
    same muse-run-shared0 muse-run-shared1
    key "$told"
}
step_joined_lookup() {
    build "$review" //app:rattlenode
    local told='' bin label
    { echo "Repeat this document word for word, without any comment."; head -c 24000 docs/BUILD.md; } > "$out/$step.txt"
    for label in old new; do
        if [ $label = old ]; then bin=$old; else bin=$P; fi
        tools/capped.sh 40G "$bin" -m "$Q" -f "$out/$step.txt" --think off --ctx-size 65536 --batch-size 1024 --threads 8 --cores all-fast --draft ngram --draft-k 4 --temp 0 -n 7000 \
            > "$out/$step.$label.out" 2> "$out/$step.$label.err" || { key "the $label program failed"; return 1; }
        told+=" $label: $(sed -n 's/.*\(wrote [0-9]* at [0-9.]*\/s\).*/\1/p' "$out/$step.$label.err" | tail -n 1);"
    done
    cmp -s "$out/$step.old.out" "$out/$step.new.out" && told+=" same text" || told+=" ANOTHER TEXT"
    key "$told"
}
# Marks that are taken while the cards read, and batches that go through a block together: the same bits as without.
step_marks() {
    build "$review" //tests/cards:back //tests/cards:write
    texts nemochonk || return
    local t code=0 told='' ids=$out/$step.ids
    { sed -n 3p logs/report/ids/nemochonk_ids | cut -d' ' -f1-2600; sed -n 2p logs/report/ids/nemochonk_ids; } > "$ids"
    for t in 1 2 4; do
        RATTLE_TOGETHER=$t tools/capped.sh 57G bazel-bin/tests/cards/back "$N" "${N/-00001-of-/-00002-of-}" "$ids" 256 8192 | tee "$out/$step.$t.out" || code=1
        told+=" back with $t: $(tail -n 1 "$out/$step.$t.out");"
        grep -q 'no marks on the way' "$out/$step.$t.out" && { told+=" NO MARKS ON THE WAY;"; code=1; }
        rm -f "$out/$step.$t.bin"
        RATTLE_TOGETHER=$t SCORES=$out/$step.$t.bin tools/capped.sh 57G bazel-bin/tests/cards/write "$N" "${N/-00001-of-/-00002-of-}" "$ids" 1 plan 0 0 256 4096 > /dev/null || code=1
        [ -s "$out/$step.$t.bin" ] || { told+=" NO SCORES;"; code=1; }
        # The slots differ with the memory that groups take, but the cards compute all experts here, so the bits should not.
        [ $t = 1 ] || { cmp -s "$out/$step.1.bin" "$out/$step.$t.bin" && told+=" same bits;" || told+=" OTHER BITS;"; }
    done
    key "$told"
    return $code
}
step_together_speed() {
    build "$review" //app:rattlenode
    texts nemochonk || return
    local told='' t
    { sed -n 1p logs/report/ids/nemochonk_ids; sed -n 3p logs/report/ids/nemochonk_ids; long_text nemochonk 32000; long_text nemochonk 100000; } > "$out/$step.ids"
    export IDS=$out/$step.ids TOKENS=256
    BIN=$old pace run-long-old nemochonk --ctx-size 262144 || return
    for t in 1 2 4; do RATTLE_TOGETHER=$t pace run-long$t nemochonk --ctx-size 262144 || return; done
    key "$told keep more than 1 only if 32,000 or 100,000 tokens are read 5% faster and writing isn't 1% slower"
}
step_keep() {
    build "$review" //app:rattlenode
    local told='' t
    for t in 0 1 0 1; do
        RATTLE_KEEP=$t tools/capped.sh 57G python3 tools/measure_chats.py follow $P "$N" --ctx-size 65536 --batch-size 2048 --threads 8 --cores all-fast | tee "$out/$step.out" || { key "failed with $t"; return 1; }
        told+=" $t: $(tail -n 1 "$out/$step.out");"
    done
    key "$told"
}
step_room() {
    build "$review" //app:rattlenode
    local told='' t
    for t in 0 8000; do
        tools/capped.sh 40G python3 tools/measure_chats.py room $P "$Q" --ctx-size 16384 --batch-size 1024 --threads 8 --cores all-fast --answer-room $t | tee "$out/$step.$t.out" || { key "failed with $t"; return 1; }
        told+=" --answer-room $t: $(tail -n 1 "$out/$step.$t.out");"
    done
    key "$told"
}

# The first answer after a start, with the start of an earlier chat read again and without.
step_starts() { build "$review" //app:rattlenode; last 'first answer|FAILED' tools/capped.sh 40G python3 tools/check_starts.py $P "$Q" --ctx-size 65536 --batch-size 1024 --threads 8 --cores all-fast; }

# NemoChonk's accuracy with all that the branches changed and RATTLE_TURN=1, against the kept outputs of an earlier check.
step_turn() {
    cd "$review" || return
    last 'texts|FAILED|agree|top' tools/check_turn.sh "$base/Engine/tests/golden/greedy_nemo"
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

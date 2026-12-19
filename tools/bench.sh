#!/bin/bash
# tools/bench.sh [MODEL...]: the speeds of `rattlenode` for qwen4 and nemochonk on the CPU, each card alone and both cards.
# Each run reads the same texts (tests/bench/MODEL, token numbers made by the model's own tokenizer) and writes 128 tokens
# after each, always the likeliest. Run it on an idle machine. It takes about 20 minutes, mostly for loading.
# The results go to standard output as a Markdown table, and each run's whole output to logs/bench/.
cd "$(dirname "$0")/.."
H=/mnt/Stuff/Models/hub
qwen4=($H/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M/*-00001-of-*.gguf)
nemochonk=($H/models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/25d0e9572ce7fec24a70273d1b1e745f5f052290/UD-Q4_K_XL/*-00001-of-*.gguf)
mkdir -p logs/bench
echo "| Model | Where | Read, tokens/s | Written, tokens/s | Uses of experts with a slot | Swap, bytes |"
echo "|---|---|---|---|---|---|"
for model in "${@:-qwen4 nemochonk}"; do
  for name in $model; do
    path=${name}[0]
    for where in "cpu" "cuda --gpu 0" "cuda --gpu 1" "cuda"; do
      case $where in cpu) title="CPU, 8 threads";; *0) title="3060 Ti and CPU";; *1) title="P100 and CPU";; *) title="Both cards and CPU";; esac
      log="logs/bench/$name ${where// /_}"
      # shellcheck disable=SC2086
      if line=$(tools/capped.sh 56G bazel-bin/app/rattlenode -m "${!path}" --backend $where --temp 0 --ctx-size 4096 -n 128 --bench tests/bench/$name 2> "$log"); then
        echo "$line" >> "$log"
        echo "$line" | sed -E "s#read ([0-9]+) tokens at ([0-9.]+)/s, wrote ([0-9]+) at ([0-9.]+)/s, ([0-9.]+%|no) hits, (.*) bytes in swap#| $name | $title | \2 | \4 | \5 | \6 |#"
      else
        echo "| $name | $title | doesn't run: $(tail -1 "$log") | | | |"
      fi
    done
  done
done

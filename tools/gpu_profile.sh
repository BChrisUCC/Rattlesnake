#!/bin/bash
# tools/gpu_profile.sh SPLIT SLOTS0 SLOTS1: how long each kernel takes on each card, for one text with 136 new tokens.
cd "$(dirname "$0")/.."
rm -f logs/trace.*
M=/mnt/Stuff/Models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_M
systemd-run --user --scope -q -p MemoryMax=44G -p MemorySwapMax=0 nsys profile --trace=cuda --sample=none --cpuctxsw=none -o logs/trace --export=sqlite \
  bazel-bin/tests/cards/write $M/*-00001-of-*.gguf $M/*-00002-of-*.gguf logs/one_ids 136 "$1" "$2" "$3" 32 4096 2>&1 | grep 'read \|rror'
python3 - <<'P'
import sqlite3
d = sqlite3.connect('logs/trace.sqlite')
names = dict(d.execute('select id, value from StringIds'))
end = d.execute('select max(end) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
# Only the last 100 tokens: from the 100th output product before the last one.
kinds = {}
rows = d.execute('select deviceId, demangledName, start, end, gridX*gridY*gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
marks = [r[2] for r in rows if r[4] == 248320 or r[4] * 8 == 248320 or r[4] * 4 == 248320][-101:]
first, last = marks[0], marks[-1]; n = len(marks) - 1
for dev, name, a, b, grid, block in rows:
    if first <= a < last:
        key = (dev, names[name].split('(')[0].replace('void ', ''), grid, block); t = kinds.setdefault(key, [0, 0]); t[0] += b - a; t[1] += 1
busy = sum(t[0] for t in kinds.values())
print(f'{n} tokens, {(last - first) / n / 1e6:.2f} ms each, kernels run for {busy / n / 1e6:.2f} ms of them, {sum(t[1] for t in kinds.values()) / n:.0f} kernels a token')
for key, t in sorted(kinds.items(), key=lambda x: -x[1][0])[:45]:
    print(f'card {key[0]} {key[1][:34]:34s} {key[2]:7d} blocks of {key[3]:4d}: {t[0] / n / 1e6:6.3f} ms a token, {t[1] / n:5.1f} times {t[0] / t[1] / 1e3:6.1f} us')
P

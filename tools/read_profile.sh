#!/bin/bash
# tools/read_profile.sh LIMIT SHARD1 SHARD2 IDS [BATCH]: how long each kind of kernel runs on each card while the texts in IDS are read.
cd "$(dirname "$0")/.."
rm -f logs/trace_read.*
tools/capped.sh "$1" nsys profile --trace=cuda --sample=none --cpuctxsw=none -o logs/trace_read --export=sqlite \
  bazel-bin/tests/cards/write "$2" "$3" "$4" 1 plan 0 0 "${5:-32}" 4096 2>&1 | grep 'read \|rror'
python3 - <<'P'
import sqlite3
d = sqlite3.connect('logs/trace_read.sqlite'); names = dict(d.execute('select id, value from StringIds')); kinds = {}
rows = d.execute('select deviceId, demangledName, start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
first, last = rows[0][2], max(r[3] for r in rows)
for dev, name, a, b in rows:
    t = kinds.setdefault((dev, names[name].split('(')[0].replace('void ', '')), [0, 0]); t[0] += b - a; t[1] += 1
print(f'{(last - first) / 1e6:.0f} ms from the first kernel to the last')
for dev in sorted({k[0] for k in kinds}): print(f'card {dev}: kernels run for {sum(t[0] for k, t in kinds.items() if k[0] == dev) / 1e6:.0f} ms')
for k, t in sorted(kinds.items(), key=lambda x: -x[1][0])[:16]: print(f'card {k[0]} {k[1][:44]:44s} {t[0] / 1e6:7.1f} ms, {t[1]} times')
P

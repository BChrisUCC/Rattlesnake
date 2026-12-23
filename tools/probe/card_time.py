#!/usr/bin/env python3
"""tools/probe/card_time.py FILE.sqlite [LAST]: where the cards' time goes in the last LAST (0.5) seconds of an nsys recording.

Record with: nsys profile -t cuda -s none -o FILE PROGRAM, then nsys export --type sqlite FILE.nsys-rep
For each card: how long kernels and copies ran, how long the card had nothing to do, and the kernels by total time."""
import sqlite3, sys
from collections import defaultdict
db = sqlite3.connect(sys.argv[1]); last = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
names = dict(db.execute("select id, value from StringIds"))
kernels = list(db.execute("select start, end, deviceId, shortName, gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL"))
copies = list(db.execute("select start, end, deviceId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY"))
end = max(k[1] for k in kernels); start = end - last * 1e9
print(f"the last {last} s")
for card in sorted({k[2] for k in kernels}):
    ours = sorted([(s, e, names[n]) for s, e, d, n, _ in kernels if d == card and s >= start])
    moved = sorted([(s, e, {1: "copy to the card", 2: "copy from the card"}.get(k, f"copy {k}")) for s, e, d, k, b in copies if d == card and s >= start])
    busy, gaps, at = 0, [], None
    for s, e, _ in sorted(ours + moved):
        if at is not None and s > at: gaps.append(s - at)
        busy += max(0, e - max(s, at or s)); at = max(at or e, e)
    print(f"card {card}: {len(ours)} kernels, {len(moved)} copies, busy {busy/1e6:.1f} ms of {last*1e3:.0f}")
    small = [g for g in gaps if g < 20000]
    print(f"  gaps: {len(small)} under 20 us, {sum(small)/1e6:.1f} ms; {len(gaps)-len(small)} longer, {(sum(gaps)-sum(small))/1e6:.1f} ms")
    by = defaultdict(lambda: [0, 0])
    for s, e, n in ours + moved: by[n][0] += 1; by[n][1] += e - s
    for n, (c, t) in sorted(by.items(), key=lambda x: -x[1][1])[:26]: print(f"  {n:28} {c:6} times {t/1e6:8.2f} ms {t/c/1e3:7.1f} us each")
calls = defaultdict(lambda: [0, 0])
for s, e, n in db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start >= ?", (start,)): calls[names[n].split("_v")[0]][0] += 1; calls[names[n].split("_v")[0]][1] += e - s
print("the driver's calls:")
for n, (c, t) in sorted(calls.items(), key=lambda x: -x[1][1])[:12]: print(f"  {n:28} {c:6} times {t/1e6:8.2f} ms {t/c/1e3:7.1f} us each")

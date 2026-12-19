#!/usr/bin/env python3
"""Explains where a run of tests/cards:check parts from the official code, on one long text. A token that agrees before a block and
not after it needs a reason: that its 8th and 9th expert are about equally good.
Usage: explain_partings.py GOLDEN_FOLDER WORK_FOLDER TEXT_NAME [USED]"""
import json, sys
import numpy as np
golden, work, name = sys.argv[1:4]; used = int(sys.argv[4]) if len(sys.argv) > 4 else 8
P = json.load(open(golden + '/prompts.json')); L = [len(p['ids']) for p in P]; T = sum(L); i = [p['name'] for p in P].index(name); a, n = sum(L[:i]), L[i]
before = np.zeros(n); gaps = []; polluted = np.zeros(n, bool)
for b in range(40):
    x, y = (np.memmap(f'{f}/hidden_{b:02d}.bin', '<f4', mode='r').reshape(T, -1)[a:a + n].astype(np.float64) for f in (work, golden))
    e = np.sqrt(((x - y) ** 2).sum(1) / (y ** 2).sum(1))
    s = np.sort(np.memmap(f'{work}/router_{b:02d}.bin', '<f4', mode='r').reshape(T, -1)[a:a + n], axis=1)[:, ::-1]
    gap = s[:, used - 1] - s[:, used]; gaps.append(gap)
    for t in np.flatnonzero((before < 1e-5) & (e > 1e-3)):
        earlier = before[:t].max() if t else 0
        print(f'token {t} block {b}: error {before[t]:.1e} to {e[t]:.1e}, gap of the 8th and 9th expert {gap[t]:.1e} (smaller at {(gap < gap[t]).mean():.3%} of tokens), worst earlier token {earlier:.1e}')
    before = e
print(f'median gap {np.median(gaps):.1e}')

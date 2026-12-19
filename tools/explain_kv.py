#!/usr/bin/env python3
"""Compares two runs of tests/cards:check on Qwen4 with `keep`, one with the KV cache in FP32 and one with a smaller form. Does the
output of a block part more where the two runs choose other experts?
Usage: explain_kv.py GOLDEN_FOLDER FP32_FOLDER OTHER_FOLDER [USED]"""
import json, sys
import numpy as np
golden, plain, other = sys.argv[1:4]; used = int(sys.argv[4]) if len(sys.argv) > 4 else 8
T = sum(len(p['ids']) for p in json.load(open(golden + '/prompts.json')))
load = lambda folder, name: np.fromfile(f'{folder}/{name}.bin', '<f4').reshape(T, -1).astype(np.float64)
before = np.zeros(T); parted = np.zeros(T, bool); same_jump = []; other_jump = []; first = []
for b in range(40):
    x, y = load(other, f'hidden_{b:02d}'), load(plain, f'hidden_{b:02d}')
    e = np.sqrt(((x - y) ** 2).sum(1) / (y ** 2).sum(1))
    r, s = load(other, f'router_{b:02d}'), load(plain, f'router_{b:02d}')
    sets = [np.sort(np.argpartition(-z, used - 1, axis=1)[:, :used], axis=1) for z in (r, s)]
    differ = (sets[0] != sets[1]).any(1)
    grown = np.sqrt(np.maximum(e ** 2 - before ** 2, 0))
    same_jump.append(grown[~differ]); other_jump.append(grown[differ])
    first.append((differ & ~parted).sum()); parted |= differ
    if b < 8 or b % 8 == 7:
        m = lambda v: f'{np.median(v):.1e}' if len(v) else '-'
        print(f'block {b:2d}: other experts at {differ.mean():.2%} of tokens; error added there {m(grown[differ])}, elsewhere {m(grown[~differ])}; worst error where no block had parted yet {e[~parted].max() if (~parted).any() else 0:.1e}')
    before = e
a, c = np.concatenate(same_jump), np.concatenate(other_jump)
print(f'all blocks: other experts at {len(c) / (len(a) + len(c)):.2%}; median error added {np.median(c):.1e} there, {np.median(a):.1e} elsewhere; of the 100 largest jumps {100 - sum(np.sort(a)[::-1][:100] >= np.sort(np.concatenate([a, c]))[::-1][99])} come with other experts')

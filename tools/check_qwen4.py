#!/usr/bin/env python3
"""Compares the engine's pass with the reference's outputs (tools/reference/qwen4_golden.py or nemochonk_golden.py). Run it with
ref/.venv/bin/python. Usage: check_qwen4.py PASS_PROGRAM SHARD_FOLDER GOLDEN_FOLDER WORK_FOLDER [--reuse|--only-run] [--final]
With --final it leaves the blocks out and compares only what comes after them"""
import glob, json, os, subprocess, sys
import numpy as np
program, shards, golden, work = sys.argv[1:5]
prompts = json.load(open(os.path.join(golden, 'prompts.json')))
lengths = [len(p['ids']) for p in prompts]; ends = np.cumsum(lengths); total = int(ends[-1])
DETAIL = [i for i, p in enumerate(prompts) if p['name'] in ('capitals', 'chat turns', 'two texts')]
files = sorted(glob.glob(os.path.join(shards, '*.gguf')))
os.makedirs(work, exist_ok=True)
if '--reuse' not in sys.argv:
    with open(os.path.join(work, 'ids'), 'w') as f: f.writelines(' '.join(map(str, p['ids'])) + '\n' for p in prompts)
    subprocess.run([program, 'check', *files, os.path.join(work, 'ids'), work] + ([] if '--final' in sys.argv else [','.join(map(str, DETAIL))]) + ['keep'] * ('keep' in sys.argv), check=True)
    if '--only-run' in sys.argv: sys.exit()

# The gate for quantized weights is a cosine of 0.99. Tokens below 0.99999 are listed, since each needs a reason.
def compare(a, b):
    """The worst cosine of any token, and the largest error relative to the token's root mean square."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    cosine = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return cosine, np.sqrt(((a - b) ** 2).mean(1) / (b ** 2).mean(1))
bad = 0
blocks = 0 if '--final' in sys.argv else len(glob.glob(os.path.join(golden, 'hidden_*.bin')))
parts = {}; low = {}
for n in range(blocks):
    ours = np.fromfile(f'{work}/hidden_{n:02d}.bin', '<f4').reshape(total, -1)
    theirs = np.fromfile(f'{golden}/hidden_{n:02d}.bin', '<f4').reshape(total, -1)
    cosine, error = compare(ours, theirs); at = int(cosine.argmin()); which = int(np.searchsorted(ends, at, 'right'))
    short = cosine[:ends[-2]]
    print(f'block {n:2d}: worst cosine {cosine.min():.7f} ({prompts[which]["name"]!r}, token {at - (ends[which] - lengths[which])}), short prompts {short.min():.7f}, median error {np.median(error):.1e}')
    bad += cosine.min() < 0.99
    for at in np.flatnonzero(cosine < 0.99999): low.setdefault(int(at), n)
    saved = np.load(f'{golden}/parts_{n:02d}.npz')
    for key in saved.files:
        name, part = key.split('/', 1)
        if part.endswith('/in'): continue
        i = [p['name'] for p in prompts].index(name); a = np.fromfile(f'{work}/part_{n:02d}_{i}_{part.replace("/", "_")}.bin', '<f4').reshape(saved[key].reshape(lengths[i], -1).shape)
        c, e = compare(a, saved[key].reshape(lengths[i], -1)); old = parts.get(part, (1, 0)); parts[part] = (min(old[0], c.min()), max(old[1], e.max()))
for at, n in low.items(): w = int(np.searchsorted(ends, at, 'right')); print(f'below 0.99999 from block {n} on: {prompts[w]["name"]!r}, token {at - (ends[w] - lengths[w])}')
for part, (c, e) in sorted(parts.items()): print(f'part {part:15s} worst cosine {c:.7f}, worst relative error {e:.1e}')
if os.path.exists(f'{golden}/final.bin'):
    ours, theirs = (np.fromfile(f'{folder}/final.bin', '<f4').reshape(total, -1) for folder in (work, golden))
    c, e = compare(ours, theirs); print(f'final: worst cosine {c.min():.7f}, median error {np.median(e):.1e}'); bad += c.min() < 0.99
    top = np.load(f'{golden}/top.npz')
    rows = np.array([[float(x) for x in line.split()] for line in open(f'{work}/top.txt')]); tokens, values = rows[:, 0:10:2].astype(int), rows[:, 1:10:2]
    same = tokens[:, 0] == top['tokens'][:, 0]; five = np.array([len(set(a) & set(b)) / 5 for a, b in zip(tokens, top['tokens'])])
    margin = top['values'][:, 0] - top['values'][:, 1]
    print(f'top token equal at {same.sum()} of {total} positions ({same.mean():.4%}), top-5 overlap {five.mean():.4%}; largest reference margin where they differ {margin[~same].max() if (~same).any() else 0:.4f}')
    seen = ~np.isnan(rows[:, 10]); a, b = -rows[seen, 10].mean(), -top['logprob'][seen].mean()
    print(f'perplexity {np.exp(a):.5f}, reference {np.exp(b):.5f}, {np.exp(a - b) - 1:+.4%}; largest logit difference at the top {np.abs(values[:, 0] - top["values"][:, 0])[same].max():.4f}')
    bad += same.mean() < 0.99 or five.mean() < 0.9 or abs(np.exp(a - b) - 1) > 0.01
print('FAILED' if bad else 'all gates pass'); sys.exit(bool(bad))

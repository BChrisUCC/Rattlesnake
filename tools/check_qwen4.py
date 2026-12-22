#!/usr/bin/env python3
"""Compares the engine's pass with the reference's outputs (tools/reference/qwen4_golden.py, nemochonk_golden.py or muse_glimmer_golden.py). Run it with
ref/.venv/bin/python. Usage: check_qwen4.py PASS_PROGRAM SHARD_FOLDER GOLDEN_FOLDER WORK_FOLDER [--reuse|--only-run] [--final]
With --final it leaves the blocks out and compares only what comes after them.
The cosine gate skips the part of a text after a proven tie between two experts (tools/ties.py), as the owner agreed on 2026-12-19:
the tie's token and all later ones of that text, from the tie's block on. Everything else is compared, and the gates for the top
tokens and the perplexity skip nothing. With --final no tie is looked for, so nothing is skipped."""
import glob, json, os, subprocess, sys
import numpy as np
from ties import Ties
program, shards, golden, work = sys.argv[1:5]
prompts = json.load(open(os.path.join(golden, 'prompts.json')))
lengths = [len(p['ids']) for p in prompts]; ends = np.cumsum(lengths); total = int(ends[-1])
DETAIL = [i for i, p in enumerate(prompts) if p['name'] in ('capitals', 'chat turns', 'two texts')]
files = [shards] if os.path.isfile(shards) else sorted(glob.glob(os.path.join(shards, '*.gguf')))   # a model in one file is named itself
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
# Only a model with experts can have ties.
has_experts = any(os.path.exists(f'{golden}/{name}') for name in ('router_00.bin', 'experts.npz'))
ties = Ties(golden, work, files, total) if blocks and has_experts else None
skipped = np.zeros(total, bool); count = left_out = 0
for n in range(blocks):
    ours = np.fromfile(f'{work}/hidden_{n:02d}.bin', '<f4').reshape(total, -1)
    theirs = np.fromfile(f'{golden}/hidden_{n:02d}.bin', '<f4').reshape(total, -1)
    cosine, error = compare(ours, theirs)
    for token, gap, moved, spread in ties.find(n) if ties else []:
        which = int(np.searchsorted(ends, token, 'right')); count += 1
        if not skipped[token]: print(f'tie in block {n}: {prompts[which]["name"]!r}, token {token - (ends[which] - lengths[which])}, gap {gap:.1e}, rounding moved the scores by up to {moved:.1e}, their spread is {spread:.1e}')
        skipped[token:ends[which]] = True
    left_out += skipped.sum(); kept = np.where(skipped, 1.0, cosine)
    at = int(kept.argmin()); which = int(np.searchsorted(ends, at, 'right'))
    print(f'block {n:2d}: worst cosine {kept.min():.7f} ({prompts[which]["name"]!r}, token {at - (ends[which] - lengths[which])}), {skipped.sum()} tokens skipped, with them {cosine.min():.7f}, median error {np.median(error):.1e}')
    bad += not kept.min() >= 0.99
    for at in np.flatnonzero(kept < 0.99999): low.setdefault(int(at), n)
    saved = np.load(f'{golden}/parts_{n:02d}.npz')
    for key in saved.files:
        name, part = key.split('/', 1)
        if part.endswith('/in'): continue
        i = [p['name'] for p in prompts].index(name); a = np.fromfile(f'{work}/part_{n:02d}_{i}_{part.replace("/", "_")}.bin', '<f4').reshape(saved[key].reshape(lengths[i], -1).shape)
        c, e = compare(a, saved[key].reshape(lengths[i], -1)); old = parts.get(part, (1, 0)); parts[part] = (min(old[0], c.min()), max(old[1], e.max()))
for at, n in low.items(): w = int(np.searchsorted(ends, at, 'right')); print(f'below 0.99999 from block {n} on: {prompts[w]["name"]!r}, token {at - (ends[w] - lengths[w])}')
if blocks: print(f'{count} proven ties; skipped {left_out} of {total * blocks} states of a token after a block ({left_out / (total * blocks):.2%}), in {len(set(np.searchsorted(ends, np.flatnonzero(skipped), "right")))} of {len(prompts)} texts')
for part, (c, e) in sorted(parts.items()): print(f'part {part:15s} worst cosine {c:.7f}, worst relative error {e:.1e}')
if os.path.exists(f'{golden}/final.bin'):
    ours, theirs = (np.fromfile(f'{folder}/final.bin', '<f4').reshape(total, -1) for folder in (work, golden))
    c, e = compare(ours, theirs); kept = np.where(skipped, 1.0, c); print(f'final: worst cosine {kept.min():.7f}, {skipped.sum()} tokens skipped, with them {c.min():.7f}, median error {np.median(e):.1e}'); bad += not kept.min() >= 0.99
    top = np.load(f'{golden}/top.npz')
    rows = np.array([[float(x) for x in line.split()] for line in open(f'{work}/top.txt')]); tokens, values = rows[:, 0:10:2].astype(int), rows[:, 1:10:2]
    same = tokens[:, 0] == top['tokens'][:, 0]; five = np.array([len(set(a) & set(b)) / 5 for a, b in zip(tokens, top['tokens'])])
    margin = top['values'][:, 0] - top['values'][:, 1]
    print(f'top token equal at {same.sum()} of {total} positions ({same.mean():.4%}), top-5 overlap {five.mean():.4%}; largest reference margin where they differ {margin[~same].max() if (~same).any() else 0:.4f}')
    seen = ~np.isnan(top['logprob'])
    if not np.isfinite(rows[seen, 10]).all():
        print('FAILED: non-finite logprob in engine output'); bad += 1
    a, b = -rows[seen, 10].mean(), -top['logprob'][seen].mean()
    print(f'perplexity {np.exp(a):.5f}, reference {np.exp(b):.5f}, {np.exp(a - b) - 1:+.4%}; largest logit difference at the top {np.abs(values[:, 0] - top["values"][:, 0])[same].max():.4f}')
    bad += same.mean() < 0.99 or five.mean() < 0.9 or not (abs(np.exp(a - b) - 1) <= 0.01)
print('FAILED' if bad else 'all gates pass'); sys.exit(bool(bad))

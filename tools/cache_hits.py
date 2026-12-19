#!/usr/bin/env python3
"""Replays the experts that Qwen4 really chose through the engine's cache, at the planner's number of slots.
Usage: cache_hits.py HITS_PROGRAM TEXTS_JSON EXPERTS_BIN SLOTS,SLOTS... [BLOCKS EXPERTS USED]"""
import json, os, subprocess, sys, tempfile
import numpy as np
program, texts, path, slots = sys.argv[1:5]; blocks, experts, used = map(int, sys.argv[5:8] or (40, 256, 8))
lengths = [len(t['ids']) for t in json.load(open(texts))]; total = sum(lengths)
# The file has block after block, and in each all tokens, one text after another.
data = np.fromfile(path, '<u2').reshape(blocks, total, used); assert data.max() < experts
counts = np.stack([np.bincount(b.ravel(), minlength=experts) for b in data]); share = np.sort(counts, 1)[:, ::-1] / (total * used)
def run(slots, half, margin, changes):
    with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
        jobs = []
        for b in range(blocks):
            data[b].tofile(f'{d}/{b}'); jobs.append(subprocess.Popen([program, f'{d}/{b}', *map(str, (experts, used, slots, half, margin, changes))], stdout=subprocess.PIPE, text=True))
        out = np.array([[list(map(int, l.split())) for l in j.communicate()[0].splitlines()] for j in jobs]); assert all(j.returncode == 0 for j in jobs)
    return out.sum(0)
print(f'{total} tokens in {len(lengths)} texts. A block\'s most used 10% of experts get {share[:, :experts // 10].sum(1).mean():.0%} of the uses, the top half {share[:, :experts // 2].sum(1).mean():.0%}')
for n in map(int, slots.split(',')):
    print(f'{n} slots ({n / experts:.0%}): fixed best choice with hindsight {share[:, :n].sum(1).mean():.1%}')
    for half, margin, changes in ((1, 1e9, 0), (32, 1, 1), (128, 1, 1), (512, 1, 1), (2048, 1, 1), (128, 1, 4), (512, 1, 4), (512, 4, 1)):
        o = run(n, half, margin, changes); late = o[1:]
        print(f'    half-life {half:5d}, margin {margin:g}, {changes} changes a token: hits {late[:, 0].sum() / late[:, 1].sum():.1%}, copies a token {late[:, 2].sum() / (late[:, 1].sum() / used / blocks):.2f}')

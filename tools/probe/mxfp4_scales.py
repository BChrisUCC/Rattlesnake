#!/usr/bin/env python3
"""The lowest and highest scale byte of all MXFP4 blocks in GGUF files. engine/gpu/shim/readers.h gives the bits of formats.h up to 250.
Usage: mxfp4_scales.py SHARD..."""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_inventory import read
low, high, blocks, tensors = 255, 0, 0, 0
def part(job):
    path, at, size = job
    with open(path, 'rb') as f: e = np.fromfile(f, np.uint8, size, offset=at)[::17]
    return int(e.min()), int(e.max()), len(e)
for path in sys.argv[1:]:
    _, _, ts, base, _, _ = read(path)
    jobs = []
    for name, dims, kind, offset in ts:
        if kind != 39: continue
        size, step = int(np.prod(dims)) // 32 * 17, 17 << 22
        tensors += 1
        jobs += [(path, base + offset + a, min(step, size - a)) for a in range(0, size, step)]
    with ThreadPoolExecutor(4) as pool:
        for a, b, n in pool.map(part, jobs): low, high, blocks = min(low, a), max(high, b), blocks + n
print(f'{tensors} MXFP4 tensors, {blocks} blocks, {blocks * 17 / 2**30:.2f} GiB: scale bytes {low} to {high}')

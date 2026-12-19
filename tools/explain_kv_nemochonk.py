#!/usr/bin/env python3
"""As explain_kv.py, for NemoChonk: does the output of a block part more where the two runs choose other experts? The runs don't
keep the routers' scores, so the choice is computed here from the state before each block and the model's weights.
Usage: explain_kv_nemochonk.py GOLDEN_FOLDER FP32_FOLDER OTHER_FOLDER SHARD1 SHARD2"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'))
from gguf import GGUFReader
golden, plain, other, *shards = sys.argv[1:]
W = {t.name: t for path in shards for t in GGUFReader(path).tensors}
weight = lambda n: np.array(W[n].data, dtype=np.float32).reshape(-1)
T = sum(len(p['ids']) for p in json.load(open(golden + '/prompts.json')))
load = lambda folder, b: np.fromfile(f'{folder}/hidden_{b:02d}.bin', '<f4').reshape(T, 3, -1)
USED = 10
def chosen(k, router, s):
    v = np.einsum('s,tsd->td', weight(k + 'hc_moe_read.weight'), s)
    v = v / np.sqrt((v ** 2).mean(1, keepdims=True) + 1e-5) * weight(k + 'ffn_pre_exp_norm.weight')
    ranks = 1 / (1 + np.exp(-(v @ router.T))) + weight(k + 'exp_probs_b.bias')
    return np.sort(np.argpartition(-ranks, USED - 1, axis=1)[:, :USED], axis=1)
x, y = load(other, 0), load(plain, 0); size = lambda a: np.sqrt((a.astype(np.float64) ** 2).sum((1, 2)))
before = size(x - y) / size(y); same, differs, where = [], [], []
for b in range(1, 40):
    X, Y = load(other, b), load(plain, b); e = size(X - Y) / size(Y); k = f'blk.{b}.'
    if k + 'ffn_gate_inp.weight' in W:
        router = np.array(W[k + 'ffn_gate_inp.weight'].data, dtype=np.float32).reshape(-1, 3072)
        differ = (chosen(k, router, x) != chosen(k, router, y)).any(1)
        grown = np.sqrt(np.maximum(e ** 2 - before ** 2, 0)); same.append(grown[~differ]); differs.append(grown[differ])
        if b % 6 == 3: print(f'block {b:2d}: other experts at {differ.mean():.2%} of tokens; median error after it {np.median(e):.1e}, worst {e.max():.1e}')
    before, x, y = e, X, Y
a, c = np.concatenate(same), np.concatenate(differs)
limit = np.sort(np.concatenate([a, c]))[-100]
print(f'all blocks: other experts at {len(c) / (len(a) + len(c)):.2%}; median error added {np.median(c):.1e} there, {np.median(a):.1e} elsewhere; of the 100 largest jumps {(c >= limit).sum()} come with other experts')

#!/usr/bin/env python3
"""Explains where a run of tests/cards:check parts from NemoChonk's reference on one long text. A token that agrees before a block
and not after it needs a reason: its 10th and 11th expert are about equally good, so that rounding decides, or an earlier token
of the text had parted already, since the memories pass that on.
Usage: explain_nemochonk.py GOLDEN_FOLDER WORK_FOLDER TEXT_NAME SHARD1 SHARD2"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("GGUF_PY", "/mnt/Stuff/llama.cpp/gguf-py"))
from gguf import GGUFReader
golden, work, name, *shards = sys.argv[1:]
W = {t.name: t for path in shards for t in GGUFReader(path).tensors}
weight = lambda n: np.array(W[n].data, dtype=np.float64).reshape(-1) if W[n].tensor_type == 0 else None
P = json.load(open(golden + '/prompts.json')); L = [len(p['ids']) for p in P]; T = sum(L); i = [p['name'] for p in P].index(name); a, n = sum(L[:i]), L[i]
hidden = lambda f, b: np.memmap(f'{f}/hidden_{b:02d}.bin', '<f4', mode='r').reshape(T, 3, -1)[a:a + n].astype(np.float64)
before = np.zeros(n); parted = n; unexplained = ties = passed = 0; gaps = []
for b in range(1, 40):
    x, y = hidden(work, b), hidden(golden, b)
    e = np.sqrt(((x - y) ** 2).sum((1, 2)) / (y ** 2).sum((1, 2)))
    jumps = np.flatnonzero((before < 1e-4) & (e > 1e-3)); ranks = None
    if f'blk.{b}.ffn_gate_inp.weight' in W:
        k = f'blk.{b}.'; router = np.array(W[k + 'ffn_gate_inp.weight'].data, dtype=np.float64).reshape(-1, 3072); bias = weight(k + 'exp_probs_b.bias')
        def rank(s):
            v = np.einsum('s,tsd->td', weight(k + 'hc_moe_read.weight'), s)
            v = v / np.sqrt((v ** 2).mean(1, keepdims=True) + 1e-5) * weight(k + 'ffn_pre_exp_norm.weight')
            return 1 / (1 + np.exp(-v @ router.T)) + bias
        ours, ranks = rank(hidden(work, b - 1)), rank(hidden(golden, b - 1))
        s = np.sort(ranks, 1)[:, ::-1]; gap = s[:, 9] - s[:, 10]; gaps.append(gap)
        noise = np.abs(ours - ranks).max(1)
        differ = np.array([set(np.argsort(-p, kind='stable')[:10]) != set(np.argsort(-q, kind='stable')[:10]) for p, q in zip(ours, ranks)])
    for t in jumps:
        tie = ranks is not None and differ[t] and gap[t] <= 2 * noise[t]
        why = f'tie: gap {gap[t]:.1e}, rounding moved the scores by up to {noise[t]:.1e}' if tie else f'token {parted} had parted before' if parted < t else 'NOT EXPLAINED'
        ties += tie; passed += not tie and parted < t; unexplained += why == 'NOT EXPLAINED'
        if tie or why == 'NOT EXPLAINED': print(f'token {t} block {b}: error {before[t]:.1e} to {e[t]:.1e}, {why}')
    if len(jumps): parted = min(parted, jumps.min())
    before = e
print(f'{ties} ties, {passed} passed on by earlier tokens, {unexplained} not explained; median gap {np.median(gaps):.1e}')
sys.exit(unexplained > 0)

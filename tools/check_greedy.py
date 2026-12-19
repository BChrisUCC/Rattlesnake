#!/usr/bin/env python3
"""Checks, on the second reference run, that the official code would have written the same tokens as our engine, and
compares the perplexity of the fixed sample. Usage: check_greedy.py TEXTS_JSON GOLDEN_FOLDER WORK_FOLDER"""
import json, sys
import numpy as np
texts = json.load(open(sys.argv[1])); top = np.load(sys.argv[2] + '/top.npz'); rows = np.array([[float(x) for x in l.split()] for l in open(sys.argv[3] + '/top.txt')])
at = same = count = 0; a = []; b = []
for t in texts:
    n = len(t['ids'])
    if 'prompt' in t:
        p = t['prompt']; want = top['tokens'][at + p - 1:at + n - 1, 0]; got = np.array(t['ids'][p:]); count += 1
        if (want == got).all(): same += 1
        else:
            i = int(np.argmax(want != got)); v = top['values'][at + p - 1 + i]; print(f'{t["name"]!r}: differs at token {i}, the reference\'s margin there is {v[0] - v[1]:.4f}')
    else: a.append(rows[at:at + n - 1, 10]); b.append(top['logprob'][at:at + n - 1])
    at += n
print(f'greedy: {same} of {count} prompts have the same first {len(got)} tokens')
pa, pb = np.exp(-np.concatenate(a).mean()), np.exp(-np.concatenate(b).mean())
print(f'perplexity of {sum(map(len, a)) + len(a)} tokens: {pa:.6f}, reference {pb:.6f}, difference {pa / pb - 1:+.5%}')
sys.exit(not (same >= .9 * count and abs(pa / pb - 1) < .01))

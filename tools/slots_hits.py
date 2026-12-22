#!/usr/bin/env python3
"""How often a written token's experts have a slot, by the number of slots and how blocks share them. Replays real choices as chats:
300 tokens are read, busy experts move in, then 200 tokens are written with up to one change a block and token.
Usage: slots_hits.py qwen4|nemochonk FIRST_BLOCK END_BLOCK SLOTS_A_BLOCK,..."""
import sys, json, numpy as np
which, a, b, slots = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4].split(',')]
G = '/mnt/Stuff/Engine/tests/golden/'
if which == 'qwen4':
    L = [len(t['ids']) for t in json.load(open(G + 'greedy/texts.json'))]; d = np.fromfile(G + 'greedy/work/experts.bin', '<u2').reshape(40, sum(L), 8); E = 256
else:
    L = [len(t['ids']) for t in json.load(open(G + 'greedy_nemo/prompts.json'))]; z = np.load(G + 'greedy_nemo/experts.npz')
    d = np.stack([z[k] for k in sorted(z.files, key=int)]); E = int(d.max()) + 1
d = d[a:b].astype(int); B = len(d); starts = np.cumsum([0] + L)
chats = [starts[i] + o for i in range(len(L)) if L[i] >= 1500 for o in (0, 700)]
total = lambda s: sum(s[0]) if s else 0
def run(per, half=128., start=None, alloc=None):
    g = 2 ** (1 / half); hits = uses = 0; copies = 0
    n = np.full(B, int(per)) if alloc is None else alloc
    score = np.zeros((B, E)) if start is None else start.copy(); w = 1.0
    inn = np.zeros((B, E), bool)
    for x in range(B): inn[x, np.argsort(-score[x], kind='stable')[:n[x]]] = True
    out = []
    for c in chats:
        for t in range(c, c + 300):
            w *= g; np.add.at(score, (np.arange(B)[:, None], d[:, t]), w)
        for x in range(B):
            inn[x] = False; inn[x, np.argsort(-score[x], kind='stable')[:n[x]]] = True
        h = 0
        for t in range(c + 300, c + 500):
            w *= g; ok = inn[np.arange(B)[:, None], d[:, t]]; h += ok.sum()
            np.add.at(score, (np.arange(B)[:, None], d[:, t]), w)
            for x in range(B):
                if n[x] >= E or n[x] == 0: continue
                s = score[x]; o = np.where(inn[x], -1, s); i = o.argmax(); k = np.where(inn[x], s, 1e300).argmin()
                if s[i] > s[k] + w: inn[x, i] = True; inn[x, k] = False; copies += 1
        out.append(h / (200 * B * d.shape[2])); score /= w; w = 1.0
    return np.array(out), copies / 200 / len(chats)
for s in slots:
    r, c = run(s); print(f'{which} blocks {a}-{b}: {s:5.0f} of {E} slots: hits {r.mean():.1%} (chats {r.min():.0%} to {r.max():.0%}), {c:.1f} copies a token')

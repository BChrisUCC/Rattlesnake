#!/usr/bin/env python3
"""Plants errors in the saved outputs of tests/cards:check (run with `keep`) for Qwen4, and looks whether tools/check_qwen4.py
refuses them. Only the last case may pass, since its error comes after a proven tie.
Usage: check_ties.py SHARD_FOLDER GOLDEN_FOLDER WORK_FOLDER"""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
shards, golden, work = sys.argv[1:4]; here = os.path.dirname(os.path.abspath(__file__))
L = [len(p['ids']) for p in json.load(open(golden + '/prompts.json'))]; T = sum(L); long = T - L[-1]
# The first tie of the saved outputs, which have to pass before anything is planted.
clean = subprocess.run([sys.executable, f'{here}/check_qwen4.py', 'none', shards, golden, work, '--reuse'], capture_output=True, text=True).stdout
found = re.search(r"tie in block (\d+): '(.*)', token (\d+),", clean)
if not clean.endswith('all gates pass\n') or not found or found[2] != 'long': sys.exit('FAILED: the outputs themselves have to pass, with a tie in the long text')
block, token = int(found[1]), int(found[3]); print(f'the first tie is at token {token} in block {block}', flush=True)
assert block >= 1 and token > 500
# The last state is after every block, so there the earliest tie of any block counts.
earliest = min(int(t) for t in re.findall(r"tie in block \d+: 'long', token (\d+),", clean)); assert earliest >= 1
def plant(folder, name, change):
    x = np.fromfile(f'{work}/{name}', '<f4').reshape(T, -1); change(x); os.remove(f'{folder}/{name}'); x.tofile(f'{folder}/{name}')
def noise(x, t): x[t] += np.random.default_rng(1).normal(size=x.shape[1]) * x[t].std() * 0.3
def flip(x, t, by):      # raises the first expert left out above the last one chosen
    o = np.argsort(-x[t]); x[t, o[8]] = x[t, o[7]] + by
def other(f, t):          # the engine chose the expert that `flip` raised
    x = np.fromfile(f'{work}/chosen_10.bin', '<u2').reshape(T, -1); o = np.argsort(-np.fromfile(f'{work}/router_10.bin', '<f4').reshape(T, -1)[t])
    x[t] = np.where(x[t] == o[7], o[8], x[t]); os.remove(f + '/chosen_10.bin'); x.tofile(f + '/chosen_10.bin')
cases = {
    'a wrong state before the tie': (True, lambda f: plant(f, 'hidden_10.bin', lambda x: noise(x, long + 500))),
    "a wrong state at the tie's token, one block before it": (True, lambda f: plant(f, f'hidden_{block - 1:02d}.bin', lambda x: noise(x, long + token))),
    'a wrong router that chooses another expert': (True, lambda f: (plant(f, 'router_10.bin', lambda x: flip(x, long + 500, 0.05)), other(f, long + 500), plant(f, 'hidden_10.bin', lambda x: noise(x, long + 500)))),
    'another expert although the scores are right': (True, lambda f: (other(f, long + 500), plant(f, 'hidden_10.bin', lambda x: noise(x, long + 500)))),
    'a wrong state in a short text': (True, lambda f: plant(f, 'hidden_20.bin', lambda x: noise(x, 5))),
    'a wrong last state before the tie': (True, lambda f: plant(f, 'final.bin', lambda x: noise(x, long + earliest - 1))),
    'a wrong state after the tie, which is skipped': (False, lambda f: plant(f, f'hidden_{block:02d}.bin', lambda x: noise(x, long + token + 1))),
}
def run(case):
    name, (refused, make) = case
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(work))) as folder:
        for x in os.listdir(work): os.symlink(os.path.abspath(f'{work}/{x}'), f'{folder}/{x}')
        make(folder)
        done = subprocess.run([sys.executable, f'{here}/check_qwen4.py', 'none', shards, golden, folder, '--reuse'], capture_output=True, text=True)
    last = (done.stdout.splitlines() or [done.stderr[-200:]])[-1]
    good = last == ('FAILED' if refused else 'all gates pass'); print(f'{"ok" if good else "FAILED"}: {name}: {last}', flush=True); return good
with ThreadPoolExecutor(3) as pool: good = list(pool.map(run, cases.items()))
sys.exit(not all(good))

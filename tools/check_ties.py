#!/usr/bin/env python3
"""Plants errors in the saved outputs of tests/cards:check (run with `keep`) for Qwen4, and looks whether tools/check_qwen4.py
refuses them. Only the last case may pass, since its error comes after a proven tie.
Usage: check_ties.py SHARD_FOLDER GOLDEN_FOLDER WORK_FOLDER"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
shards, golden, work = sys.argv[1:4]; here = os.path.dirname(os.path.abspath(__file__))
L = [len(p['ids']) for p in json.load(open(golden + '/prompts.json'))]; T = sum(L); long = T - L[-1]
def plant(folder, name, change):
    x = np.fromfile(f'{work}/{name}', '<f4').reshape(T, -1); change(x); os.remove(f'{folder}/{name}'); x.tofile(f'{folder}/{name}')
def noise(x, t): x[t] += np.random.default_rng(1).normal(size=x.shape[1]) * x[t].std() * 0.3
def flip(x, t, by):      # raises the first expert left out above the last one chosen
    o = np.argsort(-x[t]); x[t, o[8]] = x[t, o[7]] + by
cases = {
    'a wrong state before the tie': (True, lambda f: plant(f, 'hidden_10.bin', lambda x: noise(x, long + 500))),
    "a wrong state at the tie's token, one block before it": (True, lambda f: plant(f, 'hidden_01.bin', lambda x: noise(x, long + 1021))),
    'a wrong router that chooses another expert': (True, lambda f: (plant(f, 'router_10.bin', lambda x: flip(x, long + 500, 0.05)), plant(f, 'hidden_10.bin', lambda x: noise(x, long + 500)))),
    'a wrong state in a short text': (True, lambda f: plant(f, 'hidden_20.bin', lambda x: noise(x, 5))),
    'a wrong last state before the tie': (True, lambda f: plant(f, 'final.bin', lambda x: noise(x, long + 100))),
    'a wrong state after the tie, which is skipped': (False, lambda f: plant(f, 'hidden_10.bin', lambda x: noise(x, long + 1500))),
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

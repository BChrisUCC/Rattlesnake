#!/usr/bin/env python3
"""Compares engine/sampling with the logits processors of transformers, and its draws with the probabilities.
Usage: ref/.venv/bin/python tools/check_sampling.py CHOOSE_PROGRAM"""
import collections, subprocess, sys, tempfile
import numpy as np, torch
from transformers.generation.logits_process import (LogitsProcessorList, MinPLogitsWarper, RepetitionPenaltyLogitsProcessor,
                                                     TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)
rng = np.random.default_rng(5); sets = wrong = 0; worst = 0.0
def run(scores, before, *a):
    with tempfile.NamedTemporaryFile(dir='/dev/shm') as f:
        scores.astype('<f4').tofile(f.name)
        return subprocess.run([sys.argv[1], f.name, ' '.join(map(str, before)), *map(str, a)], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
for size in (5, 1000, 248320):
    for _ in range(60 if size < 2000 else 12):
        scores = (rng.standard_normal(size) * rng.choice([1, 3, 8])).astype(np.float32); before = rng.integers(0, size, 20)
        penalty, temperature = float(rng.choice([1, 1.1, 1.5])), float(rng.choice([.3, .7, 1, 1.5]))
        top_k, top_p, min_p = int(rng.choice([0, 1, 20, 100])), float(rng.choice([1, .95, .8, .1])), float(rng.choice([0, .05, .3]))
        steps = LogitsProcessorList()
        if penalty != 1: steps.append(RepetitionPenaltyLogitsProcessor(penalty))
        if temperature != 1: steps.append(TemperatureLogitsWarper(temperature))
        if top_k: steps.append(TopKLogitsWarper(top_k))
        if top_p < 1: steps.append(TopPLogitsWarper(top_p))
        if min_p: steps.append(MinPLogitsWarper(min_p))
        # in FP64, since sums over many tokens in FP32 would blur the edge of top-p
        want = torch.softmax(steps(torch.tensor(before)[None], torch.tensor(scores, dtype=torch.float64)[None])[0], -1).numpy()
        got = np.zeros(size); lines = run(scores, before, penalty, temperature, top_k, top_p, min_p)
        for line in lines: t, p = line.split(); got[int(t)] = float(p)
        sets += 1; worst = max(worst, np.abs(got - want).max())
        if set(np.flatnonzero(got)) != set(np.flatnonzero(want)): wrong += 1; print('another set of tokens:', size, penalty, temperature, top_k, top_p, min_p, len(lines), (want > 0).sum())
print(f'{sets} settings: {wrong} keep other tokens than transformers, largest difference of a probability {worst:.1e}')
scores = np.array([2, 1.5, 1, 0, -1, 3], np.float32); n = 200000
p = np.exp(scores - 3); p /= p.sum(); draws = collections.Counter(map(int, run(scores, [], 1, 1, 0, 1, 0, n, 42)))
chi = sum((draws[i] - n * p[i]) ** 2 / (n * p[i]) for i in range(6)); print(f'{n} draws: chi-squared {chi:.1f} with 5 degrees of freedom (below 20.5 in 99.9% of fair runs)')
again = run(scores, [], 1, 1, 0, 1, 0, 50, 7) == run(scores, [], 1, 1, 0, 1, 0, 50, 7); greedy = run(scores, [], 1, 0, 0, 1, 0) == ['5 1']
print('the same seed repeats:', again, '| temperature 0 takes the best:', greedy)
sys.exit(not (wrong == 0 and worst < 1e-6 and chi < 20.5 and again and greedy))

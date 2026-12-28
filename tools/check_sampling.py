#!/usr/bin/env python3
# The formulas follow llama.cpp (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.
"""Compares engine/sampling with the logits processors of transformers, its draws with the probabilities, and the settings of `Extra` with
a reference in Python by the formulas of llama.cpp (src/llama-sampler.cpp and common/sampling.cpp, commit 0e66caddc).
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
# OpenAI's penalties and logit_bias, by its published formula, and the logarithms of the probabilities
far = off = 0.0; same = True
for size in (7, 1000, 248320):
    for _ in range(20 if size < 2000 else 5):
        scores = (rng.standard_normal(size) * 5).astype(np.float32); written = rng.integers(0, min(size, 40), 60); last = int(rng.choice([-1, 0, 1, 25, 80])); counted = written if last < 0 else written[60 - min(last, 60):]; a, b = (float(np.float32(x)) for x in rng.uniform(-2, 2, 2))
        bias = {int(t): float(np.float32(rng.uniform(-100, 100))) for t in rng.integers(0, size, 4)}; count = np.bincount(counted, minlength=size); want = scores.astype(float) - count * b - (count > 0) * a
        for t, v in bias.items(): want[t] += v
        with tempfile.NamedTemporaryFile(dir='/dev/shm') as f, tempfile.NamedTemporaryFile(dir='/dev/shm') as g:
            scores.tofile(f.name); subprocess.run([sys.argv[1], '--nudge', f.name, ' '.join(map(str, written)), str(a), str(b), ','.join(f'{t}:{v!r}' for t, v in bias.items()), g.name, str(last)], check=True)
            far = max(far, np.abs(np.fromfile(g.name, '<f4') - want).max()); token = int(rng.integers(size)); lines = subprocess.run([sys.argv[1], '--chance', f.name, str(token), '6'], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
        true = torch.log_softmax(torch.tensor(scores, dtype=torch.float64), -1).numpy(); pairs = [(int(x), float(y)) for x, y in map(str.split, lines)]
        off = max(off, max(abs(true[t] - v) for t, v in pairs)); same &= pairs[0][0] == token and [t for t, _ in pairs[1:]] == list(np.argsort(-true, kind='stable')[:6])
print(f'penalties and logit_bias: largest difference {far:.1e} | logarithms of probabilities: {off:.1e}, the same likeliest tokens: {same}')

# The settings of `Extra`. In llama.cpp an impossible token stays in the list with the score minus infinity. Here it leaves the list, as in the engine.
DEFAULT = 'penalties,dry,top_n_sigma,temperature,top_k,typical_p,top_p,min_p,xtc'.split(','); LLAMA = [f for f in DEFAULT if f != 'temperature'] + ['temperature']
OFF = dict(repetition_penalty=1, temperature=1, top_k=0, top_p=1, min_p=0, penalty_last_n=-1, dry_multiplier=0, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=64,
           dry_breakers=[], xtc_probability=0, xtc_threshold=.1, typical_p=1, top_n_sigma=-1, dynatemp_range=0, dynatemp_exponent=1, adaptive_target=-1, adaptive_decay=.9,
           mirostat=0, mirostat_tau=5, mirostat_eta=.1)
def softmax(x): e = np.exp(x - x.max()); return e / e.sum()
def entropy(p): p = p[p > 0]; return -(p * np.log(p)).sum()
class Reference:
    def __init__(self, seed, order=None, **settings):
        self.s = {k: float(np.float32(v)) if isinstance(v, float) else v for k, v in {**OFF, **settings}.items()}; self.order, self.state = DEFAULT if order is None else order, seed
        self.decay = min(max(self.s['adaptive_decay'], 0), float(np.float32(.99))); self.sum, self.weight = self.s['adaptive_target'] / (1 - self.decay), 1 / (1 - self.decay); self.mu = 2 * self.s['mirostat_tau']
    def draw(self):  # SplitMix64
        m = 2 ** 64 - 1; self.state = z = (self.state + 0x9e3779b97f4a7c15) & m; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9 & m; z = (z ^ z >> 27) * 0x94d049bb133111eb & m
        return ((z ^ z >> 31) >> 11) / 2 ** 53
    def dry(self, t, x, text):
        s, allowed, n = self.s, self.s['dry_allowed_length'], self.s['dry_penalty_last_n']; text = text if n < 0 else text[len(text) - min(n, len(text)):]; n = len(text); x = x.copy()
        if s['dry_multiplier'] == 0 or s['dry_base'] < 1 or n <= allowed: return x
        limit = n
        for start in range(n - 1, -1, -1):  # the last place where a breaker starts, and the longest one there
            found = [len(b) for b in s['dry_breakers'] if b and text[start:start + len(b)] == b]
            if found: limit = n - start - max(found); break
        if limit < allowed: return x
        longest = {}
        for end in range(1, n):  # text[:end] ends like the whole text for this many tokens, and text[end] went on from there
            same = 0
            while same < end and text[end - 1 - same] == text[n - 1 - same]: same += 1
            if min(same, limit) >= allowed: longest[text[end]] = max(longest.get(text[end], 0), min(same, limit))
        most = int(88.7228391 / np.log(s['dry_base'])) if s['dry_base'] > 1.000001 else 0
        for i, token in enumerate(t):
            if token in longest and [token] not in s['dry_breakers']:
                power = longest[token] - allowed; x[i] -= s['dry_multiplier'] * s['dry_base'] ** (min(power, most) if most else power)
        return x
    def apply(self, name, t, x, text):
        s = self.s
        if name == 'penalties':
            n, r = s['penalty_last_n'], s['repetition_penalty']; seen = np.isin(t, text if n < 0 else text[len(text) - min(n, len(text)):]); return t, np.where(seen, np.where(x <= 0, x * r, x / r), x)
        if name == 'dry': return t, self.dry(t, x, text)
        if name == 'top_n_sigma': keep = x >= x.max() - s['top_n_sigma'] * x.std() if s['top_n_sigma'] > 0 and len(x) > 1 else x == x; return t[keep], x[keep]
        if name == 'top_k': keep = x >= np.sort(x)[-min(s['top_k'], len(x))] if s['top_k'] else x == x; return t[keep], x[keep]  # like the engine, equal ones stay
        if name == 'min_p': keep = x >= x.max() + np.log(s['min_p']) if s['min_p'] > 0 else x == x; return t[keep], x[keep]
        if name == 'temperature':
            heat = s['temperature']; r = s['dynatemp_range']
            if r > 0 and len(x) == 1: return t, x
            if r > 0: low, high = max(0, heat - r), heat + r; heat = low + (high - low) * (entropy(softmax(x)) / np.log(len(x))) ** s['dynatemp_exponent']
            if heat <= 0: best = np.lexsort((t, -x))[:1]; return t[best], x[best]
            return t, x / heat
        by = np.lexsort((t, -x)); t, x = t[by], x[by]; p = softmax(x)
        if name == 'top_p' and s['top_p'] < 1: n = int((np.cumsum(p) < s['top_p']).sum()) + 1; return t[:n], x[:n]
        if name == 'typical_p' and s['typical_p'] < 1:
            with np.errstate(divide='ignore'): by = np.lexsort((t, np.abs(-np.log(p) - entropy(p))))
            by = by[:int((np.cumsum(p[by]) <= s['typical_p']).sum()) + 1]; return t[by], x[by]
        if name == 'xtc' and s['xtc_probability'] > 0 and s['xtc_threshold'] <= .5 and len(x) > 1 and self.draw() <= s['xtc_probability']:
            first = max(int((p >= s['xtc_threshold']).sum()) - 1, 0); return t[first:], x[first:]
        return t, x
    def pick(self, scores, text, allowed):
        s = self.s; x = np.where(np.isnan(scores), -np.inf, scores).astype(np.float64); t = np.arange(len(x))
        if allowed is not None: x[~np.isin(t, allowed)] = -np.inf
        t, x = t[x > -np.inf], x[x > -np.inf]; endless = len(x) and x.max() == np.inf; aims = s['adaptive_target'] >= 0 and not s['mirostat']
        if not len(x): return None, {}
        if endless: t = t[x == np.inf]; t = t if s['temperature'] > 0 else t[:1]; x = np.zeros(len(t))
        elif s['mirostat']:
            s['dynatemp_range'] = 0; t, x = self.apply('temperature', t, x, text); by = np.lexsort((t, -x)); t, x = t[by], x[by]; p = softmax(x)
            if s['mirostat'] == 2: n = max(int((-np.log2(p) <= self.mu).sum()), 1)
            else:
                i = np.arange(min(len(x), 100) - 1); a = np.log((i + 2) / (i + 1)); b = x[i] - x[i + 1]
                with np.errstate(all='ignore'): slope = (a * b).sum() / (a * a).sum(); e = slope - 1; k = (e * 2 ** self.mu / (1 - np.float64(len(scores)) ** -e)) ** (1 / slope)
                n = int(min(k, len(x))) if k >= 1 else 1
            t, x = t[:n], x[:n]
        else:
            for name in self.order: t, x = self.apply(name, t, x, text)
        by = np.argsort(t); t, x = t[by], x[by]; own = p = softmax(x)
        if aims and not endless:
            far = np.abs(p - min(max(2 * min(s['adaptive_target'], 1) - self.sum / self.weight, 0), 1)) / .3; p = softmax(5 - 10 * far * far / (1 + far))
        i = min(int((np.cumsum(p) <= self.draw()).sum()), len(p) - 1)
        if s['mirostat'] and not endless: self.mu -= s['mirostat_eta'] * (-np.log2(p[i]) - s['mirostat_tau'])
        elif aims and not endless: self.sum = own[i] + self.decay * self.sum; self.weight = 1 + self.decay * self.weight
        return int(t[i]), {int(a): float(b) for a, b in zip(t, p) if b > 0}
def some_scores(size, steps, odd):
    x = (rng.standard_normal((steps, size)) * rng.choice([.3, 1, 3, 8])).astype(np.float32)
    if odd: x = np.where(rng.random(x.shape) < .5, np.round(x), x); x[rng.random(x.shape) < .1] = np.nan; x[rng.random(x.shape) < .1] = -np.inf; x[rng.random(x.shape) < .1 / size] = np.inf
    return x.astype(np.float32)
def words(x): return ' '.join(map(str, x)) if x is not None else 'all'
def compare(name, settings, order, size, steps, odd):
    """How many steps chose another token or kept other tokens, and the largest difference of a probability."""
    few = max(size // int(rng.choice([1, 4])), 2); text = rng.integers(0, min(few, 6 if 'dry_multiplier' in settings else 40), int(rng.integers(0, 90))).tolist(); scores = some_scores(size, steps, odd)
    allowed = sorted(set(rng.integers(0, size, max(size // 2, 1)).tolist())) if rng.random() < .3 else None; seed = int(rng.integers(2 ** 63))
    pairs = [f'{k}={";".join(map(words, v)) if k == "dry_breakers" else v}' for k, v in settings.items()] + ([] if order is None else ['samplers=' + ','.join(order)])
    with tempfile.NamedTemporaryFile(dir='/dev/shm') as f:
        scores.tofile(f.name); lines = subprocess.run([sys.argv[1], '--extra', f.name, str(size), words(text), words(allowed), str(seed), *pairs], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
    # The fast path draws in another order of the tokens, so there only the probabilities are compared.
    s = {**OFF, **settings}; slow = (order is not None or s['typical_p'] < 1 or s['top_n_sigma'] > 0 or s['dynatemp_range'] > 0 or s['adaptive_target'] >= 0 or s['mirostat'] > 0
        or s['dry_multiplier'] > 0 and s['dry_penalty_last_n'] != 0 or s['xtc_probability'] > 0 and s['xtc_threshold'] <= .5)
    reference = Reference(seed, order, **settings); wrong = 0; off = 0.0; assert len(lines) == steps
    for line, row in zip(lines, scores):
        want, p = reference.pick(row, text, allowed); token, *rest = line.split(); token = None if token == 'none' else int(token); got = {int(a): float(b) for a, b in (r.split(':') for r in rest)}
        bad = got.keys() != p.keys() or (token != want and slow); wrong += bad
        if bad: print('  differs:', name, pairs, size, token, want, len(got), len(p)); break
        off = max([off] + [abs(got[t] - p[t]) for t in p]); text = text + ([token] if token is not None else [])
    return steps, wrong, off
one = lambda *x: x[int(rng.integers(len(x)))]
basic = lambda: dict(repetition_penalty=one(1., 1.1, 1.5), temperature=one(.3, .7, 1., 1.5), top_k=one(0, 1, 5, 40), top_p=one(1., .95, .5), min_p=one(0., .05, .3))
kinds = {
    'fast path': lambda: dict(basic(), penalty_last_n=one(-1, 0, 1, 20)),
    'penalty_last_n': lambda: dict(repetition_penalty=one(.8, 1.2, 2.), penalty_last_n=one(-1, 0, 1, 20, 500)),
    'dry': lambda: dict(dry_multiplier=one(.3, .8, 2.), dry_base=one(1., 1.2, 1.75, 4.), dry_allowed_length=one(0, 1, 2, 4), dry_penalty_last_n=one(-1, 0, 5, 64),
                        dry_breakers=[rng.integers(0, 6, one(1, 2, 3)).tolist() for _ in range(one(0, 0, 1, 3))]),
    'xtc': lambda: dict(xtc_probability=one(.3, .5, 1.), xtc_threshold=one(0., .02, .1, .3, .5, .6)),
    'typical_p': lambda: dict(typical_p=one(0., .2, .5, .9, .99)),
    'top_n_sigma': lambda: dict(top_n_sigma=one(.1, 1., 2., 5.)),
    'dynatemp': lambda: dict(temperature=one(0., .5, 1., 2.), dynatemp_range=one(.2, .5, 1.5), dynatemp_exponent=one(.5, 1., 2.)),
    'adaptive_p': lambda: dict(adaptive_target=one(0., .1, .5, .9, 1.), adaptive_decay=one(0., .5, .9, 1.)),
    'mirostat 1': lambda: dict(temperature=one(0., .7, 1.), mirostat=1, mirostat_tau=one(1., 3., 5.), mirostat_eta=one(.1, .5)),
    'mirostat 2': lambda: dict(temperature=one(0., .7, 1.), mirostat=2, mirostat_tau=one(1., 3., 5.), mirostat_eta=one(.1, .5)),
}
def mixed():
    settings = basic()
    for name in ('penalty_last_n', 'dry', 'xtc', 'typical_p', 'top_n_sigma', 'dynatemp', 'adaptive_p'):
        if rng.random() < .4: settings.update(kinds[name]())
    return settings
kinds['several'] = mixed; extra_ok = True; report = []
for name, make in kinds.items():
    total = differ = 0; gap = 0.0
    for i in range(400 if name == 'several' else 120):
        size = one(1, 2, 5, 12, 60, 60) if i % 20 else 5000; settings = make()
        order = None if name == 'fast path' else one(None, LLAMA, rng.permutation(DEFAULT).tolist(), rng.permutation(DEFAULT)[:4].tolist()) if name == 'several' else one(None, LLAMA)
        if size == 5000 and 'dry_multiplier' not in settings: settings.setdefault('top_p', .9)
        a, b, c = compare(name, settings, order, size, 8 if size < 5000 else 3, i % 2 == 1); total += a; differ += b; gap = max(gap, c)
    extra_ok &= differ == 0 and gap < 1e-6; report.append(f'{name} {total}/{differ}/{gap:.0e}')
print('llama.cpp\'s settings, as steps/other choices/largest difference of a probability:', ', '.join(report))
sys.exit(not (extra_ok and far < 2e-4 and off < 1e-9 and same and wrong == 0 and worst < 1e-6 and chi < 20.5 and again and greedy))

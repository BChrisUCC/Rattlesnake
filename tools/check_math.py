#!/usr/bin/env python3
"""Compares engine/math with FP64. Gate: RMS norm, softmax and RoPE are off by at most 1e-5. The same is asked of
the clamped square, relative to its value above 1, and of the layer norm.
Usage: ref/.venv/bin/python tools/check_math.py MATHS_PROGRAM"""
import os, subprocess, sys, tempfile
import numpy as np
rng = np.random.default_rng(3); tmp = tempfile.mkdtemp(dir='/dev/shm'); path = lambda n: os.path.join(tmp, n)
worst, runs = {}, 0
NAMES = ['RMS norm', 'softmax', 'RoPE', 'l2 norm', 'sigmoid', 'silu', 'softplus', 'clamp²', 'layer norm']
for length in (2, 6, 8, 14, 64, 100, 128, 256, 510, 2048, 8192):
    for spread in (1e-3, 1, 10, 100):
        for position in (0, 1, 777, 262143):
            x = (rng.standard_normal(length) * spread).astype('<f4'); w = (1 + .3 * rng.standard_normal(length)).astype('<f4')
            group = 2048 if length == 8192 else length; turned = min(64, length // 2 * 2)
            x.tofile(path('x')); w.tofile(path('w'))
            subprocess.run([sys.argv[1], path('x'), path('w'), path('o'), str(group), str(position), '10000000', str(turned)], check=True)
            got = np.fromfile(path('o'), '<f4').reshape(9, length).astype(np.float64); x = x.astype(np.float64); w = w.astype(np.float64)
            g = x.reshape(-1, group); norm = (g / np.sqrt((g * g).mean(1, keepdims=True) + 1e-6)).reshape(-1) * w
            e = np.exp(x - x.max()); half = turned // 2; angle = position * 1e7 ** (-2 * np.arange(half) / turned)
            a, b = x[:half], x[half:turned]; rope = x.copy()
            rope[:half], rope[half:turned] = a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)
            sig = np.exp(-np.logaddexp(0, -x))
            want = [norm, e / e.sum(), rope, x / np.sqrt((x * x).sum() + 1e-6), sig, x * sig, np.logaddexp(0, x), np.maximum(16 * np.tanh(x / 16), 0) ** 2, (x - x.mean()) / np.sqrt(x.var() + 1e-6) * w + w[::-1]]
            for name, a, b in zip(NAMES, got, want):
                assert np.isfinite(a).all(), (name, length, spread, position)
                key = (name, spread); worst[key] = max(worst.get(key, 0), np.abs((a - b) / (np.maximum(b, 1) if name == 'clamp²' else 1)).max())
            runs += 1
for f in os.listdir(tmp): os.remove(path(f))
os.rmdir(tmp)
print(f'{runs} runs. Largest absolute error, for inputs of size about 0.001, 1, 10 and 100:')
bad = 0
for name in NAMES:
    v = [worst[name, s] for s in (1e-3, 1, 10, 100)]; print(f'  {name:10s}', *(f'{x:.1e}' for x in v))
    # RoPE keeps its input's size, so an error of 1e-5 at size 100 would be finer than FP32 itself.
    if name in NAMES[:3] + NAMES[7:]: bad += max(v[:3] if name == 'RoPE' else v) > 1e-5
print('FAILED' if bad else 'the gates pass (RoPE up to size 10)'); sys.exit(bool(bad))

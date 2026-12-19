"""Compares passes over Milestone 0's 26 tokens with the official code. Usage: compare_m0.py SHARD2 FOLDER... """
import os, sys; import numpy as np
sys.path.insert(0, '/mnt/Stuff/llama.cpp/gguf-py'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf_inventory import read
g = np.load('tests/golden/m0/qwen4_smoke.npz')
def scores(final):
    for p in sys.argv[1].split(','):
        _, _, ts, base, _, _ = read(p); t = [t for t in ts if t[0] == 'output.weight']
        if t:
            _, ne, q, off = t[0][:4]; q = Q(q); b, s = GGML_QUANT_SIZES[q]; row = ne[0] // b * s; m = np.memmap(p, np.uint8, 'r', base + off, (ne[1], row))
            return np.concatenate([final @ dequantize(np.array(m[a:a+8192]), q).T for a in range(0, ne[1], 8192)], 1)
for folder in sys.argv[2:]:
    print(folder); worst = []
    for n in range(40):
        a = np.fromfile(f'{folder}/hidden_{n:02d}.bin', '<f4').reshape(26, 8192).astype('f8'); b = g['hidden'][n].astype('f8')
        worst.append(((a*b).sum(1) / np.sqrt((a*a).sum(1) * (b*b).sum(1))).min())
    print('  worst cosine after blocks 0, 9, 19, 29, 39:', *(f'{worst[n]:.7f}' for n in (0, 9, 19, 29, 39)), ' lowest of all', f'{min(worst):.7f}')
    s = scores(np.fromfile(f'{folder}/final.bin', '<f4').reshape(26, 2048)); d = s - g['logits']; s.astype('<f4').tofile(f'{folder}/logits.bin')
    print(f'  logits: RMS difference, all positions {np.sqrt((d**2).mean()):.5f}, last {np.sqrt((d[-1]**2).mean()):.5f}; top token equal at {(s.argmax(1) == g["logits"].argmax(1)).sum()} of 26')

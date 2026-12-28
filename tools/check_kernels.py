#!/usr/bin/env python3
"""Tests the CPU kernels: bit-exact unpacking against formulas written out here, and products against FP64.
Usage: ref/.venv/bin/python tools/check_kernels.py ROWS_PROGRAM [--speed] [--eights] [SHARD...]
With tests/gpu's program it tests the card whose number is in the variable DEVICE. The kernels there take plain floats only
in rows of a multiple of 8, so --eights checks that they refuse the others."""
import subprocess, sys, tempfile, os
import numpy as np
F = np.float32
IQ4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], F)
MX = np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12], F)
half = lambda b: b.copy().view('<f2').astype(F)
def mins(sc):
    s, m = np.zeros((len(sc), 8), F), np.zeros((len(sc), 8), F)
    for j in range(8):
        if j < 4: s[:, j], m[:, j] = sc[:, j] & 63, sc[:, j+4] & 63
        else: s[:, j], m[:, j] = (sc[:, j+4] & 15) | (sc[:, j-4] >> 6) << 4, (sc[:, j+4] >> 4) | (sc[:, j] >> 6) << 4
    return s, m
def nibbles(q): return np.stack([q & 15, q >> 4], -2)
def q45(b, five):
    d, dm = half(b[:, 0:2]), half(b[:, 2:4]); s, m = mins(b[:, 4:16]); at = 48 if five else 16
    q = nibbles(b[:, at:at+128].reshape(-1, 4, 32)).reshape(-1, 8, 32)
    if five: q = q + np.stack([(b[:, 16:48] >> j & 1) << 4 for j in range(8)], 1)
    return (d*s)[:, :, None] * q.astype(F) - (dm*m)[:, :, None]
def q6(b):
    d = half(b[:, 208:210]); s = b[:, 192:208].copy().view(np.int8).astype(F)
    ql = b[:, :128].reshape(-1, 2, 2, 32); qh = b[:, 128:192].reshape(-1, 2, 32)
    low = np.stack([ql[:, :, 0] & 15, ql[:, :, 1] & 15, ql[:, :, 0] >> 4, ql[:, :, 1] >> 4], 2)
    q = (low | np.stack([(qh >> 2*j & 3) << 4 for j in range(4)], 2)).astype(np.int32) - 32
    return (d*s)[:, :, None] * q.reshape(-1, 16, 16).astype(F)
def xs(b):
    d = half(b[:, 0:2]); h = b[:, 2].astype(int) | b[:, 3].astype(int) << 8
    s = np.stack([(b[:, 4+j//2] >> 4*(j % 2) & 15) | (h >> 2*j & 3) << 4 for j in range(8)], 1).astype(F) - 32
    return (d*s.astype(F))[:, :, None] * IQ4[nibbles(b[:, 8:].reshape(-1, 8, 16)).reshape(-1, 8, 32)]
def mx(b):
    e = b[:, :1].astype(int); d = np.ldexp(np.ones_like(e, np.float64), e - 128).astype(F)
    return d * MX[nibbles(b[:, 1:]).reshape(-1, 32)]
FORMATS = {
    'F32': (0, 8, 32, lambda b: b.copy().view('<f4')), 'F16': (1, 8, 16, half),
    'BF16': (30, 8, 16, lambda b: (b.copy().view('<u2').astype(np.uint32) << 16).view(F)),
    'Q8_0': (8, 32, 34, lambda b: half(b[:, :2]) * b[:, 2:].copy().view(np.int8).astype(F)),
    'IQ4_NL': (20, 32, 18, lambda b: half(b[:, :2]) * IQ4[nibbles(b[:, 2:]).reshape(-1, 32)]),
    'MXFP4': (39, 32, 17, mx), 'Q4_K': (12, 256, 144, lambda b: q45(b, False)), 'Q5_K': (13, 256, 176, lambda b: q45(b, True)),
    'Q6_K': (14, 256, 210, q6), 'IQ4_XS': (23, 256, 136, xs)}
# The formats that are seldom used are compared with gguf-py's own reading of them.
sys.path.insert(0, '/mnt/Stuff/llama.cpp/gguf-py')
import gguf
def theirs_of(name): return lambda b: gguf.quants.dequantize(b, gguf.GGMLQuantizationType[name]).reshape(-1)
for _name in ('Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q2_K', 'Q3_K', 'IQ2_XXS', 'IQ2_XS', 'IQ3_XXS', 'IQ1_S', 'IQ2_S', 'IQ3_S', 'IQ1_M', 'NVFP4'):
    _kind = gguf.GGMLQuantizationType[_name]; FORMATS[_name] = (int(_kind), *gguf.GGML_QUANT_SIZES[_kind], theirs_of(_name))
SCALES = {'Q4_0': [0], 'Q4_1': [0, 2], 'Q5_0': [0], 'Q5_1': [0, 2], 'Q2_K': [80, 82], 'Q3_K': [108], 'IQ2_XXS': [0], 'IQ2_XS': [0], 'IQ3_XXS': [0],
    'IQ1_S': [0], 'IQ2_S': [0], 'IQ3_S': [0], 'Q8_0': [0], 'IQ4_NL': [0], 'Q4_K': [0, 2], 'Q5_K': [0, 2], 'Q6_K': [208], 'IQ4_XS': [0], 'F16': range(0, 16, 2)}
# A matrix of NVFP4 has a scale in another tensor. The programs get it in the variable SCALE.
SCALE = F(0.0008138)
def scaled(b, scale):
    with np.errstate(all='ignore'): return FORMATS['NVFP4'][3](b).astype(F) * F(scale)
def main():
    program, speed, shards = sys.argv[1], '--speed' in sys.argv, [a for a in sys.argv[2:] if a[:2] != '--']
    eights = '--eights' in sys.argv
    rng = np.random.default_rng(7); failed = 0; tmp = tempfile.mkdtemp(dir='/dev/shm')
    path = lambda n: os.path.join(tmp, n)
    def run(name, raw, row, label, gate=True, scale=SCALE):
        nonlocal failed
        kind, block, size, formula = FORMATS[name]; x = rng.standard_normal(row).astype(F)
        raw.tofile(path('b')); x.tofile(path('x'))
        done = subprocess.run([program, 'check', str(kind), str(row), path('b'), path('x'), path('o')], capture_output=True, text=True, env={**os.environ, 'SCALE': f'{scale:.9g}'})
        if name == 'NVFP4': formula = lambda b: scaled(b, scale)
        if eights and row % 8:
            ok = done.returncode == 1 and done.stdout.strip() == 'refused'; failed += not ok
            print(f"{'ok' if ok else 'FAILED'}: {label} are refused"); return
        if done.returncode: print(f'FAILED: {label} {done.stdout}'); failed += 1; return
        out = np.fromfile(path('o'), F); plain = name in ('F32', 'F16', 'BF16'); rows = raw.size * block // (row * size)
        with np.errstate(all='ignore'): want = np.ascontiguousarray(formula(raw.reshape(-1, size // block if plain else size))).reshape(rows, row)
        got, products = out[:rows*row].reshape(rows, row), out[rows*row:]
        nan = np.isnan(want); exact = bool(((got.view(np.uint32) == want.view(np.uint32)) | (nan & np.isnan(got))).all())
        text = 'bit-exact' if exact else f'{int((got.view(np.uint32) != want.view(np.uint32)).sum())} weights differ'
        ok = exact
        if gate:
            w = want.astype(np.float64); worst = float((np.abs(products - w @ x) / (np.abs(w) @ np.abs(x) + 1e-300)).max())
            ok &= worst <= 1e-5; text += f', worst product error {worst:.1e}'
        failed += not ok; print(f"{'ok' if ok else 'FAILED'}: {label}, {rows*row} weights: {text}")
    for name, (kind, block, size, _) in FORMATS.items():
        row = 2048; raw = rng.integers(0, 256, (512, row // block, size), np.uint8); sane = raw.copy()
        for at in SCALES.get(name, []): sane[..., at+1] = sane[..., at+1] & 0x83 | 0x2c   # scales near 0.3
        if name == 'MXFP4': sane[..., 0] = sane[..., 0] % 16 + 110
        if name == 'IQ1_M': sane[..., [49, 51, 53, 55]] = sane[..., [49, 51, 53, 55]] & 15 | np.array([0x50, 0xa0, 0xc0, 0x20], np.uint8)
        if name in ('F32', 'BF16'):
            v = rng.standard_normal((512, 2048)).astype(F); sane = v.view(np.uint8) if name == 'F32' else (v.view(np.uint32) >> 16).astype('<u2').view(np.uint8)
        run(name, sane.reshape(-1), row, f'{name}, random blocks')
        # The cards have another kernel for many rows.
        if eights: run(name, np.resize(sane, (1037,) + sane.shape[1:]).reshape(-1), row, f'{name}, 1037 rows')
        if name in ('F16', 'BF16'): raw = np.arange(65536, dtype='<u2').view(np.uint8)
        if name == 'NVFP4':
            for scale in (1.0, -3.5e-42, 2e36): run(name, raw.reshape(-1), row, f'{name}, any bytes, scale {scale}', gate=False, scale=F(scale))
        if name == 'MXFP4': raw[..., 0] %= 255   # 255 is NaN by the standard, and ggml reads it as a number
        run(name, raw.reshape(-1), row, f'{name}, every half' if name in ('F16', 'BF16') else f'{name}, any bytes', gate=False)
        if name in ('F32', 'F16', 'BF16'):
            width = size // 8
            for odd in (1, 3, 7, 9, 43): run(name, sane.reshape(-1)[:odd * width * 50], odd, f'{name}, rows of {odd}')
        if speed:
            small = sane.reshape(-1)[:row // block * size * 8]; small.tofile(path('b'))
            print('   ', subprocess.run(['taskset', '-c', '2', program, 'speed', str(kind), str(row), path('b'), path('x'), '0.4'], capture_output=True, text=True).stdout.strip())
    if shards:
        sys.path.insert(0, '/mnt/Stuff/llama.cpp/gguf-py')
        from gguf import GGUFReader; from gguf.quants import dequantize
        seen = {}
        for shard in shards:
            tensors = {t.name: t for t in GGUFReader(shard).tensors}
            for t in tensors.values():
                name = t.tensor_type.name.removesuffix('_M').removesuffix('_S')
                if seen.get(name, 0) >= (3 if t.shape[0] > 8 else 6) or name not in FORMATS: continue
                seen[name] = seen.get(name, 0) + 1
                kind, block, size, formula = FORMATS[name]; row = int(t.shape[0]); raw = np.asarray(t.data).reshape(-1).view(np.uint8)
                raw = raw[:raw.size // (t.n_elements // row) * min(512, t.n_elements // row)].copy(); scale = tensors[t.name.removesuffix('.weight') + '.scale'].data.reshape(-1)[0] if name == 'NVFP4' else SCALE; run(name, raw, row, f'{name}, {t.name}', scale=scale)
                if name not in ('F32', 'F16', 'BF16'):
                    theirs = dequantize(raw.reshape(-1, size), t.tensor_type).reshape(-1); same = np.array_equal(theirs, formula(raw.reshape(-1, size)).reshape(-1))
                    failed += not same; print(f"{'ok' if same else 'FAILED'}:   gguf-py's dequantizer gives the same")
    import shutil; shutil.rmtree(tmp); sys.exit(bool(failed))
main()

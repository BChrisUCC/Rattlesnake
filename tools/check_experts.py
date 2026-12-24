"""tools/check_experts.py [--speed] [FORMAT...]: the experts' kernels on both cards against sums in FP64. The limit is 1e-4 of the sum of the products' sizes."""
import numpy as np, os, subprocess, sys, tempfile
KINDS = {'Q4_K': (12, 256, 144, [0, 2]), 'Q5_K': (13, 256, 176, [0, 2]), 'Q6_K': (14, 256, 210, [208]), 'IQ4_XS': (23, 256, 136, [0]),
         'IQ4_NL': (20, 32, 18, [0]), 'MXFP4': (39, 32, 17, []), 'Q8_0': (8, 32, 34, [0]), 'F16': (1, 1, 2, [0]),
         'Q4_0': (2, 32, 18, [0]), 'Q5_1': (7, 32, 24, [0, 2]), 'Q2_K': (10, 256, 84, [80, 82]), 'Q3_K': (11, 256, 110, [108]), 'IQ2_XXS': (16, 256, 66, [0]),
         'IQ3_S': (21, 256, 110, [0]), 'IQ1_S': (19, 256, 50, [0])}
if [own for own in sys.argv[1:] if own[:2] != '--']: KINDS = {own: KINDS[own] for own in sys.argv[1:] if own[:2] != '--'}
rng = np.random.default_rng(3); tmp = tempfile.mkdtemp(dir='/dev/shm'); failed = 0
for name, (kind, block, size, scales) in KINDS.items():
    for columns, rows in ((2048, 512), (2560, 256), (256, 256)):
        b = rng.integers(0, 256, (3 * (2 * columns * rows + rows * 64) // block, size), np.uint8)
        for at in scales: b[:, at + 1] = b[:, at + 1] & 0x83 | 0x2c
        if name == 'MXFP4': b[:, 0] = b[:, 0] % 16 + 110
        b.tofile(tmp + '/b')
        x = rng.standard_normal((5, columns)).astype('f4') * .01
        x[1, ::32] *= 1e4                       # one large number in each run
        x[2, 32:96] = 0; x[2, 100:] *= 1e-3     # empty runs
        x[3] = np.where(np.arange(columns) % 2, .01, -.01) # all as large as the largest, which is where rounding could overflow
        x[4, 7] = np.nan
        x.tofile(tmp + '/x')
        for device in '01':
            for gate, tiles in ('1', {}), ('0', {}), ('1', {'TILES': '1'}), ('0', {'TILES': '1'}):
                r = subprocess.run(['bazel-bin/tests/gpu/experts', 'check', str(kind), str(columns), str(rows), gate, tmp + '/b', tmp + '/x'],
                                   capture_output=True, text=True, env={'DEVICE': device, **tiles})
                try: inner, out, bad = r.stdout.split(); ok = float(inner) <= 1e-4 and float(out) <= 1e-4 and bad == '0'
                except ValueError: inner, out, bad, ok = r.stderr[-200:], '', '', False
                failed += not ok
                print(f'{"ok" if ok else "FAILED"}: card {device} {name:6s} {columns}x{rows} {"gate" if gate == "1" else "square"}{", sorted" if tiles else ""}: inner {inner}, outer {out}, {bad} wrong NaN')
        if '--speed' in sys.argv and columns == 2048:
            for gate in '10':
                for tokens in (1, 32):
                    t = [subprocess.run(['bazel-bin/tests/gpu/experts', 'speed', str(kind), str(columns), str(rows), gate, tmp + '/b', tmp + '/x', str(tokens)],
                         capture_output=True, text=True, env={'DEVICE': device}).stdout.strip() for device in '01']
                    print(f'   speed {name} {"gate" if gate == "1" else "square"} {tokens} tokens: {t[0]} us on card 0, {t[1]} us on card 1')
import shutil; shutil.rmtree(tmp); print('failed:', failed); sys.exit(bool(failed))

#!/usr/bin/env python3
"""check_steer.py PROGRAM [CARD_PROGRAM DEVICE]: tries engine/steer (tests/steer:check) on files made here: sound ones, broken ones, the steps against 64-bit
math, and the marks of settings. It needs no model, and takes some seconds. With CARD_PROGRAM (tests/steer:card), the kernel is tried on that card too."""
import concurrent.futures, os, struct, subprocess, sys, tempfile
import numpy as np

program = os.path.abspath(sys.argv[1])
folder = tempfile.mkdtemp(prefix='steer')
HIDDEN, BLOCKS = 64, 5
rng = np.random.default_rng(7)
failed = []


def text(value): return struct.pack('<Q', len(value.encode())) + value.encode()


def gguf(name, pairs, tensors):
    """`tensors` has names, shapes (row length first) and arrays, and a number for the type if it isn't F32."""
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(pairs))
    for key, value in pairs.items():
        head += text(key) + (struct.pack('<I', 8) + text(value) if isinstance(value, str) else struct.pack('<If', 6, value) if isinstance(value, float) else struct.pack('<II', 4, value))
    data = b''
    for tensor in tensors:
        own, shape, values = tensor[:3]
        kind = tensor[3] if len(tensor) > 3 else 0
        head += text(own) + struct.pack('<I', len(shape)) + b''.join(struct.pack('<Q', n) for n in shape) + struct.pack('<IQ', kind, len(data))
        raw = np.asarray(values, np.float16 if kind == 1 else np.float32).tobytes()
        data += raw + bytes(-len(raw) % 32)
    path = os.path.join(folder, name)
    with open(path, 'wb') as out: out.write(head + bytes(-len(head) % 32) + data)
    return path


def run(*words):
    done = subprocess.run([program, *map(str, words)], capture_output=True, text=True, timeout=30)
    return done.returncode, done.stdout.strip()


def unit():
    v = rng.normal(size=HIDDEN)
    return v / np.linalg.norm(v)


def say(good, what):
    print(('ok: ' if good else 'FAILED: ') + what)
    if not good: failed.append(what)


OWN = {'general.type': 'steer', 'general.architecture': 'qwen4exp', 'steer.version': 1}
one = ('blk.2.mixer.direction', [HIDDEN], unit())
two = ('blk.4.ffn.direction', [HIDDEN], unit())
extras = [('blk.2.mixer.strength', [1], [0.75]), ('blk.2.mixer.center', [1], [1.5])]
VECTOR = {'general.architecture': 'controlvector', 'controlvector.model_hint': 'qwen4exp'}


def read(path, *layers): return run('read', 'qwen4exp', BLOCKS, HIDDEN, *layers, path)


good = gguf('good.gguf', OWN, [two, one, *extras])
code, out = read(good)
lines = out.splitlines()
say(code == 0 and lines[1].startswith('2 Mixer Along { center: 1.5 } 0.75') and lines[2].startswith('4 Ffn Along { center: 0'), 'a file of this program')
say(read(gguf('turned.gguf', OWN, [one, extras[1], extras[0], two]))[1].split()[1] == lines[0].split()[1], 'another order in the file has the same digest')
other = gguf('other.gguf', OWN, [two, one, ('blk.2.mixer.strength', [1], [0.5]), extras[1]])
say(read(other)[1].split()[1] != lines[0].split()[1], 'another strength in the file has another digest')
code, out = read(good, 0, 3)
say(code == 0 and len(out.splitlines()) == 2, 'only some layers')
say(read(good, 0, 1)[0] == 1, 'no direction in the layers is refused')
rows = np.stack([unit(), unit()])
code, out = read(gguf('rows.gguf', OWN, [('blk.3.ffn.direction', [HIDDEN, 2], rows), ('blk.3.ffn.strength', [2], [0.5, 2.0])]))
say(code == 0 and [line.split()[7] for line in out.splitlines()[1:]] == ['0.5', '2'], f'two directions in one place {out}')
control = gguf('control.gguf', VECTOR, [(f'direction.{n}', [HIDDEN], unit() * 3) for n in range(1, BLOCKS)])
code, out = read(control)
say(code == 0 and [line.split()[:3] for line in out.splitlines()[1:]] == [[str(n), 'State', 'Add'] for n in range(1, BLOCKS)], 'a control vector')

nan = unit(); nan[3] = np.nan
bad = {
    'a model file': gguf('b1.gguf', {'general.architecture': 'qwen4exp'}, [one]),
    'another model': gguf('b2.gguf', {**OWN, 'general.architecture': 'nemochonk'}, [one]),
    'another version': gguf('b3.gguf', {**OWN, 'steer.version': 2}, [one]),
    'another length of the vector': gguf('b4.gguf', OWN, [('blk.2.mixer.direction', [32], unit()[:32])]),
    'a length that is not 1': gguf('b5.gguf', OWN, [('blk.2.mixer.direction', [HIDDEN], unit() * 1.2)]),
    'a number that is not finite': gguf('b6.gguf', OWN, [('blk.2.mixer.direction', [HIDDEN], nan)]),
    'a layer that is not there': gguf('b7.gguf', OWN, [('blk.5.mixer.direction', [HIDDEN], unit())]),
    'an unknown place': gguf('b8.gguf', OWN, [('blk.2.head.direction', [HIDDEN], unit())]),
    'an unknown tensor': gguf('b9.gguf', OWN, [one, ('blk.2.mixer.bias', [1], [1.0])]),
    'a strength alone': gguf('b10.gguf', OWN, [one, ('blk.3.mixer.strength', [1], [1.0])]),
    'fewer strengths than directions': gguf('b18.gguf', OWN, [('blk.3.ffn.direction', [HIDDEN, 2], rows), ('blk.3.ffn.strength', [1], [0.5])]),
    'half precision': gguf('b11.gguf', OWN, [('blk.2.mixer.direction', [HIDDEN], unit(), 1)]),
    'nothing in it': gguf('b12.gguf', OWN, []),
    'a layer number with a zero in front': gguf('b13.gguf', OWN, [('blk.02.mixer.direction', [HIDDEN], unit())]),
    'a control vector for block 0': gguf('b14.gguf', VECTOR, [('direction.0', [HIDDEN], unit())]),
    'a control vector for a layer that is not there': gguf('b15.gguf', VECTOR, [(f'direction.{BLOCKS}', [HIDDEN], unit())]),
    'a control vector with something else': gguf('b16.gguf', VECTOR, [('direction.1', [HIDDEN], unit()), ('other', [1], [1.0])]),
}
short = os.path.join(folder, 'b17.gguf')
with open(good, 'rb') as whole, open(short, 'wb') as cut: cut.write(whole.read()[:-40])
bad['a file that ends early'] = short
bad['no file'] = os.path.join(folder, 'missing.gguf')
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    for what, (code, out) in zip(bad, pool.map(lambda path: read(path), bad.values())):
        say(code == 1 and out.startswith('refused: '), f'refused: {what}')

worst = {'act': 0.0, 'card': 0.0}
for size in (64, 2048, 2051):
    v = rng.normal(size=size); v = (v / np.linalg.norm(v)).astype(np.float32)
    rows = (rng.normal(size=(9, size)) * 5).astype(np.float32)
    path, out = os.path.join(folder, 'x.bin'), os.path.join(folder, 'y.bin')
    np.concatenate([v, rows.ravel()]).tofile(path)
    for strength in (0.0, 0.5, 1.0, 2.0, -1.5):
        for center in ('0', '2.5', 'add'):
            wide, own = rows.astype(np.float64), v.astype(np.float64)
            want = wide + strength * own if center == 'add' else wide - strength * np.outer(wide @ own - float(center), own)
            for by in ['act', 'card'][:1 + (len(sys.argv) > 2)]:
                if by == 'act': assert run('act', path, size, strength, center, out)[0] == 0
                else: subprocess.run([os.path.abspath(sys.argv[2]), 'act', path, str(size), str(strength), center, out, sys.argv[3]], check=True, timeout=60)
                got = np.fromfile(out, np.float32).reshape(rows.shape)
                if strength == 0.0 and by == 'act': say(got.tobytes() == rows.tobytes(), f'strength 0 keeps every bit ({size}, {center})')
                worst[by] = max(worst[by], np.abs(got - want).max() / np.abs(rows).max())
say(worst['act'] < 1e-6, f"the steps against 64-bit math: at most {worst['act']:.2e} of the largest number")
if len(sys.argv) > 2: say(worst['card'] < 1e-6, f"the kernel on card {sys.argv[3]} against 64-bit math: at most {worst['card']:.2e} of the largest number")

marks = {key: run('mark', *key)[1] for key in [('0', '0'), ('-0', '0'), ('1', '0'), ('0', '1'), ('1', '1'), ('1', '2'), ('1', '-1')]}
say(marks[('0', '0')] == marks[('-0', '0')] == 'none', 'all off has no mark')
say(len({mark for mark in marks.values() if mark != 'none'}) == 5, 'each other setting has its own mark')
print('all ok' if not failed else f'{len(failed)} FAILED')
sys.exit(bool(failed))

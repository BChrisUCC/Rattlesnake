#!/usr/bin/env python3
"""check_steer.py PROGRAM [CARD_PROGRAM DEVICE]: tries engine/steer (tests/steer:check) on files made here: sound ones, broken ones, the steps against 64-bit
math, the marks of settings, and LoRA adapters. It needs no model, and takes some seconds. With CARD_PROGRAM (tests/steer:card), the kernel is tried on that card too."""
import concurrent.futures, json, os, struct, subprocess, sys, tempfile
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
# NInfer-all's form: the directions are the columns, and the model's name has its size.
NINFER = {'general.type': 'adapter', 'general.architecture': 'qwen4exp_nano', 'adapter.type': 'ninfer.direction'}
powers = ('blk.3.ffn_output.strength', [2], [0.5, 2.0])
form = [('blk.3.ffn_output.basis', [2, HIDDEN], rows.T), powers, ('blk.2.attn_output.basis', [1, HIDDEN], one[2])]
same = gguf('same.gguf', OWN, [('blk.3.ffn.direction', [HIDDEN, 2], rows), ('blk.3.ffn.strength', [2], [0.5, 2.0]), one])
code, out = read(gguf('ninfer.gguf', NINFER, form))
say(code == 0 and out.split()[1] == read(same)[1].split()[1], f"NInfer-all's directions are the same as in this program's own form {out if code else ''}")
for what, pairs, tensors in (('for another model', {**NINFER, 'general.architecture': 'nemochonk_nano'}, form), ('for a model whose name only begins alike', {**NINFER, 'general.architecture': 'qwen4expo'}, form),
                             ('with rows instead of columns', NINFER, [('blk.3.ffn_output.basis', [HIDDEN, 2], rows)]), ('with names of the own form', NINFER, [one])):
    code, out = read(gguf('ninfer_bad.gguf', pairs, tensors)); say(code == 1, f"refused: NInfer-all's directions {what}")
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

# LoRA adapters: small models of a kind, whose matrices have these columns, rows and experts.
COLUMNS, KEYS, VALUES = 40, 6, 9
MODEL = {'blk.0.attn_q.weight': (COLUMNS, 24, 1), 'blk.0.attn_qkv_gate.weight': (COLUMNS, 2 * KEYS + 2 * VALUES, 1), 'blk.0.ssm_out.weight': (VALUES, COLUMNS, 1),
         'blk.0.ssm_beta_alpha.weight': (COLUMNS, 8, 1), 'blk.1.ffn_down_exps.weight': (24, COLUMNS, 5), 'output.weight': (COLUMNS, 100, 1)}
LORA = {'general.type': 'adapter', 'general.architecture': 'qwen4exp', 'adapter.type': 'lora', 'adapter.lora.alpha': 6.0}


def pair(name, columns, rows, rank=3, experts=1, kind=0):
    """The two halves of a matrix, with the length of a row first, and the arrays."""
    deep = [experts] if experts > 1 else []
    a, b = rng.normal(size=(experts, rank, columns)).astype(np.float32), rng.normal(size=(experts, rows, rank)).astype(np.float32)
    return [(name + '.lora_a', [columns, rank, *deep], a, kind), (name + '.lora_b', [rank, rows, *deep], b, kind)]


def adapter(path, architecture='qwen4exp'): return run('adapter', architecture, path, *(f'{name}={a},{b},{c}' for name, (a, b, c) in MODEL.items()))


whole = [*pair('blk.0.attn_q.weight', COLUMNS, 24), *pair('blk.1.ffn_down_exps.weight', 24, COLUMNS, 2, 5), *pair('output.weight', COLUMNS, 100, 1)]
sound = gguf('lora.gguf', LORA, whole)
code, out = adapter(sound)
say(code == 0 and [line.split()[1:] for line in out.splitlines()[1:]] == [f'experts {e} rank {r} columns {c} rows {n} from 0 factor {f}'.split() for e, r, c, n, f in ((1, 3, COLUMNS, 24, 2), (5, 2, 24, COLUMNS, 3), (1, 1, COLUMNS, 100, 6))], f'an adapter {out}')
say(adapter(gguf('lora.gguf', LORA, whole[::-1]))[1] == out, 'an adapter in another order is the same')
say(adapter(gguf('lora.gguf', {**LORA, 'adapter.lora.alpha': 7.0}, whole))[1].split()[1] != out.split()[1], 'another alpha has another digest')
none = {key: own for key, own in LORA.items() if key != 'adapter.lora.alpha'}
for what, pairs in (('no alpha', none), ('alpha 0', {**LORA, 'adapter.lora.alpha': 0.0})): say(adapter(gguf('lora0.gguf', pairs, whole))[1].endswith('factor 1'), f'{what} means that the strength alone counts')
parts = [('attn_qkv', 2 * KEYS + VALUES, 0), ('attn_gate', VALUES, 2 * KEYS + VALUES), ('ssm_beta', 4, 0), ('ssm_alpha', 4, 4)]
code, out = adapter(gguf('parts.gguf', LORA, [own for name, rows, _ in parts for own in pair(f'blk.0.{name}.weight', COLUMNS, rows)]))
seen = sorted((line.split()[0], int(line.split()[8]), int(line.split()[10])) for line in out.splitlines()[1:])
say(code == 0 and seen == sorted((f"blk.0.{'attn_qkv_gate' if 'attn' in name else 'ssm_beta_alpha'}.weight", rows, first) for name, rows, first in parts), f'parts of joined matrices {out}')
q = pair('blk.0.attn_q.weight', COLUMNS, 24)
nan = q[0][2].copy(); nan[0, 1, 5] = np.inf
bad = {
    'a file with directions': (OWN, [one]), 'an adapter for another model': ({**LORA, 'general.architecture': 'nemochonk'}, q),
    'an adapter of another kind': ({**LORA, 'adapter.type': 'ia3'}, q), 'half a pair': (LORA, q[:1]), 'the other half': (LORA, q[1:]), 'an adapter with nothing in it': (LORA, []),
    'a tensor that is no part of a pair': (LORA, [*q, ('blk.0.attn_norm.weight', [COLUMNS], unit()[:COLUMNS])]), 'a matrix that the model has not': (LORA, [*q, *pair('blk.7.attn_q.weight', COLUMNS, 24)]),
    'too few columns': (LORA, pair('blk.0.attn_q.weight', COLUMNS - 1, 24)), 'too many rows': (LORA, pair('blk.0.attn_q.weight', COLUMNS, 25)),
    'two ranks': (LORA, [q[0], pair('blk.0.attn_q.weight', COLUMNS, 24, 4)[1]]), 'too few experts': (LORA, pair('blk.1.ffn_down_exps.weight', 24, COLUMNS, 2, 4)),
    'a number that is not finite in an adapter': (LORA, [(*q[0][:2], nan), q[1]]), 'an alpha that is not finite': ({**LORA, 'adapter.lora.alpha': float('nan')}, q),
    'too high a rank': (LORA, pair('blk.0.attn_q.weight', COLUMNS, 24, 1025)),
}
for at, (what, (pairs, tensors)) in enumerate(bad.items()):
    code, out = adapter(gguf(f'l{at}.gguf', pairs, tensors)); say(code == 1 and out.startswith('refused: '), f'refused: {what}')

code, out = adapter(gguf('ninfer.gguf', NINFER, form)); say(code == 1 and '--steer' in out, f'directions given as an adapter: {out}')

# The converter from PEFT's form, with its own order of joined experts.
def peft(where, tensors, **config):
    os.makedirs(os.path.join(folder, where), exist_ok=True); head, data = {}, b''
    for name, values in tensors.items():
        raw = np.ascontiguousarray(values, np.float32).tobytes(); head[name] = {'dtype': 'F32', 'shape': list(values.shape), 'data_offsets': [len(data), len(data) + len(raw)]}; data += raw
    head = json.dumps(head).encode()
    with open(os.path.join(folder, where, 'adapter_model.safetensors'), 'wb') as f: f.write(struct.pack('<Q', len(head)) + head + data)
    config = {'peft_type': 'LORA', 'base_model_name_or_path': 'Qwen/Qwen4-35B-A3B', 'r': 2, 'lora_alpha': 3, 'bias': 'none', **config}
    with open(os.path.join(folder, where, 'adapter_config.json'), 'w') as f: json.dump(config, f)
    to = os.path.join(folder, f'{where}.gguf'); done = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'convert_lora.py'), os.path.join(folder, where), to], capture_output=True, text=True)
    return done.returncode, to, done.stderr
LAYER = 'base_model.model.model.language_model.layers.'
qa, qb, ea, eb = (rng.normal(size=s).astype(np.float32) for s in ((2, COLUMNS), (24, 2), (5, 2, 24), (5, COLUMNS, 2)))
linear = {LAYER + '0.self_attn.q_proj.lora_A.weight': qa, LAYER + '0.self_attn.q_proj.lora_B.weight': qb}
joined = {LAYER + '1.mlp.experts.lora_A.weight': ea.reshape(10, 24), LAYER + '1.mlp.experts.lora_B.weight': eb.transpose(1, 2, 0).reshape(COLUMNS, 10)}
code, to, why = peft('peft', {**linear, **joined}, target_parameters=['model.layers.1.mlp.experts.down_proj'])
want = gguf('want.gguf', {**LORA, 'adapter.lora.alpha': 0.0}, [('blk.0.attn_q.weight.lora_a', [COLUMNS, 2], qa), ('blk.0.attn_q.weight.lora_b', [2, 24], qb * np.float32(1.5)),
    ('blk.1.ffn_down_exps.weight.lora_a', [24, 2, 5], ea), ('blk.1.ffn_down_exps.weight.lora_b', [2, COLUMNS, 5], eb * np.float32(1.5))])
say(code == 0 and adapter(to)[0] == 0 and adapter(to)[1].split()[1] == adapter(want)[1].split()[1], f'an adapter converted from the form of PEFT {why}')
# Value head v of key head k is number 2 k + v in Hugging Face's model and k + 16 v in the file.
place = [2 * k + v for v in range(2) for k in range(16)]; wide = [128 * own + i for own in place for i in range(128)]
sizes = {'out_proj': (4096, 32), 'in_proj_qkv': (32, 8192), 'in_proj_z': (32, 4096), 'in_proj_b': (32, 32), 'in_proj_a': (32, 32)}
thin = {name: [rng.normal(size=s).astype(np.float32) for s in ((1, c), (r, 1))] for name, (c, r) in sizes.items()}
code, to, why = peft('peft_heads', {f'{LAYER}0.linear_attn.{name}.lora_{half}.weight': own for name, both in thin.items() for half, own in zip('AB', both)}, r=1, lora_alpha=1)
def both(first, second):
    b = np.zeros((len(first[1]) + len(second[1]), 2), np.float32); b[:len(first[1]), :1], b[len(first[1]):, 1:] = first[1], second[1]
    return np.concatenate([first[0], second[0]]), b
qkv, gate, beta, alpha = ((thin[name][0], thin[name][1][order]) for name, order in (('in_proj_qkv', [*range(4096), *(4096 + own for own in wide)]), ('in_proj_z', wide), ('in_proj_b', place), ('in_proj_a', place)))
wanted = {'ssm_out': (thin['out_proj'][0][:, wide], thin['out_proj'][1]), 'attn_qkv_gate': both(qkv, gate), 'ssm_beta_alpha': both(beta, alpha)}
data = open(to, 'rb').read() if code == 0 else b''
say(all(f'blk.0.{name}.weight.lora_a'.encode() in data and all(own.tobytes() in data for own in halves) for name, halves in wanted.items()), f"the converter joins matrices as the model has them, with Qwen4's value heads in the file's order {why}")
for what, tensors, config in (('DoRA', linear, {'use_dora': True}), ('an unknown part', {**linear, LAYER + '0.mlp.gate.lora_A.weight': qa, LAYER + '0.mlp.gate.lora_B.weight': qb}, {}), ('another model', linear, {'base_model_name_or_path': 'a/Llama'}),
                              ('one half', dict(list(linear.items())[:1]), {}), ("the experts' other matrices", joined, {'target_parameters': ['mlp.experts.up_proj']}), ('another rank than the config says', linear, {'r': 4})):
    code, to, why = peft('peft_bad', tensors, **config); say(code != 0 and why.startswith('convert_lora.py: ') and not os.path.exists(to), f'the converter refuses {what}: {why.strip()[-120:]}')

worst = 0.0
path, out = os.path.join(folder, 'x.bin'), os.path.join(folder, 'y.bin')
for kind in (0, 1):
    # The second half of a joined matrix, too.
    for name, base, rows_, first in (('blk.0.attn_q.weight',) * 2 + (24, 0), ('blk.0.ssm_alpha.weight', 'blk.0.ssm_beta_alpha.weight', 4, 4), ('blk.1.ffn_down_exps.weight',) * 2 + (COLUMNS, 0)):
        columns, rows, experts = MODEL[base]
        halves = pair(name, columns, rows_, 3, experts, kind)
        a, b = (own[2].astype(np.float16 if kind else np.float32).astype(np.float64) for own in halves)
        file = gguf('add.gguf', LORA, halves)
        x, y = rng.normal(size=columns).astype(np.float32), rng.normal(size=rows).astype(np.float32)
        np.concatenate([x, y]).tofile(path)
        for expert in {0, experts - 1}:
            assert run('add', 'qwen4exp', file, f'{base}={columns},{rows},{experts}', base, expert, -0.75, path, out)[0] == 0
            want = y.astype(np.float64); want[first:first + rows_] += -0.75 * 6 / 3 * b[expert] @ (a[expert] @ x)
            worst = max(worst, np.abs(np.fromfile(out, np.float32) - want).max() / np.abs(want).max())
say(worst < 1e-6, f"an adapter's part on the processor against 64-bit math, from full and half precision: at most {worst:.2e} of the largest number")
if len(sys.argv) > 2:
    worst = kept = 0.0
    for columns, rank, rows, count, step, first in ((2048, 16, 512, 5, 512, 0), (700, 1, 300, 1, 900, 600), (33, 1024, 7, 300, 20, 11), (4096, 64, 151, 3, 151, 0),
                                                   # A few vectors take another way than many, if the halves aren't small.
                                                   (2048, 32, 12288, 1, 12288, 0), (2048, 32, 4095, 8, 12300, 8193), (2048, 16, 512, 9, 512, 0)):
        a, b, x, y = (rng.normal(size=shape).astype(np.float32) for shape in ((rank, columns), (rows, rank), (count, columns), (count, step)))
        np.concatenate([own.ravel() for own in (a, b, x, y)]).tofile(path)
        subprocess.run([os.path.abspath(sys.argv[2]), 'low', path, *map(str, (columns, rank, rows, count, step, first, 0.3)), out, sys.argv[3]], check=True, timeout=60)
        got, want = np.fromfile(out, np.float32).reshape(y.shape), y.astype(np.float64)
        want[:, first:first + rows] += np.float32(0.3) * (x.astype(np.float64) @ a.T.astype(np.float64)) @ b.T.astype(np.float64)
        worst = max(worst, np.abs(got - want).max() / np.abs(want).max())
        others = np.r_[0:first, first + rows:step]; kept = max(kept, np.abs(got[:, others] - y[:, others]).max(initial=0))
    say(worst < 2e-6 and kept == 0, f"an adapter's part on card {sys.argv[3]} against 64-bit math: at most {worst:.2e} of the largest number")

worst, effect = map(float, run('thins')[1].split())
say(worst < 2e-6 and effect > .01, f"routed experts with an adapter on the processor against 64-bit math: at most {worst:.2e} wrong, where the adapter changes {effect:.2e} or more")
worst, rank = run('merge')[1].split()
say(float(worst) < 1e-6 and rank == '5', f"two adapters for the same experts, joined, add what each adds alone, at most {float(worst):.2e} wrong")
with tempfile.TemporaryDirectory() as place:
    lines = [own.split() for own in run('contrast', os.path.join(place, 'found.gguf'))[1].splitlines()]
    say(lines[0][:2] == ['1', 'mixer'] and float(lines[0][2]) > .99 and abs(float(lines[0][3]) - float(lines[0][5])) < .1 and float(lines[0][4]) > 5, f"the direction between two lists of texts, and its center: {lines[0]}")
    say(lines[1][:2] == ['2', 'ffn'] and float(lines[1][4]) < 1, f"two lists without a difference lie {float(lines[1][4]):.2f} deviations apart, and nothing is written for them")
    ends = [float(own[0]) for own in lines[2:]]
    say(all(abs(own - want) < .2 for own, want in zip(ends, [5, 2, -1])), f"a text of the first list at 5 along it, with the strengths 0, 1 and 2: {ends}")
if len(sys.argv) > 2:
    worst, effect = map(float, subprocess.run([os.path.abspath(sys.argv[2]), 'thins', sys.argv[3]], check=True, timeout=60, capture_output=True, text=True).stdout.split())
    say(worst < 2e-6 and effect > .01, f"the same on card {sys.argv[3]}: at most {worst:.2e} wrong, where the adapter changes {effect:.2e} or more")

marks = {key: run('mark', *key)[1] for key in [('0', '0'), ('-0', '0'), ('1', '0'), ('0', '1'), ('1', '1'), ('1', '2'), ('1', '-1')]}
say(marks[('0', '0')] == marks[('-0', '0')] == 'none', 'all off has no mark')
say(len({mark for mark in marks.values() if mark != 'none'}) == 5, 'each other setting has its own mark')
print('all ok' if not failed else f'{len(failed)} FAILED')
sys.exit(bool(failed))

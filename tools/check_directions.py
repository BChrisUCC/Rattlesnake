#!/usr/bin/env python3
"""check_directions.py PROGRAM: engine/directions on small made-up models whose change is known. PROGRAM is bazel-bin/tests/directions/find. No card."""
import os, struct, subprocess, sys, tempfile
import numpy as np

random = np.random.default_rng(1)

def gguf(path, kind, blocks, tensors):
    tensors = {name: own.astype('<f4') for name, own in tensors.items()}
    text = lambda own: struct.pack('<Q', len(own)) + own.encode()
    out = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 2) + text('general.architecture') + struct.pack('<I', 8) + text(kind) + text(f'{kind}.block_count') + struct.pack('<II', 4, blocks)
    at = 0
    for name, own in tensors.items():
        out += text(name) + struct.pack('<I', own.ndim) + struct.pack(f'<{own.ndim}Q', *own.shape[::-1]) + struct.pack('<IQ', 0, at)
        at += -(-own.nbytes // 32) * 32
    out += bytes(-len(out) % 32)
    for own in tensors.values(): out += own.tobytes() + bytes(-own.nbytes % 32)
    open(path, 'wb').write(out)

def unit(size): v = random.normal(size=size); return v / np.linalg.norm(v)
def taken(w, v, by): return w - by * np.einsum('r,...c->...rc', v, np.einsum('r,...rc->...c', v, w))
def kept(w, v, by):
    long = np.linalg.norm(w, axis=-1, keepdims=True); new = taken(w / long, v, by)
    return new / np.linalg.norm(new, axis=-1, keepdims=True) * long

hidden, faults = 256, 0
def check(what, good, seen=''):
    global faults; faults += not good; good or print('FAILED', what, seen)

def trial(folder, noise, slack):
    """One made-up model, with this much noise of rounding, and how far the strengths may be off."""
    # Rows of very different lengths, one of them huge, and a change in all of them.
    lengths = np.exp(random.normal(size=(hidden, 1))); lengths[7] = 15
    first, second = {}, {}
    rounded = lambda own: own + own.std(axis=-1, keepdims=True) * random.normal(size=own.shape) * noise
    def add(name, own, new): first[name], second[name] = rounded(own), rounded(new)
    make = lambda *shape: random.normal(size=shape) * lengths
    v = np.linalg.qr(random.normal(size=(hidden, 8)))[0].T
    for block, by in enumerate([1.0, 1.7]):
        shexp, exps, out = make(hidden, 128), make(16, hidden, 64), make(hidden, 512)
        add(f'blk.{block}.attn_output.weight', out, taken(out, v[2 * block], by))
        add(f'blk.{block}.ffn_down_shexp.weight', shexp, taken(shexp, v[2 * block + 1], by)); add(f'blk.{block}.ffn_down_exps.weight', exps, taken(exps, v[2 * block + 1], by))
    # Two directions at once, with their own strengths.
    out = make(hidden, 512); add('blk.2.ssm_out.weight', out, taken(taken(out, v[6], 1.0), v[7], .5))
    own = make(hidden, 128); first['blk.2.ffn_down_shexp.weight'] = second['blk.2.ffn_down_shexp.weight'] = own
    # One output direction, but it takes something else in than what it takes out. Keeping the length of each row does that too.
    out = make(hidden, 512); add('blk.3.attn_output.weight', out, out + 3 * np.outer(v[5] * lengths[:, 0], unit(512)))
    out = make(hidden, 128); add('blk.3.ffn_down_shexp.weight', out, out)
    out = make(hidden, 512); add('blk.4.ssm_out.weight', out, kept(out, v[4], 1.0))
    gguf(f'{folder}/a', 'qwen4exp', 5, first); gguf(f'{folder}/b', 'qwen4exp', 5, second)
    done = subprocess.run([sys.argv[1], f'{folder}/a', f'{folder}/b', '0', '4', '4', f'{folder}/out'], capture_output=True, text=True, timeout=100)
    lines = done.stdout.splitlines(); check('it ends', done.returncode == 0 and len(lines) == 9, (done, lines))
    if len(lines) != 9: sys.exit(1)
    rows = [line.split() for line in lines]
    vectors = np.fromfile(f'{folder}/out', '<f4').reshape(-1, hidden)
    value = lambda row, name: row[row.index(name) + 1]
    strengths = lambda row: sorted(map(float, value(row, 'strengths').split(',')))
    near = lambda own, want: len(own) == len(want) and all(abs(a - b) < slack for a, b in zip(own, want))
    for at, by in enumerate([1.0, 1.0, 1.7, 1.7]):
        check(f'a direction taken out {by} times', rows[at][0] == 'taken' and near(strengths(rows[at]), [by]) and abs(vectors[at] @ v[at]) > .99, (lines[at], vectors[at] @ v[at]))
    if noise < .02: check('two directions', rows[4][0] == 'taken' and near(strengths(rows[4]), [.5, 1]) and np.linalg.norm(vectors[4:6] @ v[6:8].T) > 1.4 and all(abs(vectors[4:6] @ v[6:8].T).max(0) > .97), (lines[4], vectors[4:6] @ v[6:8].T))
    check('no change', rows[5][0] == 'same', lines[5])
    check('a change of another kind', rows[6][0] == 'other' and value(rows[6], 'count') == '1', lines[6])
    check('only noise', rows[7][0] == 'noise', lines[7])
    check('rows that kept their length', rows[8][0] == 'other', lines[8])
# Two files with about the same rounding, and then two with a coarse and different one, where a second direction can get lost.
with tempfile.TemporaryDirectory() as folder:
    for seed in range(5):
        for noise, slack in ((.01, .04), (.03, .15)):
            random = np.random.default_rng(seed); before = faults
            trial(folder, noise, slack); print(f'random numbers {seed}, noise {noise}: {"ok" if faults == before else "FAILED"}')
print('all ok' if not faults else f'failed: {faults}'); sys.exit(bool(faults))

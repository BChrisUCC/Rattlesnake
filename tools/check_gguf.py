#!/usr/bin/env python3
"""Compares the proved GGUF parser with a separate reader in Python, on real models and on made-up bad files.
Usage: check_gguf.py DUMP FUZZ ROUNDS MODEL_SHARDS [-- MODEL_SHARDS]..."""
import math, os, struct, subprocess, sys, tempfile
SIZES = {0:(1,4),1:(1,2),8:(32,34),12:(256,144),13:(256,176),14:(256,210),20:(32,18),23:(256,136),30:(1,2),39:(32,17)}
WIDTH = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def fnv(data):
    h = 0xcbf29ce484222325
    for b in data: h = (h ^ b) * 0x100000001b3 & 0xffffffffffffffff
    return h

def expected(path):
    with open(path, 'rb') as f: data = f.read(64 << 20)
    size, at = os.path.getsize(path), 24
    u32 = lambda a: struct.unpack_from('<I', data, a)[0]
    u64 = lambda a: struct.unpack_from('<Q', data, a)[0]
    assert data[:4] == b'GGUF' and u32(4) == 3
    tensors, pairs, align, lines = u64(8), u64(16), 32, []
    for _ in range(pairs):
        n = u64(at); key = data[at+8:at+8+n]; at += 8 + n; kind = u32(at); at += 4; array, count = 0, 1
        if kind == 9: array, kind, count = 1, u32(at), u64(at+4); at += 12
        start = at
        if kind == 8:
            for _ in range(count): at += 8 + u64(at)
        else: at += count * WIDTH[kind]
        if key == b'general.alignment': align = u32(start)
        lines.append(f'pair\t{key.decode()}\t{kind}\t{array}\t{count}\t{fnv(data[start:at])}')
    infos = []
    for _ in range(tensors):
        n = u64(at); name = data[at+8:at+8+n].decode(); at += 8 + n; dims = u32(at); at += 4
        shape = [u64(at+8*i) for i in range(dims)] + [1]*(4-dims); at += 8*dims
        infos.append((name, u32(at), shape, u64(at+4))); at += 12
    base = -(-at // align) * align
    for name, kind, shape, offset in infos:
        block, width = SIZES[kind]
        lines.append('\t'.join(map(str, ['tensor', name, kind, *shape, base+offset, math.prod(shape)//block*width])))
    return [f'file\t{size}\t{base}\t{align}'] + lines

def text(s): s = s if isinstance(s, bytes) else s.encode(); return struct.pack('<Q', len(s)) + s
def pair(key, kind, value): return text(key) + struct.pack('<I', kind) + value
def info(name, shape, kind, offset):
    return text(name) + struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, kind, offset)

PAIRS = [pair('general.alignment', 4, struct.pack('<I', 32)), pair('a.text', 8, text('hello')),
         pair('a.list', 9, struct.pack('<IQ', 8, 3) + text('x') + text('') + text('yz')),
         pair('a.words', 9, struct.pack('<IQ3I', 4, 3, 1, 2, 3)), pair('a.flag', 7, b'\1'), pair('a.float', 6, struct.pack('<f', 1.5))]
INFOS = [info('one', [256, 2], 12, 0), info('two', [3], 0, 288), info('three', [32, 2, 2], 39, 320)]

def build(pairs=PAIRS, infos=INFOS, version=3, magic=b'GGUF', pair_count=None, tensor_count=None, body=388, cut=None, pad=32):
    head = magic + struct.pack('<IQQ', version, len(infos) if tensor_count is None else tensor_count, len(pairs) if pair_count is None else pair_count)
    head += b''.join(pairs) + b''.join(infos)
    data = head + bytes(-len(head) % pad) + bytes(body)
    return data if cut is None else data[:cut]

BIG = 2**64 - 1
BAD = {
    'empty': (b'', 'HeaderTooLong'), 'only magic': (build(cut=4), 'HeaderTooLong'), 'cut in the pairs': (build(cut=60), 'HeaderTooLong'),
    'cut in the tensors': (build(cut=330), 'HeaderTooLong'), 'magic': (build(magic=b'GGUX'), 'NotGguf'), 'version 2': (build(version=2), 'Version'),
    'huge pair count': (build(pair_count=BIG), 'TooManyPairs'), 'huge tensor count': (build(tensor_count=BIG), 'TooManyTensors'),
    'huge key': (build(pairs=[struct.pack('<Q', BIG) + b'x'] ), 'HeaderTooLong'), 'empty key': (build(pairs=[pair('', 7, b'\1')]), 'BadKey'),
    'long key': (build(pairs=[pair('k'*257, 7, b'\1')]), 'BadKey'), 'value type 13': (build(pairs=[pair('k', 13, b'\1')]), 'BadValueType'),
    'array of arrays': (build(pairs=[pair('k', 9, struct.pack('<IQ', 9, 1))]), 'BadValueType'),
    'array count that wraps': (build(pairs=[pair('k', 9, struct.pack('<IQ', 10, 2**61))]), 'HeaderTooLong'),
    'string array count': (build(pairs=[pair('k', 9, struct.pack('<IQ', 8, BIG))]), 'HeaderTooLong'),
    'same key twice': (build(pairs=PAIRS + PAIRS[-1:]), 'DuplicateKey'), 'alignment 0': (build(pairs=[pair('general.alignment', 4, bytes(4))]), 'BadAlignment'),
    'alignment 12': (build(pairs=[pair('general.alignment', 4, struct.pack('<I', 12))]), 'BadAlignment'),
    'alignment as text': (build(pairs=[pair('general.alignment', 8, text('32'))]), 'BadAlignment'),
    'empty name': (build(infos=[info('', [1], 0, 0)]), 'BadName'), 'same tensor twice': (build(infos=[INFOS[0], info('one', [3], 0, 288)]), 'DuplicateTensor'),
    'no dimensions': (build(infos=[info('t', [], 0, 0)]), 'BadShape'), 'five dimensions': (build(infos=[info('t', [1]*5, 0, 0)]), 'BadShape'),
    'zero length': (build(infos=[info('t', [0], 0, 0)]), 'BadShape'), 'part of a block': (build(infos=[info('t', [100], 12, 0)]), 'BadShape'),
    'size that wraps': (build(infos=[info('t', [2**32, 2**32, 2], 0, 0)]), 'BadShape'), 'unsupported type': (build(infos=[info('t', [32], 2, 0)]), 'UnsupportedQuant'),
    'overlap': (build(infos=[INFOS[0], info('two', [3], 0, 0)]), 'BadOffset'), 'gap': (build(infos=[INFOS[0], info('two', [3], 0, 320)]), 'BadOffset'),
    'data cut short': (build(body=387), 'PastEnd'), 'no data': (build(body=0), 'PastEnd'), 'offset that wraps': (build(infos=[info('t', [3], 0, BIG - 31)]), 'BadOffset'),
}

def main():
    dump, fuzz, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]); failed = 0
    run = lambda *a: subprocess.run(a, capture_output=True, text=True)
    def check(name, ok, detail=''):
        nonlocal failed; failed += not ok
        print(('ok: ' if ok else 'FAILED: ') + name + ('' if ok else f' {detail}'))
    models, group = [], []
    for a in sys.argv[4:] + ['--']:
        if a == '--': models.append(group) if group else None; group = []
        else: group.append(a)
    for shards in models:
        out = run(dump, *shards); want = [l for p in shards for l in expected(p)] + ['shards\t1']; got = out.stdout.splitlines()
        check(f'{os.path.basename(shards[0])} and its shards: {len(want)} lines agree', got == want, (out.returncode, next(((g, w) for g, w in zip(got, want) if g != w), (len(got), len(want)))))
        if len(shards) > 1:
            check('shards in the wrong order are refused', run(dump, *shards[::-1]).stdout.splitlines()[-1] == 'shards\t0')
            check('a missing shard is refused', run(dump, shards[0]).stdout.splitlines()[-1] == 'shards\t0')
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'x.gguf')
        def put(data): open(path, 'wb').write(data)
        put(build()); check('the made-up file agrees', run(dump, path).stdout.splitlines() == expected(path) + ['shards\t1'])
        wrong = []
        for name, (data, error) in BAD.items():
            put(data); out = run(dump, path)
            if out.stdout != f'error\t{error}\n' or out.returncode: wrong.append((name, error, out.stdout[-200:], out.returncode))
        check(f'{len(BAD)} bad files each give the expected error', not wrong, wrong)
        put(build())
        for seed in (1, 2, 3):
            out = run(fuzz, path, str(os.path.getsize(path)), str(rounds), str(seed)); print(out.stdout, end='')
            check(f'fuzzing with seed {seed}', out.returncode == 0 and 'rounds:' in out.stdout, (out.returncode, out.stderr[-300:]))
    sys.exit(bool(failed))
main()

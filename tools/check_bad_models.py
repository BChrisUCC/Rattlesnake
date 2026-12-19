#!/usr/bin/env python3
"""Gives `rattlenode` damaged model files. It has to end with a message and not crash.
Usage: check_bad_models.py PROGRAM MODEL_FIRST_SHARD MODEL_SECOND_SHARD WORK_FOLDER [COUNT]"""
import os, random, subprocess, sys, struct
program, first, second, work = sys.argv[1:5]; count = int(sys.argv[5]) if len(sys.argv) > 5 else 200
os.makedirs(work, exist_ok=True); random.seed(1)
names = [f'{work}/m-0000{i}-of-00002.gguf' for i in (1, 2)]
# Holes stand for the weights, so the copies take little space on the disk.
heads = [open(p, 'rb').read(24 << 20) for p in (first, second)]; sizes = [os.path.getsize(p) for p in (first, second)]
def write(which, head, size):
    with open(names[which], 'wb') as f: f.write(head); f.truncate(max(size, 0))
def run():
    r = subprocess.run([program, '-m', names[0], '-p', 'x', '--backend', 'cpu', '--ram-gib', '1'], capture_output=True, timeout=120)
    return r.returncode, r.stderr.decode(errors='replace').strip().split('\n')[-1]
write(0, heads[0], sizes[0]); write(1, heads[1], sizes[1]); code, text = run()
print('whole headers, 1 GiB of RAM:', code, text[:120])
bad = 0; seen = {}
def check(name):
    global bad
    code, text = run(); key = text.split('(')[0][:70]; seen[key] = seen.get(key, 0) + 1
    if code != 1 or not text.startswith('rattlenode: '): bad += 1; print('FAILED', name, code, text[:200])
for cut in (0, 3, 4, 23, 24, 1000, 100000, len(heads[0]) // 2): write(0, heads[0][:cut], cut); check(f'cut at {cut}')
write(0, heads[0], sizes[0] - 4096); check('weights cut off')
for at, value in ((4, 2 ** 32 - 1), (8, 2 ** 63), (16, 2 ** 63), (24, 2 ** 63)):
    h = bytearray(heads[0]); h[at:at + 8] = struct.pack('<Q', value); write(0, h, sizes[0]); check(f'huge number at {at}')
write(0, heads[0], sizes[0]); write(1, heads[0], sizes[0]); check('the first file twice'); write(1, heads[1], sizes[1])
for i in range(count):
    h = bytearray(heads[0]); spot = random.choice((200, 5000, len(h)))
    for _ in range(random.choice((1, 3, 20))): h[random.randrange(spot)] = random.randrange(256)
    write(0, h, sizes[0]); check(f'random bytes {i}')
for n in names: os.remove(n)
print(seen); print('FAILED' if bad else f'{count + 14} damaged models: each ends with a message and no crash. Those that only differ in a text end at the 1 GiB limit'); sys.exit(bool(bad))

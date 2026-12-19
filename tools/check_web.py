#!/usr/bin/env python3
"""Checks the readers of JSON and HTTP: 60,000 random and damaged JSON texts against Python's reader, and a list of requests
that have to be taken or refused, each also cut at every place. Usage: check_web.py PROGRAM"""
import json, random, struct, subprocess, sys, tempfile
def run(kind, texts):
    with tempfile.NamedTemporaryFile() as f:
        for t in texts: f.write(struct.pack('<I', len(t)) + t)
        f.flush(); return subprocess.run([sys.argv[1], kind, f.name], check=True, capture_output=True).stdout.decode().split('\n')[:-1]
R = random.Random(5); bad = 0
def text(): return ''.join(R.choice(['a', 'Z', ' ', '"', '\\', '\n', '\t', '\x01', 'é', '日', '😀', '/', '\x7f']) for _ in range(R.randrange(8)))
def value(d=0):
    k = R.randrange(7 if d < 5 else 5)
    if k == 5: return [value(d + 1) for _ in range(R.randrange(4))]
    if k == 6: return {text(): value(d + 1) for _ in range(R.randrange(4))}
    return [None, True, False, R.choice([0, -0.0, 1, -17, 2.5e-8, 1e300, R.random(), R.getrandbits(70)]), text()][k]
texts = []
for _ in range(60000):
    t = bytearray(json.dumps(value(), ensure_ascii=R.random() < .5, indent=R.choice([None, 1])).encode())
    for _ in range(R.choice([0, 0, 1, 2])):
        i = R.randrange(len(t) + 1); R.choice([lambda: t.insert(i, R.choice(b'{}[],:"\\u0eE+-. dtn')), lambda: t.__delitem__(slice(i, i + R.randrange(3)))])()
    try: t.decode()
    except UnicodeDecodeError: continue
    texts.append(bytes(t))
texts += [b'[' * 64 + b']' * 64, b'[' * 65 + b']' * 65, b'[' * 100000, b'"\\ud83d\\ude00"', b'"\\ud83d"', b'"\\ude00x"', b'01', b'1.', b'-', b'', b' ', b'{"a":1,}', b'[1 2]', b'nullx']
def refuse(x): raise ValueError(x)
def same(a, b):  # numbers as they were written; half of a pair becomes U+FFFD
    if isinstance(a, dict): return isinstance(b, dict) and len(a) == len(b) and all(same(x, y) for x, y in zip(a.items(), b.items()))
    if isinstance(a, (list, tuple)): return type(a) == type(b) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, str): return isinstance(b, str) and ''.join('\ufffd' if 0xd800 <= ord(c) < 0xe000 else c for c in a) == b
    return type(a) == type(b) and a == b
def load(t): return json.loads(t, parse_constant=refuse, parse_float=lambda x: ('n', x), parse_int=lambda x: ('n', x))
taken = 0
for t, line in zip(texts, run('json', texts), strict=True):
    try: want = load(t.decode()); deep = False
    except RecursionError: want = None; deep = True
    except ValueError: want = None; deep = True
    if t.startswith(b'[' * 65): deep = True
    ok = line == 'refused' if deep else line != 'refused' and same(want, load(line))
    taken += not deep
    if not ok: bad += 1; print('JSON differs', t[:100], line[:100]) if bad < 10 else None
print(f'{len(texts)} JSON texts, {taken} of them valid, {bad} differ from Python')
G = b'GET /health?x=1 HTTP/1.1\r\nHost: localhost:8080\r\n\r\n'
P = b'POST /v1/messages HTTP/1.1\r\nhost: 127.0.0.1:8080\r\nContent-Length:  12 \r\nExpect: 100-Continue\r\n\r\n'
H = lambda h, p='8080': b'GET / HTTP/1.1\r\nHost: ' + h + b'\r\n\r\n'
cases = [(G, '"GET" "/health" host "localhost:8080" local true length 0 body 50 waits false'),
 (P, '"POST" "/v1/messages" host "127.0.0.1:8080" local true length 12 body %d waits true' % len(P))]
cases += [(H(h), f'"GET" "/" host "{h.decode()}" local {v} length 0 body {len(H(h))} waits false') for h, v in (
 (b'evil.example', 'false'), (b'localhost', 'true'), (b'LOCALHOST:8080', 'true'), (b'localhost:80', 'false'), (b'[::1]:8080', 'true'), (b'[::1]', 'true'), (b'localhost.evil:8080', 'false'),
 (b'127.0.0.1.evil', 'false'), (b'localhost:', 'false'), (b'localhost:8080:8080', 'false'), (b'a@localhost', 'false'), (b'localhost:99999999999999999999999', 'false'))]
line = b'GET / HTTP/1.1\r\n'
cases += [(t, s) for t, s in ((line + b'Content-Length: 1\r\nContent-Length: 1\r\n\r\n', '400'), (line + b'Content-Length: -1\r\n\r\n', '400'), (line + b'Content-Length: 99999999999999999999\r\n\r\n', '400'),
 (line + b'Content-Length: 1001\r\n\r\n', '413'), (line + b'Transfer-Encoding: chunked\r\n\r\n', '501'), (line + b'Host: a\r\nHost: b\r\n\r\n', '400'), (line + b'Host : a\r\n\r\n', '400'),
 (line + b' folded\r\n\r\n', '400'), (line + b'a\r\n\r\n', '400'), (line + b'a: b\x00\r\n\r\n', '400'), (b'GET / HTTP/2.0\r\n\r\n', '505'), (b'GET  / HTTP/1.1\r\n\r\n', '400'), (b'GET http://a/ HTTP/1.1\r\n\r\n', '400'),
 (b'GET /\r\n\r\n', '400'), (b'\r\n\r\n', '400'), (b'\x16\x03\x01' * 10, 'part'), (line + b'a: b\r\n' * 65 + b'\r\n', '431'), (b'a' * 16385, '431'), (line + b'a: ' + b'b' * 17000 + b'\r\n\r\n', '431'))]
wrong = 0
for (t, want), got in zip(cases, run('http', [t for t, _ in cases]), strict=True):
    if got != want: wrong += 1; print('HTTP differs', t[:80], got, 'instead of', want)
cuts = [t[:i] for t in (G, P) for i in range(len(t))]; early = [g for g in run('http', cuts) if g != 'part']
noise = [bytes(R.choice(G + P + b'\r\n: ') for _ in range(R.randrange(300))) for _ in range(20000)]; run('http', noise)
print(f'{len(cases)} requests, {wrong} differ; {len(cuts)} cut requests, {len(early)} not seen as unfinished; {len(noise)} random ones read without a crash')
sys.exit(bool(bad or wrong or early))

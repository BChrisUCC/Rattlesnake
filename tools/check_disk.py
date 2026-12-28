"""check_disk.py RATTLENODE MODEL.gguf NEW_FOLDER [OPTIONS]: chats saved with --cache-disk. A chat is known after a restart with
another context, and is answered as if everything was read again. The folder must not exist, and is deleted at the end."""
import json, os, shutil, signal, subprocess, sys, threading, time, urllib.request
program, model, folder, more = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
if os.path.exists(folder): sys.exit(f'{folder} exists')
PORT = 8094; bad = 0; server = None; chances = []
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok  ' if ok else 'BAD ', name, seen, flush=True)
def get(path): return urllib.request.urlopen(f'http://127.0.0.1:{PORT}{path}', timeout=10).read().decode()
def start(context):
    global server
    server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), '--ctx-size', str(context), '--cache-disk', folder] + more, stderr=open('logs/check_disk.err', 'a'))
    while True:
        try: get('/health'); return
        except OSError:
            if server.poll() is not None: sys.exit('the server ended')
            time.sleep(0.5)
def stop(): server.send_signal(signal.SIGTERM); server.wait(60)
def ask(messages, most=80, **other):
    body = dict(messages=messages, temperature=0, max_tokens=most, thinking_token_budget=16, logprobs=True, thinking_logprobs=True, top_logprobs=2, **other); start = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600).read())
    m = r['choices'][0]['message']; chances[:] = [(own['token'], [(near['token'], near['logprob']) for near in own['top_logprobs']]) for own in (r['choices'][0].get('logprobs') or {}).get('content') or []]
    return (m.get('reasoning_content') or '') + (m['content'] or ''), r['usage']['prompt_tokens'], r['usage']['prompt_tokens_details']['cached_tokens'], time.time() - start
files = lambda: sorted(os.listdir(folder)) if os.path.isdir(folder) else []
size = lambda: sum(os.path.getsize(f'{folder}/{f}') for f in files() if os.path.exists(f'{folder}/{f}'))
text = open('docs/GUIDE.md').read()[:16000] + open('SECURITY.md').read()
first = [dict(role='user', content=text + '\n\nWhich folder modes does this text name for chats on the disk?')]
try:
    start(32768)
    a, tokens, known, took = ask(first)
    check('first answer', known == 0, f'{tokens} tokens, {took:.2f} s: {a[:80]!r}')
    then = first + [dict(role='assistant', content=a), dict(role='user', content='And what does it say about Deleted files?')]
    end = time.time() + 60
    while time.time() < end and size() < 50 << 20: time.sleep(0.05)
    _, _, _, took = ask([dict(role='user', content='Say hello.')], most=8)
    check('a request while a chat is written', took < 5, f'{took:.2f} s')
    last = -1
    while last != size(): last = size(); time.sleep(3)
    check('files', last > 50 << 20, f'{files()}, {last >> 20} MiB, modes {oct(os.stat(folder).st_mode & 0o777)} {sorted({oct(os.stat(f"{folder}/{f}").st_mode & 0o777) for f in files()})}')
    print([l for l in get('/metrics').split('\n') if 'disk' in l and l[:1] != '#'])
    stop(); start(16384)
    b, tokens, known, took = ask(then)
    check('known after a restart', known > 1024, f'{known} of {tokens} tokens, {took:.2f} s')
    ours = chances[:]
    c, tokens, known, took = ask(then, cache_prompt=False)
    # Other experts can be on the cards, which changes the last bits of the scores. So the answers may part, but only where two tokens are as good.
    apart = next((i for i, (x, y) in enumerate(zip(ours, chances)) if x[0] != y[0]), None)
    tie = apart is not None and all({name for name, _ in own[apart][1]} == {ours[apart][0], chances[apart][0]} and own[apart][1][0][1] - own[apart][1][1][1] < 0.05 for own in (ours, chances))
    off = max((abs(x[1][0][1] - y[1][0][1]) for x, y in zip(ours[:apart], chances[:apart])), default=0)
    check('the same answer as without', (b == c or tie) and len(ours) > 20 and off < 0.05 and known == 0, f'{took:.2f} s without, scores off by {off:.4f}: {b[:80]!r}' + (f', and a tie after {apart} tokens: {ours[apart]}, {chances[apart]}' if apart is not None else ''))
    stop()
finally:
    if server and server.poll() is None: server.kill(); server.wait()
    shutil.rmtree(folder, ignore_errors=True)
print('all fine' if not bad else f'{bad} bad'); sys.exit(bad > 0)

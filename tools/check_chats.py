#!/usr/bin/env python3
"""check_chats.py RATTLENODE MODEL.gguf NEW_FOLDER [OPTIONS]: chats that clients save under a name, load, list and delete, also after a restart, the cache
of each client (cache_salt), emptying it, and a prompt kept in a file by the terminal. The folder must not exist, and is deleted at the end."""
import http.client, json, os, shutil, signal, subprocess, sys, threading, time
program, model, folder, more = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
if os.path.exists(folder): sys.exit(f'{folder} exists')
PORT = 8102; bad = 0; server = None; begun = time.time()
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def ask(path, body=None, method=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=120); c.request(method or ('GET' if body is None else 'POST'), path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse()
    return r.status, json.loads(r.read())
def start():
    global server
    log = []; server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), '--save-chats', folder] + more, stderr=subprocess.PIPE, text=True)
    threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), args=(), daemon=True).start()
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
        time.sleep(.2)
def stop(): server.send_signal(signal.SIGTERM); return server.wait(60)
def chat(messages, **more):
    s, a = ask('/v1/chat/completions', dict(dict(messages=messages, temperature=0, max_tokens=60, thinking_token_budget=16), **more)); return a['choices'][0]['message'], a['usage']['prompt_tokens_details']['cached_tokens'], a['usage']['prompt_tokens']
def slot(action, **body): return ask('/slots/0?action=' + action, body)
def user(text): return dict(role='user', content=text)
os.makedirs(os.path.dirname(os.path.abspath(folder)), exist_ok=True)
try:
    start()
    facts = 'Remember this list. ' + ' '.join(f'Box {k} holds {k * 37 % 101} nails.' for k in range(150)); first = [user(facts + ' Say OK.')]
    a, _, size = chat(first); s, saved = slot('save', filename='boxes'); check(f'saved {saved.get("n_saved")} tokens in {saved.get("n_written", 0) / 1e6:.0f} MB', s == 200 and saved['n_saved'] >= size and saved['n_written'] == os.path.getsize(folder + '/boxes.chat') and os.stat(folder + '/boxes.chat').st_mode & 0o77 == 0, saved)
    then = first + [a, user('How many nails are in box 7? Only the number.')]; b, known, _ = chat(then); check(f'the chat goes on, {known} tokens known', known >= size - 8 and '57' in b['content'], (b, known))
    s, l = ask('/chats'); check('the list', s == 200 and [(e['name'], e['tokens'], e['usable']) for e in l['data']] == [('boxes', saved['n_saved'], True)] and abs(l['data'][0]['saved_at'] - time.time()) < 60, l)
    s, e = slot('erase'); c, known, _ = chat(then); check('emptied: the same answer with everything read again', s == 200 and e['n_erased'] > size and known < 8 and c == b, (e, known, c))
    slot('erase'); s, r = slot('restore', filename='boxes'); c, known, _ = chat(then); check(f'loaded in {r.get("timings", {}).get("restore_ms", 0):.0f} ms, {known} known', s == 200 and r['n_restored'] == saved['n_saved'] and known >= size - 8 and c == b, (r, known, c))
    for name, want in {'../x': 400, '.x': 400, '': 400, 'a/b': 400, 'x' * 129: 400, 'none': 404}.items(): s, r = slot('restore', filename=name); check(f'refuses {name[:9]!r}', s == want and 'error' in r, (s, r))
    for path, body, want in (('/slots/0?action=save', {}, 400), ('/slots/0?action=burn', {}, 400), ('/slots/0', {}, 400), ('/slots/0?action=save', dict(filename='x', other=1), 400)): s, r = ask(path, body); check(f'refuses {path} {body}', s == want, (s, r))
    s, r = ask('/chats/none', method='DELETE'); check('nothing to delete', s == 404, r)
    # A text that is given, and not the last one.
    chat([user('Something else.')]); s, r = slot('save', filename='given', messages=first); check('a text that the request names', s == 200 and size - 8 <= r['n_saved'] <= size, (r, size))
    # Each client its own.
    mine = [user('A secret story: ' + facts[:2500])]; chat(mine, cache_salt='anna'); _, known, _ = chat(mine, cache_salt='anna'); _, other, _ = chat(mine, cache_salt='bert'); _, none, _ = chat(mine); check(f'texts of another client are not known: {known}, {other}, {none}', known > 500 and other < 8 and none < 8)
    chat(mine, cache_salt='anna'); s, r = slot('save', filename='annas', cache_salt='anna'); names = lambda q='': [e['name'] for e in ask('/chats' + q)[1]['data']]
    check('nor their saved chats', s == 200 and names() == ['boxes', 'given'] and names('?cache_salt=anna') == ['annas'] and slot('restore', filename='annas')[0] == 404 and ask('/chats/annas', method='DELETE')[0] == 404 and slot('save', filename='annas')[0] == 400 and slot('restore', filename='annas', cache_salt='anna')[0] == 200, r)
    s, r = ask('/v1/messages', dict(model='x', max_tokens=5, system=[dict(type='text', text='Be brief.', cache_control=dict(type='ephemeral', ttl='1h'))], messages=[user('Hi')])); check('cache_control', s == 200, r)
    for wrong in (dict(cache_salt=''), dict(cache_salt=5), dict(cache_control=dict(type='forever')), dict(cache_control=dict(type='ephemeral', ttl='2d')), dict(prompt_cache_retention='1y')): s, r = ask('/v1/chat/completions', dict(messages=[user('Hi')], max_tokens=1, **wrong)); check(f'refuses {wrong}', s == 400, r)
    s, r = ask('/reset_prefix_cache', {}); check("vLLM's address for emptying", s == 200, r)
    check('a clean end', stop() == 0); start()
    s, r = slot('restore', filename='boxes'); c, known, _ = chat(then); check(f'after a restart: the same answer, {known} known', s == 200 and known >= size - 8 and c == b, (r, known, c))
    s, r = ask('/chats/boxes', method='DELETE'); check('deleted', s == 200 and names() == ['given'] and not os.path.exists(folder + '/boxes.chat'), r)
    path = folder + '/given.chat'; own = bytearray(open(path, 'rb').read()); own[len(own) // 2] ^= 1; open(path, 'wb').write(own); s, r = slot('restore', filename='given'); check('a damaged file is refused', s == 400, r)
    # Ending while an answer is written: it is finished first.
    got = []; t = threading.Thread(target=lambda: got.append(ask('/v1/completions', dict(prompt='Once upon a time', max_tokens=150, ignore_eos=True, temperature=0)))); t.start(); time.sleep(.6)
    code = stop(); t.join(); check('a running answer is finished before the end', code == 0 and got and got[0][0] == 200 and got[0][1]['usage']['completion_tokens'] == 150, (code, got))
    # The terminal.
    file = folder + '/prompt.cache'; run = lambda text: subprocess.run([program, '-m', model, '-p', text, '-n', '40', '--temp', '0', '--prompt-cache', file] + more, capture_output=True, text=True)
    x = run(facts + ' How many nails are in box 7?'); y = run(facts + ' How many nails are in box 7?'); known = [line for line in y.stderr.splitlines() if 'known' in line or 'cache' in line][-1:]
    check(f'--prompt-cache: the same answer, {known}', x.returncode == y.returncode == 0 and x.stdout == y.stdout and os.path.getsize(file) > 1e6, (x.stdout[-200:], y.stdout[-200:], y.stderr[-600:]))
finally:
    if server and server.poll() is None: server.kill(); server.wait()
    shutil.rmtree(folder, ignore_errors=True)
print(f'{time.time() - begun:.0f} s in all'); print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

#!/usr/bin/env python3
"""check_models.py RATTLENODE QWEN4.gguf MUSE_GLIMMER.gguf [CHANGES]: one server for two models. Each writes the same text after every change as at first,
the memory of the computer and of the cards comes back, nothing goes to swap, and Ollama's form works through it."""
import http.client, json, os, signal, subprocess, sys, tempfile, threading, time
program, qwen, muse = sys.argv[1:4]; changes = int(sys.argv[4]) if len(sys.argv) > 4 else 10
PORT = 8103; bad = 0; begun = time.time()
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def raw(path, body=None, method=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300); c.request(method or ('GET' if body is None else 'POST'), path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse()
    return r.status, r.read()
def ask(path, body=None, method=None): s, b = raw(path, body, method); return s, json.loads(b)
def memory():
    m = dict(line.split(':') for line in open('/proc/meminfo')); n = lambda k: int(m[k].split()[0]) / 1024
    cards = [int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()]
    return n('MemAvailable'), n('SwapTotal') - n('SwapFree'), cards
def swapped():
    "Bytes of the server and of the model's program that went to swap. Other programs' don't count, since they aren't the engine's."
    own = [str(server.pid)] + subprocess.run(['pgrep', '-P', str(server.pid)], capture_output=True, text=True).stdout.split(); total = 0
    for pid in own:
        try: total += sum(int(line.split()[1]) for line in open(f'/proc/{pid}/status') if line.startswith('VmSwap'))
        except OSError: pass
    return total
def programs(): return subprocess.run(['pgrep', '-c', '-P', str(server.pid)], capture_output=True, text=True).stdout.strip()
def loaded(): return [m['id'] for m in ask('/models')[1]['data'] if m['status']['value'] == 'loaded']
def wait(want, limit=120):
    end = time.time() + limit
    while time.time() < end:
        if want(): return True
        time.sleep(.2)
    return False
with tempfile.TemporaryDirectory() as folder:
    open(folder + '/models.ini', 'w').write(f'ctx-size = 8192\nbatch-size = 512\nno-warmup = true\n[qwen]\nmodel = {qwen}\nalias = first\n[muse]\nmodel = {muse}\n[brief]\nbase = qwen\nmax_tokens = 5\nenable_thinking = false\n')
    before = memory(); log = []
    server = subprocess.Popen([program, '--models', folder + '/models.ini', '--port', str(PORT)], stderr=subprocess.PIPE, text=True)
    try:
        threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
        check('starts', wait(lambda: any('listening' in line for line in log), 10), log); check('no model yet', loaded() == [] and programs() == '0')
        chat = lambda model, **more: ask('/v1/chat/completions', dict(dict(model=model, messages=[dict(role='user', content='Name three rivers of Europe.')], temperature=0, max_tokens=40), **more))
        first, times = {}, []
        for turn in range(changes):
            name = ['qwen', 'muse'][turn % 2]; start = time.time(); s, a = chat(name); times.append(time.time() - start)
            if s != 200: check(f'change {turn + 1}', False, (s, a, log[-5:])); break
            text = a['choices'][0]['message']; now = memory()
            check(f'change {turn + 1} to {name}: {times[-1]:.1f} s with the answer, {swapped()} KiB of it in swap, whole computer {now[1] - before[1]:+.0f} MB', text == first.setdefault(name, text) and loaded()[:1] == [name] and programs() == '1' and swapped() == 0, (text, first[name], loaded(), programs()))
        s, a = chat('brief', max_tokens=None); check('a set of settings', s == 200 and a['usage']['completion_tokens'] <= 5 and a['model'] in ('qwen', 'brief'), a); s, a = chat('first'); check('another name', s == 200 and a['choices'][0]['message'] == first['qwen'], a)
        s, a = chat('other'); check('refuses an unknown one', s == 404 and 'muse' in a['error']['message'], a)
        # Ollama's form.
        s, a = ask('/api/tags'); check('Ollama: the list', s == 200 and [m['name'] for m in a['models']] == ['qwen', 'first', 'muse', 'brief'], a); check('Ollama: the loaded one', [m['name'] for m in ask('/api/ps')[1]['models']] == ['qwen', 'first', 'brief'] and 'version' in ask('/api/version')[1], ask('/api/ps'))
        question = [dict(role='user', content='Name three rivers of Europe.')]; options = dict(temperature=0, num_predict=40)
        s, b = raw('/api/chat', dict(model='qwen:latest', messages=question, options=options)); lines = [json.loads(line) for line in b.decode().splitlines()]; end = lines[-1]
        joined = [''.join(line['message'].get(k, '') for line in lines) for k in ('thinking', 'content')]
        check(f'Ollama: a stream of {len(lines)} lines', s == 200 and end['done'] and end['done_reason'] == 'length' and end['eval_count'] == 40 and end['eval_duration'] > 0 and not any(line['done'] for line in lines[:-1]) and joined == [first['qwen'].get('reasoning_content') or '', first['qwen']['content'] or ''], (s, b[-600:], joined, first['qwen']))
        s, a = ask('/api/chat', dict(model='qwen', messages=question, options=options, stream=False)); check('Ollama: a whole answer', s == 200 and [a['message'].get('thinking', ''), a['message']['content']] == joined and a['done'], a)
        s, a = ask('/api/chat', dict(model='qwen', messages=question, think=False, stream=False, format=dict(type='object', properties=dict(rivers=dict(type='array', items=dict(type='string'), minItems=3, maxItems=3)), required=['rivers'], additionalProperties=False), options=dict(temperature=0)))
        try: rivers = json.loads(a['message']['content'])['rivers']
        except Exception: rivers = None
        check(f'Ollama: a schema and no thoughts: {rivers}', s == 200 and rivers and len(rivers) == 3 and 'thinking' not in a['message'] and a['done_reason'] == 'stop', a)
        tools = [dict(type='function', function=dict(name='weather', description='The weather in a city', parameters=dict(type='object', properties=dict(city=dict(type='string')), required=['city'])))]
        asks = [dict(role='user', content='What is the weather in Rome? Use the tool.')]; s, b = raw('/api/chat', dict(model='qwen', messages=asks, tools=tools, options=dict(temperature=0, num_predict=400))); lines = [json.loads(line) for line in b.decode().splitlines()]; calls = [c for line in lines for c in line['message'].get('tool_calls', [])]
        check(f'Ollama: a call: {calls}', s == 200 and calls == [dict(function=dict(name='weather', arguments=dict(city='Rome')))], b[-900:])
        s, a = ask('/api/chat', dict(model='qwen', messages=asks + [dict(role='assistant', content='', tool_calls=calls), dict(role='tool', content='17 degrees and rain', tool_name='weather')], tools=tools, stream=False, options=dict(temperature=0, num_predict=400))); check('Ollama: and its result', s == 200 and '17' in a['message']['content'], a)
        s, a = ask('/api/generate', dict(model='qwen', prompt='The capital of France is', raw=True, stream=False, options=dict(temperature=0, num_predict=8))); check('Ollama: raw text', s == 200 and 'Paris' in a['response'], a)
        s, a = ask('/api/generate', dict(model='qwen', prompt='The capital of France?', system='Answer with one word.', think=False, stream=False, options=dict(temperature=0))); check('Ollama: a prompt', s == 200 and 'Paris' in a['response'] and a['done_reason'] == 'stop', a)
        for path, body, want in (('/api/chat', dict(model='x', messages=question), 404), ('/api/chat', dict(model='qwen', messages=question, options=dict(num_ctx=999999)), 400), ('/api/chat', dict(model='qwen', messages=question, options=dict(warmth=1)), 400), ('/api/chat', dict(model='qwen', messages=question, flavour=1), 400), ('/api/pull', dict(model='qwen'), 501)):
            s, a = ask(path, body); check(f'Ollama: refuses {str(body)[-40:]}', s == want and isinstance(a['error'], str), (s, a))
        s, a = ask('/api/show', dict(model='qwen')); check('Ollama: facts', s == 200 and 'tools' in a['capabilities'], a)
        s, a = ask('/api/generate', dict(model='qwen', keep_alive=0)); check('Ollama: unloads', s == 200 and a['done_reason'] == 'unload' and wait(lambda: programs() == '0', 30), a)
        # The model's program is gone, and all its RAM with it. Other programs change what is free, so the server's own is what counts.
        time.sleep(1); after = memory(); own = sum(int(line.split()[1]) for line in open(f'/proc/{server.pid}/status') if line.startswith('VmRSS')) / 1024
        check(f'the memory is back: the server has {own:.0f} MB, cards {[b - a for a, b in zip(before[2], after[2])]} MB more', programs() == '0' and own < 100 and all(b <= a + 40 for a, b in zip(before[2], after[2])), (before, after, own))
        server.send_signal(signal.SIGTERM); check('ends', server.wait(60) == 0)
        print(f'changes took {", ".join(f"{t:.1f}" for t in times)} s')
    finally:
        if server.poll() is None: server.kill(); server.wait()
print(f'{time.time() - begun:.0f} s in all'); print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

#!/usr/bin/env python3
"""Starts the server and checks its answers in both forms, its refusals, and that a client that leaves stops its answer.
Usage: check_server.py PROGRAM MODEL [more options for the program]"""
import http.client, json, socket, subprocess, sys, threading, time
PORT = 18080; bad = 0
server = subprocess.Popen([sys.argv[1], '-m', sys.argv[2], '--serve', '--port', str(PORT), '--allow-origin', 'tauri://localhost', *sys.argv[3:]], stderr=subprocess.PIPE, text=True)
log = []
def follow():
    for line in server.stderr: log.append(line.rstrip())
threading.Thread(target=follow, daemon=True).start()
while not any('listening' in l for l in log):
    if server.poll() is not None: sys.exit('the server ended:\n' + '\n'.join(log))
    time.sleep(.2)
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:300], flush=True)
def ask(path, body=None, method=None, **headers):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    c.request(method or ('GET' if data is None else 'POST'), path, data, {'Content-Type': 'application/json', **{k.replace('_', '-'): v for k, v in headers.items()}})
    r = c.getresponse(); text = r.read().decode(); c.close(); return r.status, text
def raw(data, wait=5):
    s = socket.create_connection(('127.0.0.1', PORT)); s.settimeout(wait); s.sendall(data); out = b''
    try:
        while part := s.recv(65536): out += part
    except (TimeoutError, ConnectionResetError): pass
    s.close(); return out
try:
    check('health', ask('/health') == (200, '{"status":"ok"}'))
    s, t = ask('/v1/models'); name = json.loads(t)['data'][0]['id']; entry = json.loads(t)['data'][0]; check('models: ' + name, s == 200 and entry['max_model_len'] == entry['context_length'] == entry['meta']['n_ctx'] >= 128, t); always = 'Nemo' in name or 'Muse' in name   # models that can't stop thinking
    question = [{'role': 'user', 'content': 'What is the capital of Italy? Answer with one word.'}]; small = dict(temperature=0, max_tokens=400)
    s, t = ask('/v1/chat/completions', dict(model='x', messages=question, **small)); a = json.loads(t); m = a['choices'][0]['message']
    check('chat', s == 200 and 'Rome' in m['content'] and a['choices'][0]['finish_reason'] == 'stop' and m.get('reasoning_content') and a['usage']['total_tokens'] == a['usage']['prompt_tokens'] + a['usage']['completion_tokens'], t)
    s, t = ask('/v1/chat/completions', dict(messages=question, stream=True, stream_options={'include_usage': True}, **small)); events = [e[6:] for e in t.split('\n\n') if e]
    chunks = [json.loads(e) for e in events[:-1]]; join = lambda k: ''.join(c['choices'][0]['delta'].get(k) or '' for c in chunks if c['choices'])
    check('chat stream gives the same text', events[-1] == '[DONE]' and join('content') == m['content'] and join('reasoning_content') == m['reasoning_content'] and all(chunks[-1]['usage'][k] == a['usage'][k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')), t)
    k = a['timings']; check('the numbers of an answer', k['waited_ms'] >= 0 and 0 < k['thought_n'] < k['predicted_n'] and 0 < k['thought_ms'] <= k['predicted_ms'] and k['context_n'] == entry['context_length'] and k['cache_n'] + k['prompt_n'] == a['usage']['prompt_tokens'], k)
    s, t = ask('/v1/messages', dict(messages=question, **small)); b = json.loads(t)
    check('messages', s == 200 and [x['type'] for x in b['content']] == ['thinking', 'text'] and b['content'][1]['text'] == m['content'] and b['content'][0]['thinking'] == m['reasoning_content'] and b['stop_reason'] == 'end_turn', t)
    s, t = ask('/v1/messages', dict(messages=question, stream=True, **small)); ev = [(e.split('\n')[0][7:], json.loads(e.split('\n')[1][6:])) for e in t.split('\n\n') if e]; kinds = [k for k, _ in ev if k != 'content_block_delta']
    check('messages stream', kinds == ['message_start', 'content_block_start', 'content_block_stop', 'content_block_start', 'content_block_stop', 'message_delta', 'message_stop'] and all(k == d['type'] for k, d in ev)
          and ''.join(d['delta'].get('text', '') for k, d in ev if k == 'content_block_delta') == m['content'] and ev[-2][1]['usage']['output_tokens'] == b['usage']['output_tokens'], t)
    s, t = ask('/v1/completions', dict(prompt='One, two, three, four, five, six,', temperature=0, max_tokens=12)); c = json.loads(t)['choices'][0]; check('completion: ' + c['text'], 'seven' in c['text'] and c['finish_reason'] == 'length', t)
    s, t = ask('/v1/completions', dict(prompt='One, two, three, four, five, six,', temperature=0, max_tokens=40, stop=['nine', 'ten'])); c = json.loads(t)['choices'][0]; check('stop string', c['text'] == ' seven, eight, ' and c['finish_reason'] == 'stop', t)
    s, t = ask('/v1/messages', dict(messages=question, temperature=0, max_tokens=3)); check('cut off', json.loads(t)['stop_reason'] == 'max_tokens' and json.loads(t)['usage']['output_tokens'] == 3, t)
    one, two = (ask('/v1/completions', dict(prompt='Once upon a time', seed=7, max_tokens=24))[1] for _ in range(2)); check('a seed gives the same text', json.loads(one)['choices'] == json.loads(two)['choices'])
    s, t = ask('/v1/messages', dict(messages=question, thinking={'type': 'disabled'}, **small)); check('thinking turned off', s == 400 if always else [x['type'] for x in json.loads(t)['content']] == ['text'], t)
    s, t = ask('/v1/chat/completions', dict(messages=question, chat_template_kwargs={'enable_thinking': False}, **small)); k = json.loads(t)['choices'][0]['message']; check("the template's switch for thinking", s == 200 and 'Rome' in k['content'] and bool(k.get('reasoning_content')) == always, t)
    s, t = ask('/v1/chat/completions', dict(messages=question, chat_template_kwargs={'enable_thinking': True}, **small)); check('the same switch turned on', s == 200 and json.loads(t)['choices'][0]['message'] == m, t)
    count = dict(prompt='One, two, three, four, five, six,', temperature=0, max_tokens=24); penalty = [json.loads(ask('/v1/completions', {**count, **more})[1])['choices'][0]['text'] for more in ({}, {'repetition_penalty': 1.8}, {'repeat_penalty': 1.8})]; check('both names of the repeat penalty', penalty[1] == penalty[2] != penalty[0], penalty)
    # What is known of earlier texts: the same prompt, a next turn, another chat in between, and an edited turn.
    story = [{'role': 'user', 'content': ' '.join(f'Item {i} costs {i * 37 % 101} coins.' for i in range(120)) + ' What does item 7 cost? Answer briefly.'}]
    brief = {**small, 'reasoning_effort': 'low', 'max_tokens': 1200} if 'Muse' in name else small   # it lists every item in its thoughts otherwise
    def talk(messages, **more):
        a = json.loads(ask('/v1/chat/completions', dict(messages=messages, **brief, **more))[1]); return a['choices'][0]['message'], a['usage']['prompt_tokens'], a['usage']['prompt_tokens_details']['cached_tokens']
    fresh, size, known = talk(story, cache_prompt=False); check('a prompt read without the memory', known == 0 and '57' in fresh['content'], (known, fresh))
    first, size, known = talk(story); check(f'the same prompt is known: {known} of {size} tokens', known == size and first == fresh, (known, size, first, fresh))
    turn = story + [{'role': 'assistant', 'content': first['content']}, {'role': 'user', 'content': 'And item 8?'}]
    second, longer, known = talk(turn); check(f'a next turn: {known} of {longer} tokens known', size - 8 <= known < longer and '94' in second['content'], (known, size, longer, second))
    other = talk([{'role': 'user', 'content': 'Give this chat a title: ' + story[0]['content']}])
    again, longer, known = talk(turn); check(f'another chat in between: {known} of {longer} tokens known', known == longer and '94' in again['content'], (known, longer, again))
    edited, longer, known = talk(turn[:2] + [{'role': 'user', 'content': 'And item 9?'}]); check(f'an edited turn: {known} of {longer} tokens known', size - 8 <= known < longer and '30' in edited['content'], (known, size, edited))
    s, t = ask('/v1/messages', dict(messages=story, **brief)); u = json.loads(t)['usage']; check('counts in the other form', u['cache_read_input_tokens'] == size and u['input_tokens'] == 0, u)
    text = ask('/v1/completions', dict(prompt='😀😀😀😀😀😀', temperature=0, max_tokens=20, stream=True))[1]; check('characters stay whole in a stream', '\ufffd' not in text, text)
    for what, body, status in [('no JSON', b'{', 400), ('no messages', {}, 400), ('deep JSON', b'[' * 100000, 400), ('not UTF-8', b'{"messages":"\xff"}', 400), ('image', dict(messages=[{'role': 'user', 'content': [{'type': 'image_url'}]}]), 400), ('tools', dict(messages=question, tools=[{}]), 400),
                               ('temperature', dict(messages=question, temperature=9), 400), ('too long', dict(messages=[{'role': 'user', 'content': 'a b ' * (entry['max_model_len'] * 5 // 8)}]), 400), ('n', dict(messages=question, n=100), 400), ('wrong template values', dict(messages=question, chat_template_kwargs=[1]), 400), ('a switch that is no truth', dict(messages=question, chat_template_kwargs={'enable_thinking': 'no'}), 400)]:
        s, t = ask('/v1/chat/completions', body); check('refuses ' + what, s == status and 'error' in json.loads(t), (s, t))
    check('refuses another Host', ask('/health', Host='evil.example')[0] == 403 and ask('/health', Host='evil.example:%d' % PORT)[0] == 403)
    check('refuses a web page', ask('/v1/chat/completions', dict(messages=question), Origin='https://evil.example')[0] == 403 and ask('/v1/chat/completions', dict(messages=question), Content_Type='text/plain')[0] == 415)
    # An answer that is continued, as Unsloth Studio and Open WebUI ask for it, and the contradictions.
    begun = question + [{'role': 'assistant', 'content': 'The capital of Italy is'}]; both = dict(continue_final_message=True, add_generation_prompt=False)
    s, t = ask('/v1/chat/completions', dict(messages=begun, **both, **small)); k = json.loads(t); check('continues an answer', s == 200 and 'Rome' in k['choices'][0]['message']['content'] and not k['choices'][0]['message']['content'].startswith('The capital') and not k['choices'][0]['message'].get('reasoning_content'), t)
    check('the same without the two fields', json.loads(ask('/v1/chat/completions', dict(messages=begun, **small))[1])['choices'][0]['message'] == k['choices'][0]['message'])
    for what, body in [('to continue a question', dict(messages=question, **both)), ('to continue and to begin', dict(messages=begun, continue_final_message=True, add_generation_prompt=True)), ('neither to continue nor to begin', dict(messages=begun, add_generation_prompt=False))]:
        s, t = ask('/v1/chat/completions', body); check('refuses ' + what, s == 400 and 'continue_final_message' in t, (s, t))
    s, t = ask('/props'); own = json.loads(t); caps = own['chat_template_caps']
    check('the template and the abilities', s == 200 and len(own['chat_template']) > 100 and all(caps['supports_' + k] for k in ('tools', 'tool_calls', 'parallel_tool_calls', 'system_role', 'reasoning_effort')) and len(caps['reasoning_effort_levels']) > 1 and ('none' in caps['reasoning_effort_rejected']) == always, caps)
    for level in caps['reasoning_effort_levels'] + caps['reasoning_effort_rejected']:
        s, t = ask('/apply-template', dict(messages=question, reasoning_effort=level)); check(f'the level {level}', s == (400 if level in caps['reasoning_effort_rejected'] else 200), t)
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300); c.request('POST', '/v1/completions', json.dumps(dict(prompt='One, two,', max_tokens=2, stream=True)), {'Content-Type': 'application/json', 'Origin': 'tauri://localhost'}); r = c.getresponse()
    check('a stream for an allowed origin', r.status == 200 and r.getheader('Access-Control-Allow-Origin') == 'tauri://localhost' and r.read().endswith(b'[DONE]\n\n'), r.getheaders()); c.close()
    check('refuses other origins', all(ask('/v1/models', Origin=own)[0] == 403 for own in ('null', 'tauri://localhost/', 'https://localhost')) and ask('/v1/models', Origin='tauri://localhost', Host='evil.example')[0] == 403)
    check('wrong path and method', ask('/nothing')[0] == 404 and ask('/v1/chat/completions')[0] == 405 and ask('/health', b'')[0] == 405)
    H = b'Host: localhost:%d\r\n' % PORT
    check('refuses long heads', raw(b'GET / HTTP/1.1\r\n' + H + b'a: ' + b'b' * 20000 + b'\r\n\r\n').startswith(b'HTTP/1.1 431')); check('refuses a long body', raw(b'POST /v1/messages HTTP/1.1\r\n' + H + b'Content-Length: 99999999\r\n\r\n').startswith(b'HTTP/1.1 413'))
    check('refuses two lengths', raw(b'POST / HTTP/1.1\r\n' + H + b'Content-Length: 1\r\nContent-Length: 2\r\n\r\n').startswith(b'HTTP/1.1 400')); check('refuses no Host', raw(b'GET /health HTTP/1.1\r\n\r\n').startswith(b'HTTP/1.1 403'))
    idle = [socket.create_connection(('127.0.0.1', PORT)) for _ in range(40)]; time.sleep(.5); check('refuses the 33rd connection', sum(1 for x in idle if (x.setblocking(False), True)[1] and (lambda: (lambda d: b' 503 ' in d)(x.recv(999)) if __import__('select').select([x], [], [], 0)[0] else False)()) == 8); [x.close() for x in idle]; time.sleep(.5)
    s1 = socket.create_connection(('127.0.0.1', PORT)); body = json.dumps(dict(prompt='Write a very long story.', max_tokens=3000, stream=True, temperature=0)).encode()
    s1.sendall(b'POST /v1/completions HTTP/1.1\r\n' + H + b'Content-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(body) + body); s1.recv(4096); check('health while it writes', ask('/health')[0] == 200); s1.close(); start = time.time()
    check('serves on after a client left', ask('/v1/completions', dict(prompt='Hello', max_tokens=2))[0] == 200 and time.time() - start < 15, time.time() - start)
    results = []; threads = [threading.Thread(target=lambda: results.append(ask('/v1/chat/completions', dict(messages=question, **small))[1])) for _ in range(4)]; [t.start() for t in threads]; [t.join() for t in threads]
    check('four at once', [json.loads(r)['choices'][0]['message'] for r in results] == [m] * 4, results)
    s, t = ask('/metrics'); values = {l.rsplit(' ', 1)[0]: float(l.rsplit(' ', 1)[1]) for l in t.split('\n') if l and l[0] != '#'}; check('metrics', values['rattlenode_swap_delta_bytes'] == 0 and values['rattlenode_generated_tokens_total'] > 0, t)
    print('\n'.join(l for l in t.split('\n') if l and l[0] != '#'))
finally: server.terminate(); server.wait()
print('FAILED' if bad else 'all checks pass'); sys.exit(bool(bad))

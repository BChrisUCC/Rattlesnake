"""check_features.py PROGRAM MODEL [OPTIONS]: starts the server and checks docs/FEATURES.md on it: what is supported works, and what isn't is
refused. Long prompts are used to leave in the middle, so the context has to have room for 12,000 tokens.
ITEMS=250 makes them shorter, for a model that reads slowly."""
import http.client, json, os, re, socket, subprocess, sys, threading, time
PORT = 8097; bad = 0; log = []
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[:600]}'), flush=True)
def ask(path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600)
    c.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse(); return r.status, r.read().decode()
def begin(path, body):
    s = socket.create_connection(('127.0.0.1', PORT)); s.settimeout(600); b = json.dumps(body).encode()
    s.sendall(b'POST %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % (path.encode(), PORT, len(b)) + b); return s
def number(name): return float(re.search(rf'^rattlenode_{name} (\S+)', ask('/metrics')[1], re.M)[1])
def text(seed, items): return ' '.join(f'Item {k} of list {seed} weighs {k * 7 % 90} grams.' for k in range(items))
def quick(limit):
    "How long a tiny request takes, and so how soon the model is free."
    t = time.time(); s, _ = ask('/v1/completions', dict(prompt='Hello', max_tokens=1, temperature=0)); t = time.time() - t
    return s == 200 and t < limit, round(t, 2)
server = subprocess.Popen(sys.argv[1:2] + ['-m', sys.argv[2], '--serve', '--port', str(PORT)] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    for _ in range(600):
        try: ask('/health'); break
        except OSError: time.sleep(.5)
    quick(600)
    long = int(os.environ.get('ITEMS', 700)); user = lambda t: [{'role': 'user', 'content': t}]
    # How long the whole prompt takes, and what a stream sends meanwhile.
    s = begin('/v1/chat/completions', dict(messages=user(text(1, long)), max_tokens=1, temperature=0, stream=True)); t = time.time(); head = s.recv(4096); first = time.time() - t
    rest = b''
    while part := s.recv(65536): rest += part
    whole = time.time() - t; s.close()
    check(f'a stream opens after {first:.2f} s, and its answer ends after {whole:.1f} s', head.startswith(b'HTTP/1.1 200') and first < 1 and b'data: ' in rest and rest.rstrip().endswith(b'data: [DONE]'), (head, rest))
    check('a sign of life in a long silence', whole < 6 or b': still at work' in head + rest, rest)
    for name, path, more in [('chat stream', '/v1/chat/completions', dict(stream=True)), ('chat', '/v1/chat/completions', {}), ('messages stream', '/v1/messages', dict(stream=True))]:
        s = begin(path, dict(messages=user(text('b' + name, long)), max_tokens=9, temperature=0, **more)); time.sleep(whole / 4); s.close(); ok, took = quick(whole / 2)
        check(f'{name}: left while the prompt was read, free after {took} s', ok, took)
    # An unstreamed answer that is being written.
    before = number('generated_tokens_total'); s = begin('/v1/completions', dict(prompt='Write a very long story.', max_tokens=3000, temperature=1, seed=1)); time.sleep(3); s.close(); ok, took = quick(5)
    check(f'left while an unstreamed answer was written, free after {took} s', ok and number('generated_tokens_total') - before < 1000, took)
    # Somebody who waited and left isn't answered.
    one = begin('/v1/completions', dict(prompt='Write a very long story.', max_tokens=100, temperature=0)); time.sleep(.3); before = number('requests_total'); read = number('prompt_tokens_total')
    two = begin('/v1/completions', dict(prompt=text('c', long), max_tokens=5)); time.sleep(.7); two.close(); one.recv(99); one.close(); quick(60)
    check('left while waiting, never read', number('prompt_tokens_total') - read < 500, number('prompt_tokens_total') - read)
    # The chat before the one that was stopped is still known, and the answer is the same.
    chat = user(text('d', 60) + ' What does item 7 weigh?'); small = dict(max_tokens=40, temperature=0); a = json.loads(ask('/v1/chat/completions', dict(messages=chat, **small))[1])
    s = begin('/v1/chat/completions', dict(messages=chat[:1] + [{'role': 'assistant', 'content': '49 grams.'}] + user(text('e', long)), **small)); time.sleep(whole / 4); s.close()
    b = json.loads(ask('/v1/chat/completions', dict(messages=chat, **small))[1]); fresh = json.loads(ask('/v1/chat/completions', dict(messages=chat, cache_prompt=False, **small))[1])
    check('after a stopped turn the chat is known and answers the same', b['usage']['prompt_tokens_details']['cached_tokens'] > 0 and a['choices'][0]['message'] == b['choices'][0]['message'] == fresh['choices'][0]['message'], (a, b, fresh))
    # Refused, not ignored.
    base = dict(messages=user('Hi'), max_tokens=1)
    for name, value in dict(grammar='root ::= "a"', json_schema={}, echo=True, best_of=2, top_logprobs=3, logprobs=True, logit_bias={'5': 1}, guided_json={}, min_tokens=5, typical_p=.5, mirostat=2, dry_multiplier=1, xtc_probability=.5,
                            presence_penalty=1, frequency_penalty=1, response_format={'type': 'json_object'}, output_config={'format': {'type': 'json_schema'}}, n=2).items():
        s, t = ask('/v1/chat/completions', {**base, name: value}); check(f'refuses {name}', s == 400 and name in json.loads(t)['error']['message'], (s, t))
    s, t = ask('/v1/chat/completions', dict(base, echo=False, best_of=1, top_logprobs=0, typical_p=1.0, mirostat=0, dry_multiplier=0.0, xtc_probability=0, logit_bias={}, grammar='', user='me', metadata={})); check('values that change nothing are fine', s == 200, (s, t))
    def tool(schema, form): return dict(tools=[dict(name='f', strict=True, input_schema=schema)]) if form == 'messages' else dict(tools=[dict(type='function', function=dict(name='f', strict=True, parameters=schema))])
    def of(own, **more): return dict(type='object', properties=dict(a=own), required=['a'], additionalProperties=False, **more)
    for name, schema in dict(minLength=of(dict(type='string', minLength=2)), pattern=of(dict(type='string', pattern='a+')), maximum=of(dict(type='integer', maximum=5)), minItems=of(dict(type='array', items=dict(type='string'), minItems=2)),
                             maxLength=of(dict(type='array', items=dict(type='string', maxLength=2))), allOf=of(dict(allOf=[dict(type='string')])), multipleOf=of({'$ref': '#/$defs/x'}, **{'$defs': dict(x=dict(type='number', multipleOf=2))})).items():
        got = [ask('/v1/' + p, dict(base, **tool(schema, p))) for p in ('chat/completions', 'messages')]; check(f'strict tools refuse {name}', all(s == 400 and name in t for s, t in got), got)
    s, t = ask('/v1/chat/completions', dict(base, **tool(of(dict(type='string', description='minLength', minLength=0, format='date', default='x')), ''))); check('strict tools accept what is no limit', s == 200, (s, t))
    s, t = ask('/v1/chat/completions', dict(base, **tool(dict(type='object', properties=dict(pattern=dict(type='string')), required=['pattern']), ''))); check('a parameter may be called pattern', s == 200, (s, t))
    check('no request failed', number('requests_failed_total') == 0 and number('swap_delta_bytes') == 0, log[-9:])
finally:
    server.terminate(); server.wait()
print(''.join(l for l in log if 'nobody waited' in l), end='')
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

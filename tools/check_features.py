"""check_features.py PROGRAM MODEL [OPTIONS]: starts the server and checks docs/FEATURES.md on it: what is supported works, and what isn't is
refused. Long prompts are used to leave in the middle, so the context has to have room for 12,000 tokens.
ITEMS=250 makes them shorter, for a model that reads slowly."""
import http.client, json, os, re, socket, subprocess, sys, tempfile, threading, time
PORT = 8097; bad = 0; log = []; last = time.time()
def check(name, ok, seen=''):
    global bad, last; now = time.time(); spent, last = now - last, now; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + (f' ({spent:.0f} s)' if spent > 5 else '') + ('' if ok else f': {str(seen)[:600]}'), flush=True)
KEY = 'a key only for this check'
def ask(path, body=None, **own):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600)
    c.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body), {'Content-Type': 'application/json', **(own or {'Authorization': 'Bearer ' + KEY})})
    r = c.getresponse(); return r.status, r.read().decode()
def begin(path, body):
    s = socket.create_connection(('127.0.0.1', PORT)); s.settimeout(600); b = json.dumps(body).encode()
    s.sendall(b'POST %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nX-Api-Key: %s\r\nContent-Length: %d\r\n\r\n' % (path.encode(), PORT, KEY.encode(), len(b)) + b); return s
def number(name): return float(re.search(rf'^rattlenode_{name} (\S+)', ask('/metrics')[1], re.M)[1])
def text(seed, items): return ' '.join(f'Item {k} of list {seed} weighs {k * 7 % 90} grams.' for k in range(items))
def quick(limit):
    "How long a tiny request takes, and so how soon the model is free."
    t = time.time(); s, _ = ask('/v1/completions', dict(prompt='Hello', max_tokens=1, temperature=0)); t = time.time() - t
    return s == 200 and t < limit, round(t, 2)
keys = tempfile.NamedTemporaryFile('w', suffix='.txt'); keys.write(f'another\n\n{KEY}\n'); keys.flush()
server = subprocess.Popen(sys.argv[1:2] + ['--api-key-file', keys.name] + ['-m', sys.argv[2], '--serve', '--port', str(PORT)] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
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
    # Probabilities belong to the answer's text, whole and streamed, and with temperature 0 each token is the likeliest one.
    def join(entries): return b''.join(bytes(e['bytes']) for e in entries).decode()
    def streamed(path, body): return [json.loads(l[6:]) for l in ask(path, dict(body, stream=True))[1].split('\n') if l.startswith('data: {')]
    body = dict(messages=user('Say exactly this: Rhine, Elbe, Danube.'), max_tokens=1500, thinking_token_budget=60, temperature=0, logprobs=True, top_logprobs=3)
    a = json.loads(ask('/v1/chat/completions', body)[1])['choices'][0]; own = a['logprobs']['content']; plain = json.loads(ask('/v1/chat/completions', {**body, 'logprobs': False, 'top_logprobs': 0})[1])['choices'][0]
    check('logprobs: the tokens make the text, the text is the usual one', a['message'] == plain['message'] and plain['logprobs'] is None and join(own).strip() == a['message']['content'].strip() != '', (a, plain))
    check('logprobs: likeliest first', all(len(e['top_logprobs']) == 3 and e['top_logprobs'][0]['token'] == e['token'] and 0 >= e['logprob'] == e['top_logprobs'][0]['logprob'] >= e['top_logprobs'][1]['logprob'] for e in own), own)
    parts = [c for e in streamed('/v1/chat/completions', body) for c in e['choices']]; got = [e for c in parts for e in (c.get('logprobs') or {}).get('content', [])]
    # Which card or processor computes an expert changes with use, and so do the last digits.
    far = max([abs(x['logprob'] - y['logprob']) for x, y in zip(got, own)] or [9]); check(f'logprobs: the same in a stream, up to {far:.6f}', [e['bytes'] for e in got] == [e['bytes'] for e in own] and far < .05, (got, own))
    body = dict(prompt='One, two, three, four, five, six,', temperature=0, max_tokens=16, logprobs=2); a = json.loads(ask('/v1/completions', body)[1])['choices'][0]; p = a['logprobs']
    check('logprobs of the older form', ''.join(p['tokens']) == a['text'] and p['text_offset'][:2] == [0, len(p['tokens'][0])] and all(len(d) == 2 and max(d.values()) == v for d, v in zip(p['top_logprobs'], p['token_logprobs'])) and len(p['tokens']) == 16, a)
    cut = json.loads(ask('/v1/completions', dict(body, stop=[' nine']))[1])['choices'][0]; check('logprobs end with the text at a stop', ''.join(cut['logprobs']['tokens']) == cut['text'] and 0 < len(cut['text']) < len(a['text']), cut)
    parts = [c for e in streamed('/v1/completions', dict(body, stop=[' nine'])) for c in e['choices']]; check('and in a stream', sum((c['logprobs']['tokens'] for c in parts if c['logprobs']), []) == cut['logprobs']['tokens'], parts)
    forced = json.loads(ask('/v1/completions', dict(body, max_tokens=4, logit_bias={'5000': 100}))[1])['choices'][0]; f = forced['logprobs']; check('logit_bias forces a token, and its probability stays the model\'s own', len(set(f['tokens'])) == 1 and f['tokens'][0] != p['tokens'][0] and f['token_logprobs'][0] < p['token_logprobs'][0] and f['top_logprobs'][0] == p['top_logprobs'][0], forced)
    again = dict(body, prompt='ha ha ha ha ha ha ha ha', max_tokens=24); most = lambda more: max(map((w := json.loads(ask('/v1/completions', {**again, **more})[1])['choices'][0]['logprobs']['tokens']).count, w)); counts = [most({}), most(dict(presence_penalty=2)), most(dict(frequency_penalty=2))]
    check(f'the penalties lead to fewer repetitions: {counts}', counts[2] < counts[0] and counts[1] <= counts[0], counts)
    # Counting tokens, and prompts as tokens.
    said = dict(messages=user('How are you?'), system='Be brief.', max_tokens=1); s, t = ask('/v1/messages/count_tokens', {k: v for k, v in said.items() if k != 'max_tokens'}); u = json.loads(ask('/v1/messages', said)[1])['usage']
    check('count_tokens counts what a message reads', s == 200 and json.loads(t) == {'input_tokens': u['input_tokens'] + u.get('cache_read_input_tokens', 0) + u.get('cache_creation_input_tokens', 0)}, (s, t, u))
    s, t = ask('/v1/messages/count_tokens', dict(messages=user(text('f', 3000)))); check('and also a text that is too long to read', s == 200 and json.loads(t)['input_tokens'] > 32768, (s, t))
    line = 'Grüße, 世界! 🦀 fn main() {}'; ids = json.loads(ask('/tokenize', dict(content=line))[1])['tokens']; check('tokenize and detokenize give the text back', len(ids) > 5 and json.loads(ask('/detokenize', dict(tokens=ids))[1])['content'] == line, ids)
    few = dict(temperature=0, max_tokens=8); line = 'One, two, three, four, five, six,'; ids = json.loads(ask('/tokenize', dict(content=line))[1])['tokens']; a = json.loads(ask('/v1/completions', dict(few, prompt=line))[1]); start = a['usage']['prompt_tokens'] - len(ids)
    # Two of the models start each text with a mark, which a prompt of tokens has to have itself.
    got = [json.loads(ask('/v1/completions', dict(few, prompt=mark + ids))[1]) for mark in ([[]] if not start else [[1], [200000]]) if start == 0 or ask('/detokenize', dict(tokens=mark))[0] == 200]
    check('a prompt of tokens is read like its text', start in (0, 1) and any(b['choices'][0]['text'] == a['choices'][0]['text'] and b['usage']['prompt_tokens'] == a['usage']['prompt_tokens'] for b in got), (a, got))
    for path, body in [('/v1/completions', dict(prompt=['a', 5])), ('/v1/completions', dict(prompt=[99999999])), ('/v1/completions', dict(prompt=['a'] * 33)), ('/v1/chat/completions', dict(messages=user('Hi'), n=33)), ('/v1/chat/completions', dict(messages=user('Hi'), n=0)), ('/v1/messages', dict(messages=user('Hi'), max_tokens=1, n=2)), ('/v1/completions', dict(prompt='a', thinking_token_budget=5)), ('/v1/completions', dict(prompt=[])), ('/detokenize', dict(tokens=[-1])), ('/tokenize', dict(content='a', with_pieces=True)), ('/v1/messages/count_tokens', {})]:
        s, t = ask(path, body); check(f'refuses {path} {body}', s == 400, (s, t))
    check('counting needs POST', ask('/v1/messages/count_tokens')[0] == 405)
    # The key: none, a wrong one, and one from each header. Only /health is open.
    tries = [ask('/v1/models', **h)[0] for h in ({'X': 'y'}, {'Authorization': 'Bearer wrong'}, {'Authorization': KEY}, {'X-Api-Key': KEY[:-1]}, {'X-Api-Key': KEY}, {'Authorization': 'bearer another'})]
    check('the API key', tries == [401] * 4 + [200] * 2 and ask('/health', X='y')[0] == 200 and ask('/v1/messages', said, X='y')[0] == 401 and ask('/metrics', X='y')[0] == 401, tries)
    # Several answers, and several prompts.
    def choices(path, body): a = json.loads(ask(path, body)[1]); return a['choices'], a['usage']
    a, u = choices('/v1/completions', dict(few, prompt=['One, two, three,', 'The capital of France is', ids], n=2)); b = [choices('/v1/completions', dict(few, prompt=p)) for p in ('One, two, three,', 'The capital of France is', ids)]
    check('a list of prompts', [c['text'] for c in a] == [c[0]['text'] for c, _ in b for _ in 'ab'] and [c['index'] for c in a] == list(range(6)) and u['prompt_tokens'] == sum(v['prompt_tokens'] for _, v in b) and u['completion_tokens'] == 48, (a, b, u))
    body = dict(prompt='Once upon a time', temperature=1, seed=5, max_tokens=12); a, u = choices('/v1/completions', dict(body, n=3)); b = [choices('/v1/completions', dict(body, seed=5 + k))[0][0]['text'] for k in range(3)]
    check('n answers, each with its own seed', [c['text'] for c in a] == b and len(set(b)) > 1, (a, b))
    parts = streamed('/v1/completions', dict(body, n=3, stream_options={'include_usage': True})); got = [''.join(c['text'] for e in parts for c in e['choices'] if c['index'] == k) for k in range(3)]
    check('and in a stream', got == b and [c['index'] for e in parts for c in e['choices'] if c['finish_reason']] == [0, 1, 2] and parts[-1]['usage'] == {**u, 'prompt_tokens_details': parts[-1]['usage']['prompt_tokens_details']}, parts)
    # An answer that is continued: only what is new comes back. NemoChonk may think before it goes on.
    start = 'one, two, three,'; asked = user('Count from one to eight in words, with commas.') + [{'role': 'assistant', 'content': start}]; body = dict(messages=asked, temperature=0, max_tokens=300)
    a = choices('/v1/chat/completions', body)[0][0]; b = json.loads(ask('/v1/messages', body)[1]); c = choices('/v1/chat/completions', dict(body, messages=asked[:1] + [{'role': 'assistant', 'content': start + ' '}]))[0][0]['message']['content']
    check('an answer is continued', a['message']['content'].strip().startswith('four, five') and b['content'][-1]['text'] == a['message']['content'] and a['finish_reason'] == 'stop' and 'five, six, seven, eight' in c, (a, b, c))
    for what, end in [('nothing', ' '), ('a forced call', start)]: s, t = ask('/v1/chat/completions', dict(messages=asked[:1] + [{'role': 'assistant', 'content': end}], max_tokens=1, **(dict(tools=[dict(type='function', function=dict(name='f', parameters={}))], tool_choice='required') if end == start else {}))); check('refuses to continue ' + what, s == 400, (s, t))
    # A limit on thoughts.
    hard = user('Find all primes p below 200 for which p + 2 and p + 6 are primes too. Think carefully.')
    for most in (0, 40):
        a = choices('/v1/chat/completions', dict(messages=hard, temperature=0, max_tokens=100, thinking_token_budget=most))[0][0]['message']; b = json.loads(ask('/v1/messages', dict(messages=hard, temperature=0, max_tokens=100, thinking=dict(type='enabled', budget_tokens=most)))[1])['content']
        size = len(json.loads(ask('/tokenize', dict(content=a.get('reasoning_content') or ''))[1])['tokens']); check(f'{most} tokens of thoughts at most: {size}, then an answer', most - 4 <= size <= most + 4 and len(a['content'] or '') > 20 and b[-1] == {'type': 'text', 'text': a['content']}, (a, b))
    # OpenAI's Responses form: the same answer as in the chat form, and a stream that adds up to it.
    def events(body): return [(e.split('\n')[0][7:], json.loads(e.split('\ndata: ')[1])) for e in ask('/v1/responses', dict(body, stream=True))[1].split('\n\n') if e.startswith('event: ')]
    def bare(items): return [{k: v for k, v in i.items() if k not in ('id', 'call_id')} for i in items]
    def adds_up(name, body, whole):
        "Whether a stream has its events in order, and its parts make the items of the whole answer."
        got = events(body); items = {}; ok = [d['sequence_number'] for _, d in got] == list(range(len(got))) and all(n == d['type'] for n, d in got) and [n for n, _ in got[:2]] == ['response.created', 'response.in_progress']
        for n, d in got:
            if n == 'response.output_item.added': ok &= d['output_index'] == len(items); items[d['item']['id']] = ''
            if n.endswith('.delta'): items[d['item_id']] += d['delta']
            if n == 'response.output_item.done': i = d['item']; ok &= items[i['id']] == (i['arguments'] if i['type'] == 'function_call' else i['content'][0]['text'])
        end = got[-1][1]['response']; check(name, ok and got[-1][0] == 'response.' + whole['status'] and bare(end['output']) == bare(whole['output']) and list(items) == [i['id'] for i in end['output']] and end['usage']['output_tokens'] == whole['usage']['output_tokens'], (got[-1], whole))
    line = 'Say exactly this: Rhine, Elbe, Danube.'; brief = dict(temperature=0, thinking_token_budget=30); own = dict(brief, instructions='Be brief.', input=line, max_output_tokens=200)
    a = json.loads(ask('/v1/responses', own)[1]); b = choices('/v1/chat/completions', dict(brief, messages=[{'role': 'system', 'content': 'Be brief.'}] + user(line), max_tokens=200))
    said = [i for i in a['output'] if i['type'] == 'message']; mused = ''.join(i['content'][0]['text'] for i in a['output'] if i['type'] == 'reasoning')
    check('responses answer like the chat form', a['status'] == 'completed' and said[0]['content'][0]['text'] == b[0][0]['message']['content'] and mused == b[0][0]['message'].get('reasoning_content', '') and a['instructions'] == 'Be brief.' and a['usage']['input_tokens'] == b[1]['prompt_tokens'] and 0 < a['usage']['output_tokens_details']['reasoning_tokens'] <= 31, (a, b))
    adds_up('and in a stream', own, a)
    s, t = ask('/v1/responses/input_tokens', dict(instructions='Be brief.', input=line)); check('and count tokens', s == 200 and json.loads(t)['input_tokens'] == a['usage']['input_tokens'], t)
    short = dict(own, max_output_tokens=5); c = json.loads(ask('/v1/responses', short)[1]); check('an answer that is cut', c['status'] == 'incomplete' and c['incomplete_details'] == {'reason': 'max_output_tokens'}, c); adds_up('and in a stream', short, c)
    tools = [dict(type='function', name='weather', description='The weather in a city', parameters=dict(type='object', properties=dict(city=dict(type='string')), required=['city']))]
    first = dict(brief, input=[dict(role='user', content=[dict(type='input_text', text='What is the weather in Rome?')])], tools=tools, tool_choice=dict(type='function', name='weather'), parallel_tool_calls=False, max_output_tokens=300)
    a = json.loads(ask('/v1/responses', first)[1]); call = [i for i in a['output'] if i['type'] == 'function_call']; check('responses call a tool', len(call) == 1 and call[0]['name'] == 'weather' and 'Rome' in json.loads(call[0]['arguments'])['city'] and a['status'] == 'completed', a); adds_up('and in a stream', first, a)
    if call:
        then = dict(brief, input=first['input'] + a['output'] + [dict(type='function_call_output', call_id=call[0]['call_id'], output='Hail, 3 degrees')], tools=tools, max_output_tokens=200); a = json.loads(ask('/v1/responses', then)[1])
        check('and read its result', any(i['type'] == 'message' and 'hail' in i['content'][0]['text'].lower() for i in a.get('output', [])), a)
    for more in (dict(previous_response_id='resp_1'), dict(background=True), dict(text=dict(format=dict(type='sonnet'))), dict(tools=[dict(type='web_search')]), dict(input=[dict(type='item_reference', id='x')]), dict(input=[dict(role='user', content=[dict(type='input_image', image_url='x')])]), dict(n=2), dict(input=None)):
        s, t = ask('/v1/responses', dict(dict(input='Hi', max_output_tokens=1), **more)); check(f'responses refuse {more}', s == 400 and 'error' in json.loads(t), (s, t))
    # Refused, not ignored.
    base = dict(messages=user('Hi'), max_tokens=1)
    for name, value in dict(echo=True, best_of=0, top_logprobs=3, min_tokens=-5, typical_p=5, mirostat=3, dry_multiplier=-1, xtc_probability=1.5, no_such_field=1,
                            presence_penalty=3, frequency_penalty=-3, logit_bias={'99999999': 1}, response_format={'type': 'sonnet'}, output_config={'format': {'type': 'json_schema'}}).items():
        s, t = ask('/v1/chat/completions', {**base, name: value}); check(f'refuses {name}', s == 400 and name in json.loads(t)['error']['message'], (s, t))
    s, t = ask('/v1/chat/completions', dict(base, echo=False, best_of=1, top_logprobs=0, typical_p=1.0, mirostat=0, dry_multiplier=0.0, xtc_probability=0, logit_bias={}, presence_penalty=0, grammar='', user='me', metadata={})); check('values that change nothing are fine', s == 200, (s, t))
    s, t = ask('/v1/messages', dict(base, logprobs=True)); check('messages refuse logprobs', s == 400 and 'logprobs' in t, (s, t))
    for name, value in [('top_logprobs', 21), ('logit_bias', {'5': 101}), ('logit_bias', [1])]: s, t = ask('/v1/chat/completions', dict(base, logprobs=True, **{name: value})); check(f'refuses {name} {value}', s == 400 and name in t, (s, t))
    def tool(schema, form): return dict(tools=[dict(name='f', strict=True, input_schema=schema)]) if form == 'messages' else dict(tools=[dict(type='function', function=dict(name='f', strict=True, parameters=schema))])
    def of(own, **more): return dict(type='object', properties=dict(a=own), required=['a'], additionalProperties=False, **more)
    ref = {'$ref': '#/$defs/x'}; held = dict(maximum=of(dict(type='integer', maximum=5)), minItems=of(dict(type='array', items=dict(type='string'), minItems=2)), maxLength=of(dict(type='array', items=dict(type='string', maxLength=2))), allOf=of(dict(allOf=[dict(type='string')])))
    unheld = dict(multipleOf=of(ref, **{'$defs': dict(x=dict(type='number', multipleOf=2))}), uniqueItems=of(dict(type='array', items=dict(type='string'), uniqueItems=True)))
    # The arguments of Qwen4 and Muse Glimmer are plain text, so a limit on their own letters can't be held.
    (held if 'Nemo' in sys.argv[2] else unheld).update(minLength=of(dict(type='string', minLength=2)), pattern=of(dict(type='string', pattern='a+')))
    for name, schema in unheld.items(): got = [ask('/v1/' + p, dict(base, **tool(schema, p))) for p in ('chat/completions', 'messages')]; check(f'strict tools refuse {name}', all(s == 400 and name in t for s, t in got), got)
    for name, schema in held.items(): got = [ask('/v1/' + p, dict(base, **tool(schema, p))) for p in ('chat/completions', 'messages')]; check(f'strict tools hold {name}', all(s == 200 for s, t in got), got)
    s, t = ask('/v1/chat/completions', dict(base, **tool(of(dict(type='string', description='minLength', minLength=0, format='date', default='x')), ''))); check('strict tools accept what is no limit', s == 200, (s, t))
    s, t = ask('/v1/chat/completions', dict(base, **tool(dict(type='object', properties=dict(pattern=dict(type='string')), required=['pattern']), ''))); check('a parameter may be called pattern', s == 200, (s, t))
    check('no request failed', number('requests_failed_total') == 0 and number('swap_delta_bytes') == 0, log[-9:])
finally:
    server.terminate(); server.wait()
print(''.join(l for l in log if 'nobody waited' in l), end='')
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

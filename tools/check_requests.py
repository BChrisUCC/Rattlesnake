#!/usr/bin/env python3
"""check_requests.py PROGRAM MODEL [OPTIONS]: starts the server and checks each of the smaller fields of a request, what comes back beside the text, and
the addresses that tell about the server. Each field either does what it says or is refused."""
import http.client, json, math, subprocess, sys, threading, time
PORT = 8099; bad = 0; log = []; begun = time.time()
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def ask(path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600); c.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse()
    return r.status, json.loads(r.read()), r.headers
def stream(path, body, each=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600); c.request('POST', path, json.dumps(dict(body, stream=True)), {'Content-Type': 'application/json'}); out = []
    for line in c.getresponse():
        if line.startswith(b'data: {'): out.append(json.loads(line[6:])); each and each(out)
    return out
def user(text): return [{'role': 'user', 'content': text}]
def chat(text, **more): return ask('/v1/chat/completions', dict(dict(messages=user(text), temperature=0, max_tokens=200, thinking_token_budget=30), **more))
def old(prompt, **more): return ask('/v1/completions', dict(dict(prompt=prompt, temperature=0, max_tokens=20), **more))
def said(answer): return answer[1]['choices'][0]['message']['content'] if answer[0] == 200 else ''
def ids(text): return ask('/tokenize', dict(content=text))[1]['tokens']
def joined(tokens): return ask('/detokenize', dict(tokens=tokens))[1]['content']
server = subprocess.Popen(sys.argv[1:2] + ['-m', sys.argv[2], '--serve', '--port', str(PORT), '--alias', 'my-model'] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
        time.sleep(.2)
    is_qwen = 'Qwen4' in sys.argv[2]; is_muse = 'Muse' in sys.argv[2]
    names = [m['id'] for m in ask('/v1/models')[1]['data']]; check(f'names of the model: {names}', names[0] == 'my-model' and len(names) == 2, names)
    rivers = 'Say exactly this: Rhine, Elbe, Danube.'
    s, a, h = chat(rivers); check('the first answer', s == 200 and 'Elbe' in a['choices'][0]['message']['content'], a)
    check('the number of the request is in a header', h['X-Request-Id'] == h['Request-Id'] == a['id'], dict(h))
    t, u = a['timings'], a['usage']; check('timings', t['prompt_n'] + t['cache_n'] == u['prompt_tokens'] and t['predicted_n'] == u['completion_tokens'] and t['predicted_per_second'] > 1, a)
    # Unknown fields.
    for more in (dict(no_such_field=1), dict(skip_special_tokens=False), dict(top_a=.5), dict(suffix='x'), dict(echo=True), dict(use_beam_search=True), dict(modalities=['audio'])):
        s, a, _ = chat('Hi', max_tokens=1, **more); check(f'refuses {more}', s == 400 and next(iter(more)) in a['error']['message'], a)
    s, a, _ = chat('Hi', max_tokens=1, no_such_field=None, functions=[], skip_special_tokens=True, top_a=0, user='me', metadata={}, store=True, service_tier='auto', prediction=None, modalities=['text'], safety_identifier='x', verbosity='medium'); check('what clients send on their own is fine', s == 200, a)
    # What comes back.
    s, a, _ = chat(rivers, return_token_ids=True); c = a['choices'][0]; whole = joined(c['token_ids'])
    check('token numbers', len(c['token_ids']) in (a['usage']['completion_tokens'], a['usage']['completion_tokens'] + 1) and len(a['prompt_token_ids']) == a['usage']['prompt_tokens'] and c['message']['content'].strip() in whole, (a, whole))
    parts = stream('/v1/chat/completions', dict(messages=user(rivers), temperature=0, max_tokens=200, thinking_token_budget=30, return_token_ids=True, timings_per_token=True))
    check('and in a stream', [t for e in parts for x in e['choices'] for t in x.get('token_ids', [])] == c['token_ids'] and sum('prompt_token_ids' in e for e in parts) == 1, parts[:3])
    check('speeds with each part', all('timings' in e for e in parts) and parts[-1]['timings']['predicted_n'] == a['usage']['completion_tokens'], parts[-1])
    long = ' '.join(f'Item {k} weighs {k * 7 % 90} grams.' for k in range(250)); parts = stream('/v1/chat/completions', dict(messages=user(long + ' What does item 7 weigh?'), max_tokens=2, temperature=0, return_progress=True)); got = [e['prompt_progress'] for e in parts if 'prompt_progress' in e]
    check(f'progress: {[g["processed"] for g in got]}', len(got) >= 3 and got[-1]['processed'] == got[-1]['total'] > 2000 and all(x['processed'] <= y['processed'] for x, y in zip(got, got[1:])), got)
    prompt = 'The three longest rivers of Europe are'; s, a, _ = old(prompt, logprobs=2, return_token_ids=True); c = a['choices'][0]; read = c['prompt_token_ids']; wrote = c['token_ids']
    s, b, _ = old(read + wrote, logprobs=2, echo=True, max_tokens=0); l = b['choices'][0]['logprobs'] if s == 200 else {}
    check('echo without an answer gives the prompt', s == 200 and joined(read + wrote).endswith(b['choices'][0]['text']) and b['choices'][0]['text'].startswith(prompt) and l['token_logprobs'][0] is None and len(l['tokens']) == len(read + wrote), b)
    far = max(abs(x - y) for x, y in zip(l['token_logprobs'][len(read):], c['logprobs']['token_logprobs'])); check(f'the odds of a prompt are those of writing it, but for {far:.3f}', far < .3, (l, c))
    s, b, _ = old(prompt, echo=True); check('echo comes before the answer', b['choices'][0]['text'] == prompt + c['text'], b)
    check('and in a stream', ''.join(x['text'] for e in stream('/v1/completions', dict(prompt=prompt, temperature=0, max_tokens=20, echo=True)) for x in e['choices']) == prompt + c['text'])
    s, b, _ = chat('Hi', max_tokens=1, prompt_logprobs=2); p = b.get('prompt_logprobs') or [1]; check('prompt_logprobs of a chat', s == 200 and p[0] is None and len(p) == b['usage']['prompt_tokens'] and all(2 <= len(e) <= 3 and all(v['logprob'] <= 0 for v in e.values()) for e in p[1:]), b)
    s, b, _ = chat(rivers, logprobs=True, thinking_logprobs=True); l = b['choices'][0]['logprobs']; check(f'odds of {len(l["reasoning"])} tokens of thoughts', len(l['reasoning']) > 5 and len(l['content']) > 3, b)
    s, b, _ = old(prompt, temperature=1, top_k=2, seed=1, logprobs=5, post_sampling_probs=True); sums = [sum(math.exp(v) for v in e.values()) for e in b['choices'][0]['logprobs']['top_logprobs']]; check('odds after the settings', all(abs(x - 1) < 1e-4 for x in sums) and all(len(e) <= 2 for e in b['choices'][0]['logprobs']['top_logprobs']), b)
    s, b, _ = old(prompt, response_fields=['choices/0/text', 'usage/total_tokens', 'nothing']); check('chosen fields', b == dict(text=c['text'], total_tokens=len(read + wrote)), b)
    # Limits and ends.
    s, a, _ = chat('Is water wet? Answer yes or no.', min_tokens=80); check('min_tokens', a['usage']['completion_tokens'] >= 80, a)
    s, a, _ = old('One, two, three.', max_tokens=60, ignore_eos=True); check('ignore_eos', a['usage']['completion_tokens'] == 60 and a['choices'][0]['finish_reason'] == 'length', a)
    elbe = [t for t in ids('Rhine, Elbe') if 'El' in joined([t])][0]
    s, a, _ = chat(rivers, stop_token_ids=[elbe], thinking_token_budget=0); check('stop_token_ids', a['choices'][0]['stop_reason'] == elbe and a['choices'][0]['finish_reason'] == 'stop' and 'Elbe' not in said((s, a)) and 'Rhine' in said((s, a)), a)
    s, a, _ = chat(rivers, stop=['Elbe'], include_stop_str_in_output=True); check('the stop text stays', said((s, a)).endswith('Rhine, Elbe') and a['choices'][0]['stop_reason'] == 'Elbe', a)
    s, a, _ = chat(rivers, bad_words=['Elbe']); m = a['choices'][0]['message']; check(f'bad_words: {m["content"]!r}', 'Elbe' not in m['content'] + m.get('reasoning_content', '') and 'Rhine' in m['content'], a)
    s, a, _ = chat(rivers, banned_tokens=[elbe], logit_bias=[['Rhine', False]]); check(f'banned tokens: {said((s, a))!r}', s == 200 and ' Elbe' not in said((s, a)) and 'Rhine,' not in said((s, a)), a)
    allowed = sorted({i for w in ('yes', 'no', 'Yes', 'No') for i in ids(w)}); s, a, _ = chat('Is the sky green? Explain at length.', allowed_token_ids=allowed); check(f'allowed tokens: {said((s, a))!r}', s == 200 and set(said((s, a)).strip()) <= set('yesnoYN') and said((s, a)).strip(), a)
    t0 = time.time(); s, a, _ = old('A very long story:', max_tokens=3000, ignore_eos=True, t_max_predict_ms=400); check(f't_max_predict_ms, {time.time() - t0:.2f} s', a['choices'][0].get('stop_reason') == 'time' and time.time() - t0 < 1.5, a)
    t0 = time.time(); s, a, _ = old(long * 3, max_tokens=3000, max_time=.2); check(f'max_time while reading, {time.time() - t0:.2f} s', s == 200 and a['choices'][0].get('stop_reason') == 'time' and a['usage']['completion_tokens'] == 0, a)
    s, a, _ = old('la la la la la la la la la la la la', max_tokens=300, repetition_detection=dict(max_pattern_size=8, min_count=6)); check(f'repeated text ends after {a["usage"]["completion_tokens"]}', a['choices'][0].get('stop_reason') == 'repetition' and a['usage']['completion_tokens'] < 60, a)
    # Ways to draw. The arithmetic is checked by check_sampling.py.
    s, a, _ = old('la la la la la la la la la la la la', max_tokens=40, dry_multiplier=2, dry_penalty_last_n=-1); check('dry stops a repeated text', a['choices'][0]['text'].count(' la') < 30, a)
    s, a, _ = old(prompt, temperature=1, seed=5, repeat_last_n=64, repeat_penalty=1.1, xtc_probability=.5, xtc_threshold=.1, typical_p=.95, top_n_sigma=3, dynatemp_range=.3, dynatemp_exponent=1, samplers=['penalties', 'top_k', 'typ_p', 'xtc', 'temperature']); check('many ways to draw at once', s == 200 and a['usage']['completion_tokens'] > 1, a)
    for more in (dict(mirostat=1), dict(mirostat=2, mirostat_tau=4, mirostat_eta=.2), dict(adaptive_target=.5, adaptive_decay=.8)): s, a, _ = old(prompt, temperature=1, seed=5, **more); check(f'{more}', s == 200 and a['usage']['completion_tokens'] > 1, a)
    for more in (dict(mirostat=3), dict(xtc_probability=2), dict(typical_p=-1), dict(samplers=['magic']), dict(dry_base=.5), dict(min_tokens=9999), dict(allowed_token_ids=[]), dict(stop_token_ids=[99999999]), dict(repetition_detection=dict(max_pattern_size=3, min_count=1)), dict(best_of=0, n=1), dict(bad_words=[''])):
        s, a, _ = old(prompt, **more); check(f'refuses {more}', s == 400 and next(iter(more)) in a['error']['message'], a)
    two = [chat('Name a random animal and a random city.', temperature=1.5, seed=k, thinking_sampling=dict(temperature=0))[1]['choices'][0]['message'] for k in (1, 2)]
    check('own settings for thoughts', two[0]['reasoning_content'] == two[1]['reasoning_content'] and two[0]['content'] != two[1]['content'], two)
    three = [old(prompt, temperature=1.5, seed=k, logprobs=0, cache_prompt=False)[1]['choices'][0] for k in (7, 8, 9)]; means = [sum(c['logprobs']['token_logprobs']) / len(c['logprobs']['token_logprobs']) for c in three]
    s, a, _ = old(prompt, temperature=1.5, seed=7, best_of=3, n=1, cache_prompt=False, logprobs=0); own = a['choices'][0]['logprobs']['token_logprobs']; check(f'best_of: {sum(own) / len(own):.2f} of {[round(m, 2) for m in means]}', len(a['choices']) == 1 and a['usage']['completion_tokens'] > 2 * len(own) and sum(own) / len(own) > sorted(means)[0], (a, means))
    s, a, _ = old('The capital of France is Par', token_healing=True); check(f'a cut token is repaired: {a["choices"][0]["text"][:12]!r}', a['choices'][0]['text'].startswith('is'), a)
    # Tools and thoughts.
    turns = user('Hi') + [dict(role='assistant', content='Hello', reasoning_content='SECRET PLAN')] + user('And now?')
    kept, plain, gone = [ask('/apply-template', dict(messages=turns, **m))[1]['prompt'] for m in (dict(chat_template_kwargs=dict(preserve_thinking=True)), {}, dict(preserve_thinking=False))]
    check('earlier thoughts stay or go', 'SECRET PLAN' in kept and 'SECRET PLAN' not in gone and ('SECRET PLAN' in plain) != is_qwen and 'And now?' in gone, (kept, plain, gone))
    tools = [dict(type='function', function=dict(name=n, description=d, parameters=dict(type='object', properties=dict(city=dict(type='string'), days=dict(type='integer'))))) for n, d in (('get_weather', 'The weather of a city'), ('find_hotel', 'Hotels in a city'))]
    calls = []; hot = 2 if is_qwen else 1
    for k in range(4):
        s, a, _ = chat('Get the weather and a hotel in Rome for 3 days. Use the tools.', tools=tools, temperature=hot, top_p=1, top_k=0, seed=k, max_tokens=300); calls += (a['choices'][0]['message'].get('tool_calls') or []) if s == 200 else [None]
    try: ok = all(c['function']['name'] in ('get_weather', 'find_hotel') and isinstance(json.loads(c['function']['arguments']), dict) for c in calls)
    except (ValueError, TypeError): ok = False
    check(f'{len(calls)} calls at temperature {hot}, all of known tools and whole', ok and calls or is_muse, calls)
    pressed = []
    def press(out):
        if len(out) == 30: pressed.append(ask('/v1/chat/completions/control', dict(id=out[0]['id'], action='reasoning_end'))[1]); pressed.append(ask('/slots')[1][0])
    parts = stream('/v1/chat/completions', dict(messages=user('How many primes are there below 200? Think it through slowly.'), max_tokens=1500, temperature=0), press); d = [x['delta'] for e in parts for x in e['choices']]
    after = sum(bool(x.get('reasoning_content')) for x in d); check(f'answer now: {after} parts of thoughts, then {sum(bool(x.get("content")) for x in d)} of the answer', pressed[0] == dict(success=True) and after < 90 and any(x.get('content') for x in d), (pressed, d[-3:]))
    r = pressed[1]; check('/slots shows it', r['is_processing'] and r['requests'][0]['state'] == 'writing' and r['requests'][0]['written'] > 5, r)
    s, a, _ = ask('/v1/chat/completions/control', dict(id='x', action='reasoning_end')); check('a request that is over', s == 200 and a['success'] is False, a)
    r = ask('/slots')[1][0]; check('and then nothing', not r['is_processing'] and r['requests'] == [], r)
    p = ask('/props')[1]; check('/props', p['default_generation_settings']['n_ctx'] > 0 and p['total_slots'] == 1 and p['model_alias'] == 'my-model', p)
finally:
    server.terminate(); server.wait()
print(f'{time.time() - begun:.0f} s in all'); print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

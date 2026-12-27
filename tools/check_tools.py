#!/usr/bin/env python3
"""End-to-end tool-calling test against rattlenode's OpenAI and Anthropic endpoints.
Covers validation, auto/none/required/any/named tool_choice, incremental SSE parity,
parallel calls + out-of-order results, Anthropic is_error, and strict: true schemas.
Usage: check_tools.py PROGRAM MODEL [extra args...]"""
import http.client, json, subprocess, sys, threading, time

PORT = 18081
bad = 0
server = subprocess.Popen(
    [sys.argv[1], '-m', sys.argv[2], '--serve', '--port', str(PORT), *sys.argv[3:]],
    stderr=subprocess.PIPE, text=True,
)
log = []
threading.Thread(target=lambda: [log.append(l.rstrip()) for l in server.stderr], daemon=True).start()
while not any('listening' in l for l in log):
    if server.poll() is not None:
        sys.exit('server exited early:\n' + '\n'.join(log))
    time.sleep(0.2)

def check(name, ok, seen=''):
    global bad
    bad += not ok
    print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:500], flush=True)

def ask(path, body):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    c.request('POST', path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = c.getresponse()
    text = r.read().decode()
    c.close()
    return r.status, text

def reassemble_openai_stream(text):
    events = [json.loads(e[6:]) for e in text.split('\n\n') if e.startswith('data: ') and e[6:] != '[DONE]']
    calls = {}
    arg_chunks = 0
    finish = None
    for ev in events:
        for ch in ev.get('choices', []):
            if ch.get('finish_reason'):
                finish = ch['finish_reason']
            for tc in (ch.get('delta', {}).get('tool_calls') or []):
                idx = tc['index']
                entry = calls.setdefault(idx, {'id': '', 'name': '', 'arguments': ''})
                if tc.get('id'):
                    entry['id'] = tc['id']
                fn = tc.get('function') or {}
                if fn.get('name'):
                    entry['name'] = fn['name']
                if fn.get('arguments'):
                    entry['arguments'] += fn['arguments']
                    arg_chunks += 1
    return [calls[k] for k in sorted(calls)], arg_chunks, finish

def reassemble_anthropic_stream(text):
    ev = [(e.split('\n')[0][7:], json.loads(e.split('\n')[1][6:])) for e in text.split('\n\n') if e]
    starts = sum(1 for k, _ in ev if k == 'content_block_start')
    stops = sum(1 for k, _ in ev if k == 'content_block_stop')
    blocks = {}
    json_chunks = 0
    stop_reason = None
    for k, d in ev:
        if k == 'content_block_start' and d['content_block'].get('type') == 'tool_use':
            blocks[d['index']] = {'id': d['content_block']['id'], 'name': d['content_block']['name'], 'json': ''}
        elif k == 'content_block_delta' and d['delta'].get('type') == 'input_json_delta':
            blocks[d['index']]['json'] += d['delta']['partial_json']
            json_chunks += 1
        elif k == 'message_delta':
            stop_reason = d['delta'].get('stop_reason')
    return [blocks[k] for k in sorted(blocks)], json_chunks, stop_reason, starts == stops

WEATHER_OAI = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get the current weather for a city.',
        'parameters': {
            'type': 'object',
            'properties': {
                'city': {'type': 'string', 'description': 'City name'},
                'units': {'type': 'string', 'enum': ['c', 'f']},
            },
            'required': ['city'],
        },
    },
}]
STRICT_WEATHER_OAI = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get the current weather for a city.',
        'strict': True,
        'parameters': {
            'type': 'object',
            'properties': {
                'city': {'type': 'string'},
                'units': {'enum': ['c', 'f']},
                'days': {'type': 'integer'},
            },
            'required': ['city', 'units', 'days'],
        },
    },
}]
WEATHER_ANT = [{
    'name': 'get_weather',
    'description': 'Get the current weather for a city.',
    'input_schema': {
        'type': 'object',
        'properties': {'city': {'type': 'string', 'description': 'City name'}},
        'required': ['city'],
    },
}]
STRICT_WEATHER_ANT = [{
    'name': 'get_weather',
    'description': 'Get the current weather for a city.',
    'strict': True,
    'input_schema': {
        'type': 'object',
        'properties': {
            'city': {'type': 'string'},
            'units': {'enum': ['c', 'f']},
            'days': {'type': 'integer'},
        },
        'required': ['city', 'units', 'days'],
    },
}]
PROMPT = [{'role': 'user', 'content': 'Use the get_weather tool to check the weather in Paris right now.'}]
NON_TOOL_PROMPT = [{'role': 'user', 'content': 'Say hello in one word.'}]
COMMON = dict(temperature=0, max_tokens=1024)

try:
    # 1. Validation & refusals
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=[{'type': 'function', 'function': {}}], **COMMON))
    check('openai refuses tool without name', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI + WEATHER_OAI, **COMMON))
    check('openai refuses duplicate tool name', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=[{'type': 'function', 'function': {'name': 'bad<tag>'}}], **COMMON))
    check('openai refuses invalid tool name', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=[{'type': 'function', 'function': {'name': 'a' * 129}}], **COMMON))
    check('openai refuses oversized tool name', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tool_choice='required', **COMMON))
    check('openai refuses tool_choice=required without tools', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, tool_choice={'type': 'function', 'function': {'name': 'nope'}}, **COMMON))
    check('openai refuses unknown named tool_choice', s == 400 and 'error' in json.loads(t), (s, t))
    bad_strict = [{'type': 'function', 'function': {'name': 'x', 'strict': True, 'parameters': {'$ref': 'https://evil.example/s.json'}}}]
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=bad_strict, **COMMON))
    check('openai refuses remote $ref in strict schema', s == 400 and 'error' in json.loads(t), (s, t))

    # 2. tool_choice: none
    s, t = ask('/v1/chat/completions', dict(messages=[{'role': 'user', 'content': 'What is 2+2? One digit.'}], tools=WEATHER_OAI, tool_choice='none', **COMMON))
    a = json.loads(t)
    check('openai tool_choice=none answers normally', s == 200 and '4' in (a['choices'][0]['message'].get('content') or '') and not a['choices'][0]['message'].get('tool_calls'), t)

    # 3. OpenAI non-streaming + incremental streaming parity + turn 2
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, **COMMON))
    a = json.loads(t)
    m = a['choices'][0]['message']
    tcs = m.get('tool_calls') or []
    ok1 = s == 200 and a['choices'][0]['finish_reason'] == 'tool_calls' and len(tcs) >= 1 and tcs[0]['function']['name'] == 'get_weather'
    args1 = json.loads(tcs[0]['function']['arguments']) if ok1 else {}
    check('openai non-stream tool_call', ok1 and 'paris' in str(args1.get('city', '')).lower(), t)

    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, stream=True, **COMMON))
    st_calls, arg_chunks, st_end = reassemble_openai_stream(t)
    stream_ok = s == 200 and len(st_calls) >= 1 and st_calls[0]['name'] == 'get_weather' and st_end == 'tool_calls'
    if ok1 and stream_ok:
        stream_ok = json.loads(st_calls[0]['arguments']) == args1
    check(f'openai stream tool_call + parity ({arg_chunks} delta(s))', stream_ok, (st_calls, st_end, t[:400]))

    if ok1:
        turn2 = PROMPT + [
            {'role': 'assistant', 'content': None, 'tool_calls': tcs[:1]},
            {'role': 'tool', 'tool_call_id': tcs[0]['id'], 'content': json.dumps({'city': 'Paris', 'temp_c': 19, 'condition': 'sunny'})},
        ]
        s, t = ask('/v1/chat/completions', dict(messages=turn2, tools=WEATHER_OAI, **COMMON))
        a2 = json.loads(t)
        c2 = a2['choices'][0]['message'].get('content') or ''
        check('openai turn 2 uses tool result', s == 200 and ('19' in c2 or 'sunny' in c2.lower()), t)

    # 4. Forced tool_choice (required + named) on non-tool prompt
    s, t = ask('/v1/chat/completions', dict(messages=NON_TOOL_PROMPT, tools=WEATHER_OAI, tool_choice='required', **COMMON))
    a_req = json.loads(t)
    tcs_req = a_req['choices'][0]['message'].get('tool_calls') or []
    check('openai forced tool_choice=required', s == 200 and len(tcs_req) >= 1 and tcs_req[0]['function']['name'] == 'get_weather', t)

    s, t = ask('/v1/chat/completions', dict(messages=NON_TOOL_PROMPT, tools=WEATHER_OAI, tool_choice={'type': 'function', 'function': {'name': 'get_weather'}}, **COMMON))
    a_nam = json.loads(t)
    tcs_nam = a_nam['choices'][0]['message'].get('tool_calls') or []
    check('openai forced named tool_choice', s == 200 and len(tcs_nam) >= 1 and tcs_nam[0]['function']['name'] == 'get_weather', t)

    # 5. parallel_tool_calls: false
    par_prompt = [{'role': 'user', 'content': 'Use get_weather for Paris and London in parallel.'}]
    s, t = ask('/v1/chat/completions', dict(messages=par_prompt, tools=WEATHER_OAI, parallel_tool_calls=False, **COMMON))
    a_np = json.loads(t)
    tcs_np = a_np['choices'][0]['message'].get('tool_calls') or []
    check('openai parallel_tool_calls=false limits to 1', s == 200 and len(tcs_np) == 1 and a_np['choices'][0]['finish_reason'] == 'tool_calls', t)

    # 6. strict: true schema enforcement (temperature > 0)
    s, t = ask('/v1/chat/completions', dict(messages=[{'role': 'user', 'content': 'Check weather in Berlin in Celsius for 3 days.'}], tools=STRICT_WEATHER_OAI, tool_choice='required', temperature=0.7, max_tokens=1024))
    a_st = json.loads(t)
    tcs_st = a_st['choices'][0]['message'].get('tool_calls') or []
    ok_st = False
    if s == 200 and len(tcs_st) >= 1 and tcs_st[0]['function']['name'] == 'get_weather':
        parsed = json.loads(tcs_st[0]['function']['arguments'])
        ok_st = isinstance(parsed.get('city'), str) and parsed.get('units') in ('c', 'f') and type(parsed.get('days')) is int
    check('openai strict:true schema conformance', ok_st, t)

    # 7. Anthropic non-streaming + streaming + parity + turn 2 + is_error + forced + strict
    s, t = ask('/v1/messages', dict(messages=PROMPT, tools=WEATHER_ANT, **COMMON))
    b = json.loads(t)
    uses = [blk for blk in b.get('content', []) if blk.get('type') == 'tool_use']
    ok_a = s == 200 and b.get('stop_reason') == 'tool_use' and len(uses) >= 1 and uses[0]['name'] == 'get_weather'
    check('anthropic non-stream tool_use', ok_a and 'paris' in str(uses[0].get('input', {}).get('city', '')).lower(), t)

    s, t = ask('/v1/messages', dict(messages=PROMPT, tools=WEATHER_ANT, stream=True, **COMMON))
    ant_blocks, json_chunks, ant_stop, balanced = reassemble_anthropic_stream(t)
    ant_ok = s == 200 and balanced and len(ant_blocks) >= 1 and ant_blocks[0]['name'] == 'get_weather' and ant_stop == 'tool_use'
    if ok_a and ant_ok:
        ant_ok = json.loads(ant_blocks[0]['json']) == uses[0]['input']
    check(f'anthropic stream tool_use + parity ({json_chunks} delta(s))', ant_ok, (ant_blocks, ant_stop, balanced, t[:400]))

    if ok_a:
        ant_turn2 = PROMPT + [
            {'role': 'assistant', 'content': [uses[0]]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': uses[0]['id'], 'content': '{"city":"Paris","temp_c":19,"condition":"sunny"}'}]},
        ]
        s, t = ask('/v1/messages', dict(messages=ant_turn2, tools=WEATHER_ANT, **COMMON))
        b2 = json.loads(t)
        txt2 = ' '.join(blk.get('text', '') for blk in b2.get('content', []) if blk.get('type') == 'text')
        check('anthropic turn 2 uses tool_result', s == 200 and ('19' in txt2 or 'sunny' in txt2.lower()), t)

        err_turn2 = PROMPT + [
            {'role': 'assistant', 'content': [uses[0]]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': uses[0]['id'], 'is_error': True, 'content': 'Service unavailable (503)'}]},
        ]
        s, t = ask('/v1/messages', dict(messages=err_turn2, tools=WEATHER_ANT, **COMMON))
        b_err = json.loads(t)
        txt_err = ' '.join(blk.get('text', '') for blk in b_err.get('content', []) if blk.get('type') == 'text').lower()
        check('anthropic is_error acknowledged', s == 200 and ('error' in txt_err or 'unavailable' in txt_err or '503' in txt_err or 'unable' in txt_err or 'fail' in txt_err), t)

    s, t = ask('/v1/messages', dict(messages=NON_TOOL_PROMPT, tools=WEATHER_ANT, tool_choice={'type': 'any'}, **COMMON))
    ba = json.loads(t)
    check('anthropic forced tool_choice=any', s == 200 and any(blk.get('type') == 'tool_use' for blk in ba.get('content', [])), t)

    s, t = ask('/v1/messages', dict(messages=par_prompt, tools=WEATHER_ANT, tool_choice={'type': 'auto', 'disable_parallel_tool_use': True}, **COMMON))
    bdp = json.loads(t)
    uses_dp = [blk for blk in bdp.get('content', []) if blk.get('type') == 'tool_use']
    check('anthropic disable_parallel_tool_use=true limits to 1', s == 200 and len(uses_dp) == 1, t)

    s, t = ask('/v1/messages', dict(messages=[{'role': 'user', 'content': 'Check weather in Rome in Celsius for 2 days.'}], tools=STRICT_WEATHER_ANT, tool_choice={'type': 'tool', 'name': 'get_weather'}, temperature=0.7, max_tokens=1024))
    bst = json.loads(t)
    uses_st = [blk for blk in bst.get('content', []) if blk.get('type') == 'tool_use']
    ok_ast = False
    if s == 200 and len(uses_st) >= 1 and uses_st[0]['name'] == 'get_weather':
        inp = uses_st[0]['input']
        ok_ast = isinstance(inp.get('city'), str) and inp.get('units') in ('c', 'f') and type(inp.get('days')) is int
    check('anthropic strict:true + forced tool', ok_ast, t)
    # The same call with the same result, three times. Only a request that asks for it gets a note, and nothing before the third result changes.
    def again(*results):
        chat = [dict(role='user', content='Is the server up?')]
        for k, result in enumerate(results):
            chat += [dict(role='assistant', content='', tool_calls=[dict(id=f'c{k}', type='function', function=dict(name='get_weather', arguments='{"city": "Rome"}'))]), dict(role='tool', tool_call_id=f'c{k}', content=result)]
        return chat
    def text_of(chat, **more): s, t = ask('/apply-template', dict(messages=chat, **more)); return json.loads(t).get('prompt', t) if s == 200 else t
    same, other = again('no', 'no', 'no'), again('no', 'yes', 'no')
    plain, noted = text_of(same), text_of(same, note_repeats=True)
    check('note_repeats: a note after the third same result', 'the same call' not in plain and noted.count('the same call has now given this same result 3 times') == 1, noted)
    check('note_repeats: the text before it stays', noted.startswith(plain[:plain.rindex('no') + 2]), (plain, noted))
    check('note_repeats: other chats stay as they are', text_of(other, note_repeats=True) == text_of(other) and text_of(same[:5], note_repeats=True) == text_of(same[:5]) and text_of(same, note_repeats=False) == plain)
    # With a bias for the token that ends an answer, the model ends some answers inside its thoughts. The first bias that does so is taken.
    mark = next((own for own in ('<|eot|>', '<|im_end|>') if own in plain), '</s>')
    ending = json.loads(ask('/tokenize', dict(content=mark, parse_special=True))[1])['tokens']
    def hasty(bias, **more): return json.loads(ask('/v1/chat/completions', dict(messages=[dict(role='user', content='Which is larger, 17 times 23 or 400? Think, then answer.')], max_tokens=600, temperature=0, logit_bias={str(ending[0]): bias}, **more))[1])
    for bias in (6, 10, 12, 14, 15, 16, 18, 22, 26, 30, 40, 100):
        first = hasty(bias); own = first['choices'][0]
        if own['finish_reason'] == 'stop' and not own['message'].get('content') and own['message'].get('reasoning_content'): break
    check(f'close_thoughts: without it an answer ends in the thoughts, with a bias of {bias}', len(ending) == 1 and own['finish_reason'] == 'stop' and not own['message'].get('content') and own['message'].get('reasoning_content') and not any('so they are closed' in line for line in log), first)
    then = hasty(bias, close_thoughts=True); own = then['choices'][0]
    check(f'close_thoughts: with it the thoughts are closed first, once, and then comes (nothing if the bias ends that too) {own["message"].get("content")!r}', (own['message'].get('reasoning_content') or '').startswith(first['choices'][0]['message']['reasoning_content'].rstrip()) and then['usage']['completion_tokens'] > first['usage']['completion_tokens'] and sum('so they are closed' in line for line in log) == 1, (then, log[-4:]))
finally:
    server.terminate()
    server.wait()

print('FAILED' if bad else 'all tool checks pass')
sys.exit(bool(bad))

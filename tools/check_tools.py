#!/usr/bin/env python3
"""End-to-end tool-calling test against rattlenode's OpenAI and Anthropic endpoints.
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

WEATHER_OAI = [{
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get the current weather for a city.',
        'parameters': {
            'type': 'object',
            'properties': {'city': {'type': 'string', 'description': 'City name'}},
            'required': ['city'],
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
PROMPT = [{'role': 'user', 'content': 'Use the get_weather tool to check the weather in Paris right now.'}]
COMMON = dict(temperature=0, max_tokens=1024)

try:
    # 1. Refusals & tool_choice: none
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, tool_choice='required', **COMMON))
    check('openai refuses forced tool_choice=required', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=[{'type': 'function', 'function': {}}], **COMMON))
    check('openai refuses tool without name', s == 400 and 'error' in json.loads(t), (s, t))
    s, t = ask('/v1/chat/completions', dict(messages=[{'role': 'user', 'content': 'What is 2+2? One digit.'}], tools=WEATHER_OAI, tool_choice='none', **COMMON))
    a = json.loads(t)
    check('openai tool_choice=none answers normally', s == 200 and '4' in (a['choices'][0]['message'].get('content') or '') and not a['choices'][0]['message'].get('tool_calls'), t)

    # 2. OpenAI non-streaming tool call + turn 2
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, **COMMON))
    a = json.loads(t)
    m = a['choices'][0]['message']
    tcs = m.get('tool_calls') or []
    ok1 = s == 200 and a['choices'][0]['finish_reason'] == 'tool_calls' and len(tcs) >= 1 and tcs[0]['function']['name'] == 'get_weather'
    args1 = json.loads(tcs[0]['function']['arguments']) if ok1 else {}
    check('openai non-stream tool_call', ok1 and 'paris' in str(args1.get('city', '')).lower(), t)

    # 3. OpenAI streaming tool call
    s, t = ask('/v1/chat/completions', dict(messages=PROMPT, tools=WEATHER_OAI, stream=True, **COMMON))
    events = [json.loads(e[6:]) for e in t.split('\n\n') if e.startswith('data: ') and e[6:] != '[DONE]']
    st_calls = [tc for ev in events for ch in ev.get('choices', []) for tc in (ch.get('delta', {}).get('tool_calls') or [])]
    st_end = [ch.get('finish_reason') for ev in events for ch in ev.get('choices', []) if ch.get('finish_reason')]
    check('openai stream tool_call', s == 200 and len(st_calls) >= 1 and st_calls[0]['function']['name'] == 'get_weather' and st_end[-1:] == ['tool_calls'], t[:500])

    # 4. OpenAI turn 2 (tool result -> final answer)
    if ok1:
        turn2 = PROMPT + [
            {'role': 'assistant', 'content': None, 'tool_calls': tcs[:1]},
            {'role': 'tool', 'tool_call_id': tcs[0]['id'], 'content': json.dumps({'city': 'Paris', 'temp_c': 19, 'condition': 'sunny'})},
        ]
        s, t = ask('/v1/chat/completions', dict(messages=turn2, tools=WEATHER_OAI, **COMMON))
        a2 = json.loads(t)
        c2 = a2['choices'][0]['message'].get('content') or ''
        check('openai turn 2 uses tool result', s == 200 and ('19' in c2 or 'sunny' in c2.lower()), t)

    # 5. Anthropic non-streaming tool_use + turn 2
    s, t = ask('/v1/messages', dict(messages=PROMPT, tools=WEATHER_ANT, **COMMON))
    b = json.loads(t)
    uses = [blk for blk in b.get('content', []) if blk.get('type') == 'tool_use']
    ok_a = s == 200 and b.get('stop_reason') == 'tool_use' and len(uses) >= 1 and uses[0]['name'] == 'get_weather'
    check('anthropic non-stream tool_use', ok_a and 'paris' in str(uses[0].get('input', {}).get('city', '')).lower(), t)

    # 6. Anthropic streaming tool_use
    s, t = ask('/v1/messages', dict(messages=PROMPT, tools=WEATHER_ANT, stream=True, **COMMON))
    ev = [(e.split('\n')[0][7:], json.loads(e.split('\n')[1][6:])) for e in t.split('\n\n') if e]
    has_tu = any(k == 'content_block_start' and d['content_block'].get('type') == 'tool_use' for k, d in ev)
    has_json = any(k == 'content_block_delta' and d['delta'].get('type') == 'input_json_delta' for k, d in ev)
    stop_reason = next((d['delta'].get('stop_reason') for k, d in ev if k == 'message_delta'), None)
    check('anthropic stream tool_use', s == 200 and has_tu and has_json and stop_reason == 'tool_use', t[:500])

    # 7. Anthropic turn 2 (tool_result -> final answer)
    if ok_a:
        ant_turn2 = PROMPT + [
            {'role': 'assistant', 'content': [uses[0]]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': uses[0]['id'], 'content': '{"city":"Paris","temp_c":19,"condition":"sunny"}'}]},
        ]
        s, t = ask('/v1/messages', dict(messages=ant_turn2, tools=WEATHER_ANT, **COMMON))
        b2 = json.loads(t)
        txt2 = ' '.join(blk.get('text', '') for blk in b2.get('content', []) if blk.get('type') == 'text')
        check('anthropic turn 2 uses tool_result', s == 200 and ('19' in txt2 or 'sunny' in txt2.lower()), t)
finally:
    server.terminate()
    server.wait()

print('FAILED' if bad else 'all tool checks pass')
sys.exit(bool(bad))

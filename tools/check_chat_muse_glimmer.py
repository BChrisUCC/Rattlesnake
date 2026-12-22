#!/usr/bin/env python3
"""Compares engine/chat with the template in Muse Glimmer's GGUF on random conversations. The template runs as transformers runs it,
without a date. Usage: ref/.venv/bin/python tools/check_chat_muse_glimmer.py TURNS_PROGRAM MODEL [COUNT]"""
import json, os, random, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference')); import inkling2
from transformers.utils.chat_template_utils import render_jinja_template
program, model = sys.argv[1:3]; count = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
official = inkling2.load(model); r = random.Random(13)
PIECES = ['Hello', ' world', '\n', '\n\n', ' ', '   ', '\t', '\r', '\x0c', '\u3000', '<|eot|>', '<|start|>system<|message|>', '<|', '<', '<image>', '<video>', 'é', '漢字', '🙂', '42', '3.14', "it's", '"', '&', '>',
          '{"a": 1}', '</atem:parameter>', '<atem:function_calls>', '  def f(x):\n    return x', 'Reasoning effort', 'reasoning strength: 9', 'Привет', '/']
def text(most=8): return ''.join(r.choice(PIECES) for _ in range(r.randint(0, most)))
def name(): return r.choice(['get_weather', 'a', 'Search.web', 'x-1', text(2) or 'f'])
def value(): return r.choice([text(), r.randint(-9, 999), 1.5, True, None, [1, 'é'], {'k': text(2)}])
def schema(): return r.choice([{}, {'type': 'object', 'properties': {text(1): {'type': 'string', 'enum': [text(1), 'b']}}, 'required': ['a']}, {'type': 'object', 'properties': {}, 'additionalProperties': r.random() < .5}])
out = bytearray(); want = []
def put(x): x = str(x).encode(); out.extend(len(x).to_bytes(4, 'little') + x)
def put_id(x): put(int(x is not None)); x is None or put(x)
dump = lambda x: json.dumps(x, ensure_ascii=False)
for _ in range(count):
    tools = []
    for _ in range(r.choice([0, 0, 1, 3])):
        f = {'name': name()}
        if r.random() < .8: f['description'] = text()
        if r.random() < .8: f['parameters'] = schema()
        tools.append({'type': 'function', 'function': f})
    messages, ids = [], []
    for _ in range(r.randint(1, 8)):
        role = r.choice(['system', 'user', 'user', 'assistant', 'assistant', 'tool'])
        if role == 'tool' and not ids: role = 'user'
        m = {'role': role, 'content': r.choice([text(), text(), [{'type': 'text', 'text': text(3)} for _ in range(r.randint(0, 4))]])}
        if role == 'assistant':
            if r.random() < .5: m['reasoning_content'] = text()
            if r.random() < .5:
                m['tool_calls'] = [{'id': f'call_{r.randint(0, 5)}', 'function': {'name': name(), 'arguments': {text(1): value() for _ in range(r.randint(0, 3))}}} for _ in range(r.randint(1, 4))]
                ids += [c['id'] for c in m['tool_calls']]
        if role == 'tool': m['tool_call_id'] = r.choice(ids)
        messages.append(m)
    effort, generate = r.choice(['xhigh', 'high', 'medium', 'low']), r.random() < .7
    done, _ = render_jinja_template([messages], tools=tools or None, chat_template=official.template, add_generation_prompt=generate, bos_token='<|begin_of_text|>', reasoning_effort=effort, current_date=None)
    want.append(official.encode(done[0]))
    put(effort); put(int(generate)); put(1); put_id(None); put(len(tools))
    for t in tools: put(json.dumps(t, ensure_ascii=False, separators=(',', ':')))   # as the server gives them
    put(len(messages))
    for m in messages:
        c = m['content']; parts = [c] if isinstance(c, str) else [p['text'] for p in c]
        put(m['role']); put(len(parts))
        for p in parts: put(p)
        put(m.get('reasoning_content', '')); put_id(m.get('tool_call_id')); calls = m.get('tool_calls', []); put(len(calls))
        for c in calls:
            a = c['function']['arguments']; put_id(c['id']); put(c['function']['name']); put(dump(a)); put(len(a))
            for k, v in a.items(): put(k); put(v if isinstance(v, str) else dump(v))
with tempfile.NamedTemporaryFile(dir='/dev/shm') as f:
    f.write(out); f.flush()
    lines = subprocess.run([program, model, f.name, 'muse-glimmer'], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
assert len(lines) == count, (len(lines), count)
wrong = [i for i, (a, b) in enumerate(zip(lines, want)) if list(map(int, a.split())) != b]
print(f'{count} conversations, {sum(map(len, want))} tokens, {len(wrong)} differ from the template')
if wrong:
    i = min(wrong, key=lambda i: len(want[i])); ours = list(map(int, lines[i].split())); at = next((n for n, (a, b) in enumerate(zip(ours, want[i])) if a != b), min(len(ours), len(want[i])))
    print('from token', at); print('ours:    ', repr(official.text(ours[max(0, at - 5):at + 60])), ours[at:at + 8]); print('template:', repr(official.text(want[i][max(0, at - 5):at + 60])), want[i][at:at + 8])
sys.exit(bool(wrong))

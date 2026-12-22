#!/usr/bin/env python3
"""Compares engine/chat with the template in NemoChonk's GGUF, which mirrors mistral_common, on random conversations. Text that
looks like a mark is hidden from the template, and has to stay text. Usage: check_chat_nemochonk.py TURNS_PROGRAM MODEL_SHARD [COUNT]"""
import json, os, random, re, subprocess, sys, tempfile
from jinja2.sandbox import ImmutableSandboxedEnvironment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference')); import tekken
program, model = sys.argv[1:3]; count = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
official = tekken.load(model); r = random.Random(12)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)  # as transformers sets it up
env.filters['tojson'] = lambda x: json.dumps(x, ensure_ascii=False)
def fail(text): raise ValueError(text)
env.globals['raise_exception'] = fail; template = env.from_string(official.template)
HIDE = str.maketrans({'[': '\ue000', '<': '\ue001'}); SHOW = str.maketrans({'\ue000': '[', '\ue001': '<'})
def hidden(x): return x.translate(HIDE) if isinstance(x, str) else [hidden(y) for y in x] if isinstance(x, list) else {hidden(k): hidden(v) for k, v in x.items()} if isinstance(x, dict) else x
marks = re.compile('(' + '|'.join(re.escape(m) for m in sorted(tekken.CONTROLS, key=len, reverse=True)) + ')')
def tokens(text):
    out = []
    for i, piece in enumerate(marks.split(text)): out += [official.encode_single_token(piece)] if i % 2 else official.encode_ordinary(piece.translate(SHOW))
    return out
PIECES = ['Hello', ' world', '\n', '\n\n', ' ', '   ', '\t', '\u3000', '[INST]', '[/INST]', '</s>', '[THINK]', '[/THINK]', '[TOOL_CALLS]', '[ARGS]{}', '<__media_', '__>', 'é', '漢字', '🙂',
          '42', '3.14159', "it's", '{"a": 1}', '  def f(x):\n    return x', 'HTTPServer', 'Привет', '/']
def text(most=8): return ''.join(r.choice(PIECES) for _ in range(r.randint(0, most)))
def value(): return r.choice([text(), r.randint(-9, 999), 1.5, True, None, [1, 'é'], {'k': text(2)}])
out = bytearray(); want = []
def put(x): x = str(x).encode(); out.extend(len(x).to_bytes(4, 'little') + x)
def put_id(x): put(int(x is not None)); x is None or put(x)
dump = lambda x: json.dumps(x, ensure_ascii=False)
for _ in range(count):
    tools = [{'type': 'function', 'function': {'name': text(2), 'description': text(), 'parameters': {'type': 'object', 'properties': {text(1): {'type': 'string'}}}}} for _ in range(r.choice([0, 0, 1, 3]))]
    messages, ids, used = [], [], set()
    for _ in range(r.randint(0, 8)):
        role = r.choice(['system', 'user', 'user', 'assistant', 'assistant', 'tool', 'tool']); m = {'role': role}
        m['content'] = r.choice([text(), text(), None, [{'type': 'text', 'text': text(3)} for _ in range(r.randint(0, 4))]])
        if role == 'assistant':
            if r.random() < .4: m['reasoning_content'] = text()
            if r.random() < .6:
                m['tool_calls'] = []
                for _ in range(r.randint(1, 4)):
                    c = {'function': {'name': text(2), 'arguments': r.choice([dump, lambda x: x])({text(1): value() for _ in range(r.randint(0, 3))})}}
                    if r.random() < .9: c['id'] = f'call_{r.randint(0, 5)}'
                    m['tool_calls'].append(c)
                # An id belongs to one call. If two calls share one, the template writes the result twice, and ours once on purpose.
                ids = []
                for c in m['tool_calls']:
                    if c.get('id') in used: del c['id']
                    elif 'id' in c: ids.append(c['id']); used.add(c['id'])
        if role == 'tool' and r.random() < .9: m['tool_call_id'] = r.choice(ids) if ids and r.random() < .9 else 'call_9'
        messages.append(m)
    effort, schema = r.choice(['max', 'high', 'low']), {'type': 'object', 'title': text(2)} if r.random() < .2 else None
    more = {} if schema is None else {'json_schema': hidden(schema)}
    want.append(tokens(template.render(messages=hidden(messages), tools=hidden(tools), bos_token='<s>', eos_token='</s>', reasoning_effort=effort, **more)))
    put(effort); put(1); put(1); put_id(None if schema is None else dump(schema)); put(len(tools))
    for t in tools: put(dump(t))
    put(len(messages))
    for m in messages:
        c = m['content']; parts = [] if c is None else [c] if isinstance(c, str) else [p['text'] for p in c]
        put(m['role']); put(len(parts))
        for p in parts: put(p)
        put(m.get('reasoning_content', '')); put_id(m.get('tool_call_id')); calls = m.get('tool_calls', []); put(len(calls))
        for c in calls:
            a = c['function']['arguments']; put_id(c.get('id')); put(c['function']['name']); put(a if isinstance(a, str) else dump(a)); put(0)
with tempfile.NamedTemporaryFile(dir='/dev/shm') as f:
    f.write(out); f.flush()
    lines = subprocess.run([program, model, f.name, 'nemochonk'], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
assert len(lines) == count, (len(lines), count)
wrong = [i for i, (a, b) in enumerate(zip(lines, want)) if list(map(int, a.split())) != b]
print(f'{count} conversations, {sum(map(len, want))} tokens, {len(wrong)} differ from the template')
if wrong:
    i = min(wrong, key=lambda i: len(want[i])); print('ours:    ', repr(official.decode(list(map(int, lines[i].split()))))); print('template:', repr(official.decode(want[i])))
sys.exit(bool(wrong))

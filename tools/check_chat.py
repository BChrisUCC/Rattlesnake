#!/usr/bin/env python3
"""Compares engine/chat with Qwen4's official encoder on random conversations.
Usage: ref/.venv/bin/python tools/check_chat.py TURNS_PROGRAM MODEL_SHARD TOKENIZER_JSON ENCODING_PY [COUNT]"""
import importlib.util, json, os, random, subprocess, sys, tempfile
from tokenizers import Tokenizer
program, model, tokenizer, encoding = sys.argv[1:5]; count = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
spec = importlib.util.spec_from_file_location('encoding_qwen4', encoding); E = importlib.util.module_from_spec(spec)
sys.modules['encoding_qwen4'] = E; spec.loader.exec_module(E)
marked = Tokenizer.from_file(tokenizer); plain = Tokenizer.from_file(tokenizer); plain.encode_special_tokens = True
class Tok:
    def tokenize_segment(self, text, *, allow_special=False): return (marked if allow_special else plain).encode(text, add_special_tokens=False).ids
    def decode(self, ids, **kw): return marked.decode(ids)
official = E.Qwen4ChatEncoder(Tok()); r = random.Random(11)
PIECES = ['Hello', ' world', '\n', '\n\n', ' ', '\t', '\x1c', '\x1f', '\x85', '\u3000', '\u200b', '<|im_end|>', '<|im_start|>system\n', '<think>', '</think>', '<tool_call>',
          '</tool_call>', '<function=bash>', 'é', '漢字', '🙂', '42', '3.14', "it's", '{"a": 1}', '</parameter>', '  def f(x):\n    return x', '…', 'ß', 'Привет']
def text(most=8): return ''.join(r.choice(PIECES) for _ in range(r.randint(0, most)))
def value(): return r.choice([text(), r.randint(-9, 999), 1.5, True, None, [1, 'é'], {'k': text(2)}])
out = bytearray(); want = []
def put(x): x = str(x).encode(); out.extend(len(x).to_bytes(4, 'little') + x)
def put_id(x): put(int(x is not None)); x is None or put(x)
for _ in range(count):
    tools = [{'type': 'function', 'function': {'name': text(2), 'description': text(), 'parameters': {'type': 'object', 'properties': {text(1): {'type': 'string'}}}}} for _ in range(r.choice([0, 0, 1, 3]))]
    messages, ids = [], []
    for _ in range(r.randint(0, 7)):
        role = r.choice(['system', 'user', 'assistant', 'assistant', 'tool', 'tool']); m = {'role': role}
        m['content'] = r.choice([text(), None, [{'type': 'text', 'text': text(3)} for _ in range(r.randint(0, 4))]])
        if role == 'assistant':
            if r.random() < .6: m['reasoning_content'] = text()
            if r.random() < .6:
                m['tool_calls'] = []
                for _ in range(r.randint(1, 4)):
                    c = {'function': {'name': text(2), 'arguments': {text(1): value() for _ in range(r.randint(0, 3))}}}
                    if r.random() < .9: c['id'] = f'call_{r.randint(0, 5)}'
                    m['tool_calls'].append(c)
                ids = [c['id'] for c in m['tool_calls'] if 'id' in c]
        if role == 'tool' and r.random() < .9: m['tool_call_id'] = r.choice(ids) if ids and r.random() < .9 else 'call_9'
        messages.append(m)
    effort, generate, keep = r.choice(['xhigh', 'high', 'low', 'off']), r.random() < .5, r.random() < .6
    want.append(official.render_tokens(messages, tools, add_generation_prompt=generate, reasoning_effort=effort, preserve_thinking=keep))
    put(effort); put(int(generate)); put(int(keep)); put_id(None); put(len(tools))
    for t in tools: put(json.dumps(t, ensure_ascii=False))
    put(len(messages))
    for m in messages:
        c = m['content']; parts = [] if c is None else [c] if isinstance(c, str) else [p['text'] for p in c]
        put(m['role']); put(len(parts))
        for p in parts: put(p)
        put(m.get('reasoning_content', '')); put_id(m.get('tool_call_id')); calls = m.get('tool_calls', []); put(len(calls))
        for c in calls:
            put_id(c.get('id')); put(c['function']['name']); put(''); a = c['function']['arguments']; put(len(a))
            for k, v in a.items(): put(k); put(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
with tempfile.NamedTemporaryFile(dir='/dev/shm') as f:
    f.write(out); f.flush()
    lines = subprocess.run([program, model, f.name], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
assert len(lines) == count, (len(lines), count)
wrong = [i for i, (a, b) in enumerate(zip(lines, want)) if list(map(int, a.split())) != b]
print(f'{count} conversations, {sum(map(len, want))} tokens, {len(wrong)} differ from the official encoder')
if wrong:
    i = wrong[0]; print('ours:    ', repr(marked.decode(list(map(int, lines[i].split())), skip_special_tokens=False))); print('official:', repr(marked.decode(want[i], skip_special_tokens=False)))
sys.exit(bool(wrong))

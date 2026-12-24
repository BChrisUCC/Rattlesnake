#!/usr/bin/env python3
"""check_shapes.py PROGRAM MODEL [OPTIONS]: starts the server and asks for answers of a fixed shape in every form it knows. Each answer has to
fit its shape, at temperature 0 and 1, whole and streamed. Then it measures the writing speed with and without a schema."""
import http.client, json, re, subprocess, sys, threading, time
from json_schema import valid
PORT = 8098; bad = 0; log = []; begun = time.time()
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def ask(path, body):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600); c.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse(); return r.status, r.read().decode()
def user(text): return [{'role': 'user', 'content': text}]
def parts(path, body):
    "The events of a stream, each with the time it came."
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600); c.request('POST', path, json.dumps(dict(body, stream=True)), {'Content-Type': 'application/json'}); r = c.getresponse(); out = []
    for line in r:
        if line.startswith(b'data: {'): out.append((time.time(), json.loads(line[6:])))
    return out
def fits(schema):
    def test(text):
        try: return valid(schema, json.loads(text), schema)
        except ValueError: return False
    return test
def of(properties, **more): return dict(type='object', properties=properties, required=list(properties), additionalProperties=False, **more)
S = dict(type='string')
person = of(dict(name=dict(S, minLength=1, maxLength=30), age=dict(type='integer', minimum=0, maximum=120), job=dict(enum=['doctor', 'teacher', 'pilot']), languages=dict(type='array', items=S, minItems=2, maxItems=3), score=dict(type='number', exclusiveMinimum=0, maximum=1), married=dict(type=['boolean', 'null'])))
tree = {'$ref': '#/$defs/node', '$defs': dict(node=of(dict(name=dict(S, maxLength=20), children=dict(type='array', maxItems=2, items={'$ref': '#/$defs/node'}))))}
date = r'(19|20)\d{2}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])'
rules = 'root ::= item{3,8}\nitem ::= "- " [A-Z] [a-z]+ (" " [a-z]+){0,3} "\\n"\n'
tag = dict(type='structural_tag', structures=[dict(begin='<city>', schema=of(dict(name=S, people=dict(type='integer', minimum=0))), end='</city>')], triggers=['<city>'])
def tagged(text): return all(fits(tag['structures'][0]['schema'])(own) for own in re.findall(r'<city>(.*?)</city>', text, re.S)) and text.count('<city>') == text.count('</city>')
def by_schema(name, schema): return dict(response_format=dict(type='json_schema', json_schema=dict(name=name, strict=True, schema=schema)))
who = 'Invent a person. Give the name, the age, the job, the languages, a score and whether they are married.'
chat = [  # name, prompt, fields, whether the answer fits
    ('response_format json_schema', who, by_schema('person', person), fits(person)),
    ('a recursive schema', 'Draw a small family tree as JSON.', by_schema('tree', tree), fits(tree)),
    ('json_object', 'Three facts about Rome as JSON.', dict(response_format=dict(type='json_object')), lambda t: isinstance(json.loads(t), dict)),
    ('guided_json', who + ' Write prose, not JSON.', dict(guided_json=person), fits(person)),
    ('guided_regex', 'When did the Berlin wall fall?', dict(guided_regex=date), lambda t: re.fullmatch(date, t)),
    ('guided_choice', 'Is the sky green?', dict(guided_choice=['yes', 'no', 'maybe so']), lambda t: t in ('yes', 'no', 'maybe so')),
    ('grammar', 'A shopping list for pancakes.', dict(grammar=rules), lambda t: re.fullmatch(r'(- [A-Z][a-z]+( [a-z]+){0,3}\n){3,8}', t)),
    ('structural_tag', 'Name two cities. Write each one as <city>{"name": ..., "people": ...}</city> in a sentence.', dict(response_format=tag), tagged),
]
server = subprocess.Popen(sys.argv[1:2] + ['-m', sys.argv[2], '--serve', '--port', str(PORT)] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
        time.sleep(.2)
    print(f'loaded after {time.time() - begun:.0f} s', flush=True)
    own = dict(max_tokens=400, thinking_token_budget=40)
    for name, prompt, more, fit in chat:
        for heat in (0, 1):
            s, t = ask('/v1/chat/completions', dict(own, messages=user(prompt), temperature=heat, seed=7, **more)); a = json.loads(t)
            text = a['choices'][0]['message']['content'] if s == 200 else ''
            try: ok = s == 200 and bool(text) and (a['choices'][0]['finish_reason'] == 'length' or bool(fit(text)))
            except ValueError: ok = False
            check(f'{name}, temperature {heat}: {json.dumps(text, ensure_ascii=False)[:110]}', ok, t)
            if heat == 0 and s == 200:
                whole, end = text, a['choices'][0]['finish_reason']
                if end == 'length': check(f'{name}: ended by itself', False, t)
        if name in ('response_format json_schema', 'grammar'):
            got = ''.join(c['delta'].get('content') or '' for _, e in parts('/v1/chat/completions', dict(own, messages=user(prompt), temperature=0, seed=7, **more)) for c in e['choices'])
            check(f'{name}: the stream gives the same', got == whole, (got, whole))
    s, t = ask('/v1/messages', dict(max_tokens=700, thinking=dict(type='enabled', budget_tokens=60), messages=user(who), output_config=dict(format=dict(type='json_schema', schema=person)))); a = json.loads(t)
    check('messages output_config.format', s == 200 and fits(person)(''.join(b.get('text', '') for b in a['content'])), t)
    s, t = ask('/v1/responses', dict(max_output_tokens=2000, reasoning=dict(effort='low'), input=who, text=dict(format=dict(type='json_schema', name='person', schema=person)))); a = json.loads(t)
    check('responses text.format', s == 200 and fits(person)(''.join(c['text'] for i in a['output'] if i['type'] == 'message' for c in i['content'])), t)
    s, t = ask('/v1/completions', dict(max_tokens=300, prompt='A person as JSON: ', temperature=1, seed=3, json_schema=person)); check('completions json_schema', s == 200 and fits(person)(json.loads(t)['choices'][0]['text']), t)
    s, t = ask('/v1/chat/completions', dict(messages=user(who), max_tokens=60, thinking_token_budget=40, temperature=0, **by_schema('person', person))); a = json.loads(t)
    check('a cut answer says so', s == 200 and a['choices'][0]['finish_reason'] == 'length', t)
    tools = [dict(type='function', function=dict(name='weather', description='The weather in a city', parameters=of(dict(city=S))))]; report = of(dict(city=S, answer=S))
    for prompt, choice, wants in [('What is the weather in Rome? Use the tool.', 'auto', 'either'), ('What is the weather in Rome?', 'required', 'call'), ('Say hello to Rome.', 'none', 'answer')]:
        s, t = ask('/v1/chat/completions', dict(own, messages=user(prompt), tools=tools, tool_choice=choice, temperature=0, **by_schema('report', report))); m = json.loads(t)['choices'][0]['message'] if s == 200 else {}
        calls = m.get('tool_calls') or []; ok = bool(calls) and all(fits(tools[0]['function']['parameters'])(c['function']['arguments']) for c in calls) if calls else fits(report)(m.get('content') or '')
        check(f'tools and a schema, {choice}: {"a call" if calls else "an answer"}', ok and (wants == 'either' or wants == ('call' if calls else 'answer')), t)
    for name, more, word in [('two shapes', dict(guided_regex='a', grammar='root ::= "a"'), 'together'), ('multipleOf', by_schema('x', of(dict(a=dict(type='integer', multipleOf=3)))), 'multipleOf'), ('uniqueItems', by_schema('x', dict(type='array', uniqueItems=True)), 'uniqueItems'),
                             ('an address elsewhere', by_schema('x', {'$ref': 'https://example.com/a'}), 'ref'), ('left recursion', dict(grammar='root ::= root "a"'), 'grammar'), ('an unknown rule', dict(grammar='root ::= b'), 'grammar'), ('a broken pattern', dict(guided_regex='(a'), 'regex')]:
        s, t = ask('/v1/chat/completions', dict(messages=user('Hi'), max_tokens=1, **more)); check(f'refuses {name}', s == 400 and word in json.loads(t)['error']['message'], (s, t))
    # The same prompt with and without a schema, so that both write much the same JSON. The schema's cost is the difference for each token.
    items = dict(type='array', minItems=15, maxItems=15, items=of(dict(number=dict(type='integer'), word=S, meaning=S)))
    prompt = user('Write a JSON array of 15 objects with the fields number, word and meaning, about words of the sea. Compact JSON on one line, and nothing else.')
    ask('/v1/chat/completions', dict(own, messages=prompt, temperature=0, max_tokens=1))
    for name, more in [('plain', {}), ('schema', by_schema('words', items)), ('plain again', {}), ('schema again', by_schema('words', items))]:
        got = [(at, c['delta']['content']) for at, e in parts('/v1/chat/completions', dict(own, messages=prompt, temperature=0, logprobs=False, stream_options=dict(include_usage=True), **more)) for c in e['choices'] if c['delta'].get('content')]
        print(f'speed, {name}: {(len(got) - 1) / (got[-1][0] - got[0][0]):.1f} pieces/s over {len(got)} pieces', flush=True)
finally:
    server.terminate(); server.wait()
print(f'{time.time() - begun:.0f} s in all'); print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

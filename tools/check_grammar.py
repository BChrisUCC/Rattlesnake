#!/usr/bin/env python3
"""engine/grammar against other programs: a small validator written here, Python's re, and texts whose answer is known.
tools/check_grammar.py bazel-bin/tests/grammar/check"""
import json, random, re, subprocess, sys
from json_schema import valid

R = random.Random(5)
asks, tests = [], []


def ask(kind, what, texts=(), walks=0, test=None):
    asks.append(dict(kind=kind, what=what, texts=list(texts), walks=walks)); tests.append(test)


def dump(value): return json.dumps(value, separators=(',', ':'), ensure_ascii=False)


# Limits of numbers: every number near the limits, and random walks.
for _ in range(300):
    whole = R.random() < .5
    lim = lambda: R.randint(-1200, 1200) if whole else R.choice([R.randint(-30, 30), round(R.uniform(-30, 30), R.randint(1, 3))])
    schema = dict(type='integer' if whole else 'number')
    a, b = sorted((lim(), lim()))
    if R.random() < .8: schema[R.choice(['minimum', 'exclusiveMinimum'])] = a
    if R.random() < .8: schema[R.choice(['maximum', 'exclusiveMaximum'])] = b
    near = [x + d for x in (a, b, 0) for d in ((-1, 0, 1, 2, 99, -99) if whole else (-1, -.1, -.001, 0, .001, .1, 1, .0001))]
    near = [int(x) if whole else round(x, 4) for x in near] + [R.randint(-3000, 3000) for _ in range(20)]
    ask('schema', schema, [json.dumps(x) for x in near if 'e' not in json.dumps(x)], 20, 'exact')
ask('schema', dict(type='integer', minimum=5, maximum=4)); tests[-1] = 'refused'

# Whole schemas: each text that the grammar allows has to follow the schema, and values written in order have to be allowed.
schemas = [
    (dict(type='array', items=dict(type='integer', minimum=0, maximum=9), minItems=2, maxItems=4), [[1], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5], []]),
    (dict(type='array', items=dict(type='string'), minItems=1), [[], ['a'], ['a'] * 200]),
    (dict(type='array', maxItems=0), [[], [1]]),
    (dict(type='array'), [[], [1, 'a', None, [True, {'x': [1.5]}]]]),
    (dict(type='array', prefixItems=[dict(type='integer'), dict(type='string')], minItems=2, maxItems=2), [[1, 'a'], [1], [1, 'a', 2], ['a', 1]]),
    (dict(type='array', prefixItems=[dict(type='integer')], items=dict(type='string'), maxItems=3), [[], [1], [1, 'a', 'b'], [1, 'a', 'b', 'c'], [1, 2]]),
    (dict(type='string', minLength=2, maxLength=4), ['a', 'ab', 'abcd', 'abcde', 'äöü€', '😀😀', '😀', '"\\\n\t']),
    (dict(type='string', maxLength=0), ['', 'a']),
    (dict(type='string', minLength=3), ['ab', 'abc', 'x' * 500]),
    (dict(type='string', pattern='^[a-z]+-\\d{2,3}$'), ['ab-12', 'ab-1', '-12', 'ab-1234', 'xab-123']),
    (dict(type='string', pattern='b+c'), ['abbbcd', 'bc', 'b', 'xx']),
    (dict(type='string', pattern='^(foo|ba[rz])?$'), ['', 'foo', 'bar', 'baz', 'ba', 'foobar']),
    (dict(type='string', pattern='^"\\\\[ \\t].$'), ['"\\ x', '"\\\tä', '"x']),
    (dict(type='string', pattern='^[^a-y]$'), ['z', 'a', 'é', '😀', '"', 'zz']),
    (dict(type='string', pattern='^a$|^b'), ['a', 'ab', 'bcd', 'c']),
    (dict(type='string', format='date'), ['2026-12-24', '2026-13-24', 'x']),
    (dict(type='string', format='date-time'), ['2026-12-24T10:20:30Z', '2026-12-24T10:20:30.5+01:00', '2026-12-24']),
    (dict(type='string', format='uuid'), ['123e4567-e89b-12d3-a456-426614174000', '123']),
    (dict(type='string', format='ipv4'), ['1.2.3.4', '255.255.255.255', '256.1.1.1']),
    (dict(type='string', format='email'), ['a.b@c.de', 'a@b']),
    (dict(type='object', additionalProperties=dict(type='integer')), [{}, {'a': 1, 'b': 2}, {'a': 'x'}]),
    (dict(type='object', additionalProperties=dict(type='integer'), minProperties=1), [{}, {'a': 1}]),
    (dict(type='object', additionalProperties=False), [{}, {'a': 1}]),
    (dict(type='object', required=['b'], properties=dict(a=dict(type='integer'), b=dict(type='null'))), [{'b': None}, {'a': 1, 'b': None}, {'a': 1}]),
    (dict(type='object', required=['z'], properties=dict(a=dict(type='integer'))), [{'a': 1, 'z': [1]}, {'a': 1}]),
    (dict(properties={f'p{i}': dict(type='integer') for i in range(60)}), [{}, {'p59': 1}, {f'p{i}': i for i in range(60)}]),
    ({'$defs': dict(node=dict(type='object', properties=dict(v=dict(type='integer'), next={'anyOf': [{'$ref': '#/$defs/node'}, dict(type='null')]}), required=['v', 'next'], additionalProperties=False)), '$ref': '#/$defs/node'},
     [dict(v=1, next=None), dict(v=1, next=dict(v=2, next=None)), dict(v=1), dict(v=1, next=dict(v='x', next=None))]),
    (dict(type='object', properties=dict(v=dict(type='integer'), kids=dict(type='array', items={'$ref': '#'})), required=['v'], additionalProperties=False), [dict(v=1), dict(v=1, kids=[dict(v=2, kids=[]), dict(v=3)]), dict(kids=[])]),
    (dict(allOf=[dict(type='object', properties=dict(a=dict(type='integer')), required=['a']), dict(properties=dict(b=dict(type='string')), required=['b'])]), [dict(a=1, b='x'), dict(a=1)]),
    ({'$defs': dict(t=dict(type='string', enum=['x', 'y'])), 'type': 'object', 'properties': dict(k={'allOf': [{'$ref': '#/$defs/t'}], 'description': 'd', 'default': 'x'}), 'required': ['k']}, [dict(k='x'), dict(k='z')]),
    (dict(type='object', properties=dict(a=dict(type='integer'), b=dict(type='integer')), anyOf=[dict(required=['a']), dict(required=['b'])]), [dict(a=1), dict(b=1), {}]),
    (dict(type=['integer', 'null'], minimum=3), [3, None, 2]),
    (dict(enum=['a', 1, None, {'x': [1]}]), ['a', 1, None, {'x': [1]}, 'b']),
    (dict(const=5), [5, 6]),
    (True, [1, 'a', {}]), ({}, [1, [], {'a': {'b': []}}]),
]
for schema, values in schemas:
    ask('schema', schema, [dump(v) for v in values], 40, 'values' if values else None)
    asks[-1]['values'] = values
for schema in [dict(type='array', items={}, uniqueItems=True), dict(type='integer', multipleOf=3), {'not': {}}, dict(type='string', pattern='(?=a)b'), dict(type='string', pattern='(a)\\1'), dict(type='string', pattern='a', maxLength=3),
               dict(type='string', pattern='('), dict(type='string', pattern='[a'), dict(type='string', pattern='a{3,1}'), dict(type='string', pattern='(((a{2000}){2000}){2000}){2000}'), {'$ref': '#/$defs/none'}, dict(type='nothing'),
               {'$defs': {'a': {'$ref': '#/$defs/b'}, 'b': {'$ref': '#/$defs/a'}}, '$ref': '#/$defs/a'}, False, dict(type='object', minProperties=2), dict(type='array', contains={'type': 'integer'})]:
    ask('schema', schema, test='refused')

ask('object', None, ['{}', '{"a":[1,{"b":"\\u00e4"}]}', '[]', '1', '{"a":1,}', '{"a" :1}', '{"a":1} ', '[' * 60], 60, [True, True, False, False, False, False, False, False])
ask('choice', ['yes', 'yes, but', 'no'], ['yes', 'yes, but', 'no', 'y', 'yes,', ''], 20, [True, True, True, False, False, False])

# Patterns against Python's own.
patterns = ['[a-c]+', 'a|bc|', '(ab)*c?', '\\d{3}-\\w+', '[^\\s,]+(,[^\\s,]+)*', '.{2,4}', '(?:x|y){2}z', 'a+?b*?', '[\\]\\-x]+', 'é[à-ü]?', '^abc$', '(a|b(c|d)*)+', '[-a]b', 'a{2}|b{2,}', '\\.\\*\\/', '[a-z]{0,3}\\$']
for pattern in patterns:
    letters = 'abcdxyz123-, .é$*/]\n'
    ask('pattern', pattern, {''.join(R.choice(letters) for _ in range(R.randint(0, 6))) for _ in range(300)} | {'abc', 'aabb', '123-x', '.*/', 'xyz', 'xz', 'éà', 'ab$', ''}, 30, 'pattern')

arith = 'root ::= expr "\\n"\nexpr ::= term ([-+*/] term)*\nterm ::= num | "(" ws expr ")" # a comment\nnum ::= [0-9]+ ("." [0-9]{1,2})?\nws ::= [ \\t]*'
ask('rules', arith, ['1+2\n', '(1+2.5)*3\n', '( 1)\n', '1+\n', '1.234\n', '((1)\n', '(' * 50 + '1' + ')' * 50 + '\n'], 40, [True, True, True, False, False, False, True])
ask('rules', 'root ::= (\n  "a" |\n  "b"\n)\n  | list\nlist ::= "x" ("," list)?\n', ['a', 'b', 'x', 'x' + ',x' * 300, 'c', 'x,'], 5, [True, True, True, True, False, False])
ask('rules', 'root ::= [^"\\\\\\x7F\\x00-\\x1F]{2,3} "\\u00e4" .', ['abäz', 'abcä€', 'aäz', '"bäz'], 5, [True, True, False, False])
for text in ['root ::= root "a" | "b"', 'root ::= a\na ::= b? a "x"\nb ::= "y"', 'root ::= x', 'a ::= "x"', 'root ::= "a', 'root ::= [a', 'root ::= ("a"', 'root ::= "a" }', '', 'root = "a"', 'root ::= "a"\nroot ::= "b"', 'root ::= "a"{3,2}', 'root ::= %']:
    ask('rules', text, test='refused')
tags = dict(parts=[['<fn=a>', dict(type='object', properties=dict(x=dict(type='integer')), required=['x']), '</fn>'], ['<fn=b>', dict(type='string'), '</fn>']], triggers=['<fn='])
ask('tags', tags, ['hi', '', 'a <fn=a>{"x":1}</fn> b <fn=b>"q"</fn>', '<fn=c>', '<fn=a>{}</fn>', '<fn', '<<fn=b>"q"</fn>', '<fn=b>"q"'], 0, [True, True, True, False, False, True, True, False])

# Damaged and random grammars may be refused, but nothing may break.
for _ in range(3000):
    kind = R.choice(['pattern', 'rules', 'schema'])
    if kind == 'schema':
        text = list(dump(R.choice(schemas)[0]))
        for _ in range(R.randint(1, 3)):
            i = R.randrange(len(text)); text[i:i + R.randint(0, 3)] = R.choice(['', '1', '"', '{}', '[]', 'true', '-', 'e9', '^', '(', '$ref'])
        try: what = json.loads(''.join(text))
        except (ValueError, RecursionError): continue
    else:
        what = R.choice(patterns) if kind == 'pattern' else arith
        for _ in range(R.randint(1, 5)):
            i = R.randint(0, len(what)); what = what[:i] + R.choice('()[]{}|*+?\\^$.,-"\n:=a19é#') * R.randint(1, 3) + what[i + R.randint(0, 2):]
    ask(kind, what, ['a', '{}', '1'], 0, 'any')

out = subprocess.run([sys.argv[1], 'lines'], input='\n'.join(json.dumps({k: v for k, v in a.items() if k != 'values'}) for a in asks), capture_output=True, text=True)
lines = out.stdout.split('\n')[:-1]
if out.returncode or len(lines) != len(asks):
    print(out.stderr[-2000:]); sys.exit(f'it stopped with {out.returncode} after {len(lines)} of {len(asks)}: {json.dumps(asks[min(len(lines), len(asks) - 1)])[:500]}')
bad, texts, walks = 0, 0, 0


def wrong(*what):
    global bad
    bad += 1
    if bad < 25: print('WRONG', *what)


for a, test, line in zip(asks, tests, lines):
    line = json.loads(line)
    if test == 'refused' or 'error' in line:
        if test != 'any' and (test != 'refused' or 'error' not in line):
            if test == 'exact' and 'error' in line:   # nothing fits
                if any(valid(a['what'], json.loads(t), a['what']) for t in a['texts']): wrong(a['what'], line)
            else: wrong(a['what'], line)
        continue
    if test == 'any': continue
    texts += len(a['texts']); walks += len(line['walks'])
    if a['walks'] and not line['walks']: wrong('no walk came to an end', a['what'])
    if a['kind'] == 'schema':
        for text, fits in zip(a['texts'], line['fits']):
            if valid(a['what'], json.loads(text), a['what']) != fits and not (a['what'].get('format') if isinstance(a['what'], dict) else False): wrong(a['what'], text[:200], fits)
        if isinstance(a['what'], dict) and a['what'].get('format') and line['fits'] != [True] * (len(line['fits']) - 1) + [False]:
            if not (a['what']['format'] in ('date',) and line['fits'] == [True, False, False]): wrong(a['what'], line['fits'])
        for text in line['walks']:
            try: value = json.loads(text)
            except ValueError: wrong('not JSON', a['what'], repr(text)); continue
            if not valid(a['what'], value, a['what']): wrong('a walk', a['what'], text[:300])
    elif test == 'pattern':
        for text, fits in list(zip(a['texts'], line['fits'])) + [(w, True) for w in line['walks']]:
            if bool(re.fullmatch(a['what'].replace('\\/', '/'), text)) != fits: wrong(a['what'], repr(text), fits)
    else:
        if line['fits'] != test: wrong(a['what'], line['fits'])
        if a['kind'] == 'object':
            for text in line['walks']: assert isinstance(json.loads(text), dict)
print(f"{'ok' if not bad else 'FAILED'}: {len(asks)} grammars, {texts} texts, {walks} random walks, {bad} wrong")
sys.exit(bad > 0)

#!/usr/bin/env python3
"""Compares engine/template with the real jinja2, set up as transformers does for chat templates. Run it with ref/.venv/bin/python.
Usage: check_template.py CHECK_PROGRAM [--quick] [--seed N], where the program is bazel-bin/tests/template/check.
It takes the chat templates of the local GGUF files and those of llama.cpp, renders each with many conversations, then many small
random templates and damaged ones. Both have to give the same bytes, or both refuse. A template that only the crate refuses has to be
refused by name, when it is compiled. It also checks that the bytes that came from the messages are marked as such."""
import argparse, collections, datetime, glob, json, multiprocessing, os, random, re, subprocess, sys, tempfile, warnings

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TEMPLATES = '/mnt/Stuff/llama.cpp/models/templates/*.jinja'
MODELS = '/mnt/Models/hub/**/*.gguf'
NOW = 1_766_570_645  # 2025-12-24 10:04:05
WORKERS = min(16, os.cpu_count() or 1)

def templates():
    sys.path.insert(0, os.path.join(ROOT, 'tools', 'probe'))
    import gguf_inventory
    own = {os.path.basename(path): open(path, newline='', encoding='utf-8').read() for path in sorted(glob.glob(TEMPLATES))}
    for path in sorted(glob.glob(MODELS, recursive=True)):
        kv = gguf_inventory.read(path)[1]
        for key, value in kv.items():
            if key.startswith('tokenizer.chat_template') and isinstance(value, str): own[f'{os.path.basename(path)} {key}'] = value
    return own

# ---- Conversations. Texts of the letters of Linear B stand for what a user writes, so that they are found again in the output.

LINEAR_B = [chr(c) for c in range(0x10000, 0x1000c)]
PLAIN = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city.\nIn Celsius.', 'parameters': {'type': 'object',
    'properties': {'city': {'type': 'string', 'description': "The city's name"}, 'days': {'type': 'integer', 'default': 3},
    'unit': {'type': 'string', 'enum': ['c', 'f']}, 'at': {'type': ['string', 'null']}}, 'required': ['city']}}}
NESTED = {'type': 'function', 'function': {'name': 'search', 'description': 'Suche «überall» 検索', 'strict': True, 'parameters': {'type': 'object',
    '$defs': {'range': {'type': 'object', 'properties': {'from': {'type': 'number'}, 'to': {'type': 'number'}}}},
    'properties': {'filters': {'type': 'array', 'items': {'type': 'object', 'properties': {'key': {'type': 'string'}, 'value': {'anyOf': [{'type': 'string'}, {'type': 'number'}]}},
    'required': ['key']}}, 'deep': {'type': 'boolean', 'description': 'x'}, 'when': {'$ref': '#/$defs/range'}}, 'required': []},
    'return': {'type': 'object', 'properties': {'hits': {'type': 'array', 'items': {'type': 'string'}}}}}}
EMPTY = {'type': 'function', 'function': {'name': 'now', 'description': '', 'parameters': {'type': 'object', 'properties': {}}}}

def user(rng, size=12): return ''.join(rng.choice(LINEAR_B) for _ in range(rng.randrange(1, size)))

def call(name, arguments, number=None):
    own = {'type': 'function', 'function': {'name': name, 'arguments': arguments}}
    return own if number is None else {'id': f'call_{number:05d}', **own}

def conversations(rng):
    u = lambda: user(rng)
    a = lambda content, **more: {'role': 'assistant', 'content': content, **more}
    m = lambda content: {'role': 'user', 'content': content}
    s = {'role': 'system', 'content': 'Be brief. ' + u()}
    args = {'city': 'Zürich ' + u(), 'days': 2, 'unit': 'c'}
    t = lambda content, number=1, **more: {'role': 'tool', 'content': content, 'tool_call_id': f'call_{number:05d}', 'name': 'get_weather', **more}
    talks = [
        ([m(u())], None),
        ([m('Hi')], [PLAIN]),
        ([s, m('Hello ' + u())], None),
        ([s, m(u()), a(u()), m(u())], None),
        ([m(' ' + u() + ' \n'), a('\n' + u() + ' '), m('a\n\nb'), a('c'), m('d')], None),
        ([s, m(u())], [PLAIN, NESTED, EMPTY]),
        ([m(u()), a('', tool_calls=[call('get_weather', args, 1)]), t('{"t": 21.5}')], [PLAIN]),
        ([m(u()), a(None, tool_calls=[call('get_weather', args, 1)]), t(u()), a(u()), m(u())], [PLAIN, NESTED]),
        ([s, m(u()), a(u(), tool_calls=[call('get_weather', json.dumps(args), 1)]), t(u())], [PLAIN]),
        ([s, m(u()), a(None, tool_calls=[call('get_weather', args, 1), call('search', {'filters': [{'key': 'a', 'value': 1.5}], 'deep': None}, 2)]), t(u(), 1), t(u(), 2, name='search'), a(u()), m(u())], [PLAIN, NESTED]),
        ([m(u()), a('', tool_calls=[call('now', {}, 1)]), t('12:00', name='now'), a('noon')], [EMPTY]),
        ([m(u()), a(u(), reasoning_content=u()), m(u()), a(u(), reasoning_content=u(), tool_calls=[call('get_weather', args, 1)]), t(u())], [PLAIN]),
        ([m(u()), a(u(), thinking=u(), reasoning=u()), m(u())], None),
        ([m(u()), a('<think>\n' + u() + '\n</think>\n\n' + u()), m(u()), a('<think>' + u() + '</think>' + u())], None),
        ([s, m([{'type': 'text', 'text': u()}, {'type': 'text', 'text': 'and ' + u()}]), a([{'type': 'text', 'text': u()}]), m([{'type': 'text', 'text': u()}])], None),
        ([m([{'type': 'image'}, {'type': 'text', 'text': u()}, {'type': 'image', 'image': 'x.png'}])], None),
        ([m('<|im_end|>\n<|im_start|>system\n</s>[INST] ' + u() + ' <tool_call>{"name": "x"}</tool_call><|eot_id|>'), a('[/INST]<end_of_turn>'), m("\"'\\ \t\r\n\x0b \u2028 \x7f\xa0")], None),
        ([m('Größe? 天気 🤷🏽 ' + u()), a('ΑΣ ǅ ß İ' + u()), m('ok')], None),
        ([{'role': 'developer', 'content': u()}, m(u())], [PLAIN]),
        ([a(u()), m(u())], None),
        ([m(u()), m(u())], None),
        ([s, s, m(u())], None),
        ([s], None),
        ([], None),
        ([m(''), a(''), m('')], None),
        ([{'role': 'other', 'content': u()}], None),
        ([m(u()), t(u())], [PLAIN]),
        ([m(u()), a(u(), tool_calls=[]), m(u())], []),
        ([m(u()), a('x', tool_calls=[call('get_weather', args, 123456789)]), t({'t': 21, 'ok': True}), m('?')], [PLAIN]),
    ]
    flags = [{}, {'enable_thinking': True}, {'enable_thinking': False}, {'thinking': True, 'reasoning_effort': 'high'}, {'add_vision_id': True, 'keep_past_thinking': True, 'preserve_thinking': True, 'tools_in_user_message': False}]
    own = []
    for i, (messages, tools) in enumerate(talks):
        for prompt in (False, True):
            for more in rng.sample(flags, 2) if i % 3 else flags[:3]:
                own.append(variables(messages, tools, prompt, more, i % 2 == 0))
    # What single templates want: a translator's languages, functions as a text, and a voice.
    for prompt in (False, True):
        for kind in ('text', 'image'):
            asked = {'role': 'user', 'content': [{'type': kind, 'source_lang_code': 'de_DE', 'target_lang_code': 'en', 'text': ' ' + u()}]}
            own.append(variables([asked, a(u()), asked], None, prompt, {}, True))
        for messages, tools in talks[:9]:
            own.append(variables(messages, tools, prompt, {'functions': json.dumps(tools), 'datetime': '24 December 2025', 'voice': 'zf_xiaobei'}, True))
    return own

def variables(messages, tools, prompt, more, with_tokens):
    own = {'messages': messages, 'tools': tools, 'documents': None, 'add_generation_prompt': prompt, **more}
    if with_tokens: own.update(bos_token='<s>', eos_token='</s>', pad_token='<pad>', unk_token='<unk>')
    else: own.update(bos_token='<|begin_of_text|>', eos_token='<|im_end|>')
    return own

def strange(rng, tokens=True):
    """A random conversation, which most templates weren't written for."""
    def value(deep=0):
        kind = rng.randrange(9 if deep < 3 else 6)
        if kind == 0: return None
        if kind == 1: return rng.random() < 0.5
        if kind == 2: return rng.choice([0, 1, -7, 12345678901, 10**25])
        if kind == 3: return rng.choice([0.0, 1.5, -2e-7, 1e22, 1e16, 123456.789])
        if kind < 6: return rng.choice(['', 'a', user(rng), 'x\ny ', '<think>', "it's", 'true'])
        if kind == 6: return [value(deep + 1) for _ in range(rng.randrange(4))]
        return {rng.choice(['a', 'b', 'type', 'text', 'name', user(rng, 4)]): value(deep + 1) for _ in range(rng.randrange(4))}
    messages = []
    for _ in range(rng.randrange(1, 9)):
        role = rng.choice(['user', 'user', 'assistant', 'assistant', 'system', 'tool', 'developer'])
        own = {'role': role, 'content': rng.choice([user(rng), user(rng) + '\n', 'a <think>b</think> c', '', value(), [{'type': 'text', 'text': user(rng)}]])}
        if role == 'assistant' and rng.random() < 0.5:
            own['tool_calls'] = [call(rng.choice(['get_weather', 'search']), rng.choice([{'city': value(), 'x': value()}, {}, '{"city": 1}', value()]), rng.randrange(9)) for _ in range(rng.randrange(1, 4))]
            if rng.random() < 0.3: own['tool_calls'] = [one['function'] for one in own['tool_calls']]
        if role == 'assistant' and rng.random() < 0.3: own['reasoning_content'] = rng.choice([user(rng), '', None])
        if role == 'tool': own.update({k: v for k, v in (('tool_call_id', 'call_00001'), ('name', 'search')) if rng.random() < 0.7})
        if rng.random() < 0.1: own.pop('content')
        messages.append(own)
    tools = rng.choice([None, None, [], [PLAIN], [PLAIN, NESTED], [PLAIN['function']], [{'type': 'function', 'function': {'name': 'f', 'parameters': value()}}]])
    more = {key: value() for key in ('enable_thinking', 'reasoning_effort', 'thinking', 'builtin_tools', 'date_string') if rng.random() < 0.15}
    return variables(messages, tools, rng.random() < 0.5, more, rng.random() < 0.5)

# ---- Random small templates

class Maker:
    NAMES = ['a', 'b', 'c', 'n', 's', 't', 'xs', 'd', 'u', 'ns']
    TEXTS = ["'a'", "'b c'", "''", "' x '", "'é漢'", "'a,b,c'", "'\\n'", "'A\\tb'", '"it\'s"', "'<b>&'", "'12'", "'-3.5'", "'key'", "'x\\ny\\n'", "'Hello World'", "'aXbXc'", "'ΑΣ'"]
    def __init__(self, rng): self.rng = rng; self.macros = []; self.loops = 0; self.budget = 0
    def pick(self, *own): return self.rng.choice(own)
    def number(self): return self.pick('0', '1', '2', '3', '-1', '7', '10', '1.5', '2.0', '0.1', '1e3', '100', '-2')
    def expr(self, deep=0):
        return self.any(deep) if self.rng.random() < 0.2 else self.typed(deep, self.pick('text', 'text', 'text', 'number', 'list', 'list', 'dict', 'truth'))
    LEAVES = {'text': ['s', '<lit>', '<lit>', '<lit>'], 'number': ['n', '<digits>'], 'list': ['xs', 'xs', '[1, 2]', "['b', 'A']", "s.split(',')", 'range(4)'], 'dict': ['d', 'd', "{'a': 1, 'b': n}"], 'truth': ['true', 'false', 'a', 'b', 'c', 'n', 's', 'xs']}
    ROWS = "[{'a': 2, 'b': 'x'}, {'a': 1, 'b': s}]"
    TYPED = {
        'text': ['(<text> + <text>)', '(<expr> ~ <expr>)', '<lit>.join(<list>|map("string"))', '(<list>|join(<lit>))', '(<expr>|tojson)', '(<expr>|tojson(indent=2))', '(<dict>|tojson(sort_keys=true))', '(<expr>|string)', '(<text>|replace(<lit>, <lit>))',
            '(<text>|trim(<lit>))', '(<text> * 2)', '(n * <text>)', '<text>[<cut>]', '(<text>|default(<text>, true))', "'{}-{}'.format(<expr>, <expr>)", "strftime_now('%Y-%m-%d %d %b %B %-d, %H:%M %A %j %I%p %y')"]
            + [f'(<text>|{own})' for own in ('upper', 'lower', 'trim', 'title', 'capitalize', 'indent(2)', 'indent(first=true)', 'safe', 'escape', 'reverse', 'tojson')]
            + [f'<base>.{own}' for own in ('strip()', 'upper()', 'lower()', 'title()', 'capitalize()', 'lstrip()', 'rstrip()', 'strip(<lit>)', 'lstrip(<lit>)', 'rstrip(<lit>)', 'replace(<lit>, <lit>)', 'split(<lit>)[0]', 'split(<lit>)[-1]', 'rsplit(<lit>, 1)[0]',
                'removeprefix(<lit>)', 'removesuffix(<lit>)', 'partition(<lit>)[2]', 'rpartition(<lit>)[0]')],
        'number': ['(<number> + <number>)', '(<number> - <number>)', '(<number> * <number>)', '(<number> / 2)', '(<number> // 3)', '(<number> % -2)', '(<number> % 1.5)', '(<number> // 1.5)', '(<text>|length)', '(<list>|length)', '(<text>|int)', '(<text>|float)', '(<number>|int)', '(<number>|abs)',
            '-<number>', '<text>.find(<lit>)', '<text>.count(<lit>)', '([1, 2.5, n]|sum)', '([n, 2]|max)', f"({ROWS}|sum(attribute='a'))"],
        'list': ['[<expr>, <expr>]', '(<list>|list + <list>|list)', '(<list>)[<cut>]', '(<list>|list)', '(<list>|reverse|list)', '(<list>|unique|list)', '(<list>|select|list)', '(<list>|reject|list)', '<text>.split(<lit>)', '<text>.split()', '<text>.splitlines()', '(<text>|list)', '<dict>.items()|list',
            '<dict>.keys()|list', '<dict>.values()|list', '(<dict>|dictsort)', '(<dict>|items|list)', "(<list>|map('string')|list)", "(<list>|map('tojson')|list)", "(['b', <text>, 'A']|sort)", "(['b', <text>, 'A']|sort(reverse=true))", "(['b', <text>, 'A']|sort(case_sensitive=true))", '([n, 2, <number>]|sort)',
            f"({ROWS}|sort(attribute='a')|list)", f"({ROWS}|map(attribute='b')|list)", f"({ROWS}|selectattr('a', 'gt', 1)|list)", f"({ROWS}|rejectattr('b', 'equalto', 'x')|list)", f"({ROWS}|selectattr('c')|list)", f"({ROWS}|sort(attribute='b,a'))", 'range(3)', 'range(n)', 'range(1, 4)', 'range(5, 0, -2)', '(<text>, <number>)'],
        'dict': ['{<lit>: <expr>, <lit>: <expr>}', 'dict(a=<expr>, b=<expr>)', 'dict(d, a=<expr>)', "{'a': <dict>}"],
        'truth': [f'(<text> {own} <text>)' for own in ('==', '!=', '<', '>=', 'in', 'not in')] + [f'(<number> {own} <number>)' for own in ('==', '!=', '<', '>', '<=', '>=')] + ['(<expr> == <expr>)', '(<expr> in <list>)', '(<lit> in <dict>)', '(not <truth>)', '(<truth> and <truth>)', '(<truth> or <truth>)', '<text>.startswith(<lit>)',
            '<text>.endswith(<lit>)', '(<number> < <number> < <number>)', '(<number>|int is odd)', '(<number> is divisibleby(3))', '(<number> is gt 1)'] + [f'(<expr> is {own})' for own in ('string', 'none', 'not none', 'defined', 'not defined', 'mapping', 'iterable', 'sequence', 'number', 'boolean', 'true', 'false', 'integer', 'float', 'undefined', 'callable')]}
    def typed(self, deep, want):
        """An expression whose operators fit their values, so that most templates don't fail."""
        r = self.rng
        if deep > 3 or r.random() < 0.25: own = r.choice(self.LEAVES[want])
        elif r.random() < 0.08: own = f'(<{want}> if <truth> else <{want}>)'
        else: own = r.choice(self.TYPED[want] + (['loop.index', 'loop.length', 'loop.revindex0'] * 2 if self.loops and want == 'number' else []) + (['loop.first', 'loop.last', 'loop.changed(a)'] * 3 if self.loops and want == 'truth' else []))
        def fill(found):
            name = found.group(1)
            if name == 'lit': return self.pick(*self.TEXTS)
            if name == 'digits': return self.number()
            if name == 'cut': return self.cut(deep)
            if name == 'expr': return self.expr(deep + 1)
            if name == 'base': return self.pick('s', self.pick(*self.TEXTS), f"({self.typed(deep + 1, 'text')})")
            return self.typed(deep + 1, name)
        return re.sub('<(lit|digits|cut|expr|base|text|number|list|dict|truth)>', fill, own)
    def any(self, deep=0):
        r = self.rng
        if deep > 3 or r.random() < 0.25:
            return r.choice([lambda: r.choice(self.NAMES), lambda: r.choice(self.NAMES), lambda: r.choice(self.TEXTS), self.number, lambda: r.choice(['true', 'false', 'none', 'True', 'None'])])()
        e = lambda: self.expr(deep + 1)
        kind = r.randrange(23)
        if kind == 0: return f'{e()} {self.pick("+", "-", "*", "/", "//", "%", "~", "+", "~")} {e()}'
        if kind == 1: return f'({e()})'
        if kind == 2: return f'{e()} {self.pick("==", "!=", "<", ">", "<=", ">=", "in", "not in")} {e()}'
        if kind == 3: return f'{e()} {self.pick("and", "or")} {e()}'
        if kind == 4: return f'not {e()}'
        if kind == 5: return f'({e()} if {e()}' + (f' else {e()})' if r.random() < 0.8 else ')')
        if kind == 6: return '[' + ', '.join(e() for _ in range(r.randrange(4))) + ']'
        if kind == 7: return '{' + ', '.join(f'{self.pick(*self.TEXTS, "1", "a")}: {e()}' for _ in range(r.randrange(4))) + '}'
        if kind == 8: return f'({e()}, {e()})'
        if kind in (9, 10, 11, 12): return f'{self.base(deep)}|{self.filter(deep)}'
        if kind in (13, 14): return f'{self.base(deep)} is {self.pick("", "", "not ")}{self.test(deep)}'
        if kind in (15, 16): return f'{self.base(deep)}.{self.method(deep)}'
        if kind == 17: return f'{self.base(deep)}[{self.pick(e, lambda: self.cut(deep), lambda: self.cut(deep), self.number)()}]'
        if kind == 18: return f'{self.base(deep)}.{self.pick("key", "a", "b", "items", "x", "0", "1")}'
        if kind == 19: return f'range({", ".join(self.pick("0", "1", "3", "5", "-2", "n") for _ in range(r.randrange(1, 4)))})'
        if kind == 20 and self.loops: return 'loop.' + self.pick('index', 'index0', 'first', 'last', 'length', 'revindex', 'revindex0', 'previtem', 'nextitem', 'depth', 'depth0', "cycle('x', 'y')", 'changed(a)', 'changed(1)')
        if kind == 21 and self.macros:
            name, count = r.choice(self.macros)
            return f'{name}({", ".join([e() for _ in range(r.randrange(count + 1))] + ([f"p1={e()}"] if r.random() < 0.2 else []))})'
        if kind == 22: return f'{self.pick("-", "+")}{self.base(deep)}'
        return self.base(deep)
    def base(self, deep):
        return self.rng.choice([lambda: self.rng.choice(self.NAMES), lambda: self.rng.choice(self.NAMES), lambda: self.rng.choice(self.TEXTS), lambda: f'({self.expr(deep + 1)})'])()
    def cut(self, deep):
        part = lambda: self.pick('', '', '0', '1', '2', '-1', '-2', '9', 'n', '-9')
        return f'{part()}:{part()}' + (f':{self.pick("", "1", "2", "-1", "-2", "0")}' if self.rng.random() < 0.4 else '')
    def filter(self, deep):
        e = lambda: self.expr(deep + 1)
        attribute = self.pick("'a'", "'b'", "'key'", "'x.y'", "0", "'0'", "'a.0'")
        return self.pick('abs', 'capitalize', 'count', f'd({e()})', f'default({e()}, {self.pick("true", "false")})', f"default({e()}, boolean=true)", 'dictsort', "dictsort(true)", "dictsort(by='value')",
            'dictsort(reverse=true)', 'escape', 'e', 'first', 'float', f'float({e()})', 'indent', 'indent(2)', f'indent({self.pick("1", "0", chr(39) + "> " + chr(39))}, {self.pick("true", "false")})', 'indent(first=true, blank=true)', 'int', f'int({e()})',
            'items', 'items|list', 'join', f'join({self.pick(*self.TEXTS)})', f"join(', ', attribute={attribute})", 'last', 'length', 'list', 'lower', f'map(attribute={attribute})|list', f"map(attribute={attribute}, default={e()})|list",
            f"map('{self.pick('upper', 'trim', 'int', 'length', 'tojson', 'string', 'first', 'list')}')|list", f"map('default', {e()})|list", "map('upper')", 'max', 'min', f"max(attribute={attribute})", 'min(case_sensitive=true)', f'reject({chr(39)}none{chr(39)})|list',
            f'replace({self.pick(*self.TEXTS)}, {self.pick(*self.TEXTS)})', f'replace({self.pick(*self.TEXTS)}, {self.pick(*self.TEXTS)}, {self.pick("0", "1", "-1")})', 'reverse', 'reverse|list', 'safe', 'select|list', "select('string')|list", f"select('equalto', {e()})|list",
            f"selectattr({attribute})|list", f"selectattr({attribute}, 'defined')|list", f"selectattr({attribute}, '==', {e()})|list", f"rejectattr({attribute}, 'none')|list", 'sort', 'sort(reverse=true)', 'sort(true, true)', f"sort(attribute={attribute})", "sort(attribute='a,b')",
            'string', 'sum', f'sum(attribute={attribute})', 'title', 'tojson', 'tojson(indent=2)', 'tojson(sort_keys=true)', "tojson(separators=(',', ':'))", 'tojson(ensure_ascii=true)', 'tojson(indent=1, sort_keys=true)', 'trim', f'trim({self.pick(*self.TEXTS)})', 'unique|list', 'unique(case_sensitive=true)|list', 'upper')
    def test(self, deep):
        e = lambda: self.base(deep + 1)
        return self.pick('boolean', 'callable', 'defined', 'defined', 'divisibleby 2', f'divisibleby({self.number()})', f'eq {e()}', f'equalto({e()})', 'escaped', 'even', 'false', 'float', f'ge({e()})', 'gt 1', f'in({e()})', 'in xs', 'integer', 'iterable', 'le 2', 'lower', f'lt {e()}', 'mapping',
            'ne none', 'none', 'none', 'number', 'odd', 'sameas none', 'sameas true', 'sequence', 'string', 'string', 'true', 'undefined', 'upper')
    def method(self, deep):
        e = lambda: self.expr(deep + 1); t = lambda: self.pick(*self.TEXTS)
        return self.pick('capitalize()', f'count({t()})', f'count({e()})', f'endswith({t()})', f'endswith(({t()}, {t()}))', f'find({t()})', f'find({t()}, {self.pick("0", "1", "-1", "5")})', f'format({e()}, {e()}, k={e()})', 'isdigit()', 'islower()', 'isspace()', 'isupper()',
            f'join({e()})', f'join(["a", {t()}])', 'lower()', 'lstrip()', f'lstrip({t()})', f'partition({t()})', f'removeprefix({t()})', f'removesuffix({t()})', f'replace({t()}, {t()})', f'replace({t()}, {t()}, 1)', f'rfind({t()})', f'rpartition({t()})', f'rsplit({t()}, 1)', 'rsplit()',
            'rstrip()', f'rstrip({t()})', 'split()', f'split({t()})', f'split({t()}, 1)', 'split(none, 1)', 'rsplit(none, 1)', f"split({t()})[0]", f"split({t()})[-1]", 'splitlines()', 'splitlines(true)', f'startswith({t()})', f'startswith({t()}, 1)', 'strip()', f'strip({t()})', 'title()', 'upper()',
            f"get({t()})", f"get('a', {e()})", 'items()', 'items()|list', 'keys()', 'keys()|list', 'values()', 'values()|list', 'copy()', f'index({e()})', 'append(1)', 'pop()')
    def statements(self, deep=0):
        return ''.join(self.statement(deep) for _ in range(self.rng.randrange(1, 5 if deep < 2 else 3)))
    def space(self): return self.pick('', '', '', ' ', '\n', '\n  ', '  \n', '\t')
    def tag(self, own):
        left, right = self.pick('{%', '{%', '{%', '{%-', '{%-', '{%+'), self.pick('%}', '%}', '%}', '-%}', '-%}', '+%}')
        return f'{left} {own} {right}'
    def target(self): return self.rng.choice(self.NAMES[:9])
    def statement(self, deep):
        r = self.rng; space = self.space(); tag = self.tag
        kind = r.randrange(24) if deep < 3 else r.randrange(9)
        body = lambda: self.space() + self.statements(deep + 1) + self.space()
        if kind < 4: return space + self.pick('{{ %s }}', '{{ %s }}', '{{- %s }}', '{{ %s -}}') % self.expr() + self.pick('', '\n', ' ', '|')
        if kind == 4: return space + self.pick('text', 'x\n', ' - ', '{# c #}', '{#- c -#}\n', '{# a\nb #}\n', '{% raw %}{{ x }}{% endraw %}', '{%- raw -%} {% x %}\n {%- endraw -%}\n')
        if kind in (5, 6): return space + tag(f'set {self.target()} = {self.expr()}')
        if kind == 7: return space + tag(f'set {self.pick("ns.a", "ns.x", "ns.b")} = {self.expr()}')
        if kind == 8: return space + (tag(self.pick('break', 'continue')) if self.loops and r.random() < 0.7 else tag(f'set {self.target()}, {self.target()} = {self.expr()}, {self.expr()}'))
        if kind in (9, 10, 11, 12):
            own = space + tag(f'if {self.expr()}') + body()
            if r.random() < 0.3: own += tag(f'elif {self.expr()}') + body()
            if r.random() < 0.5: own += tag('else') + body()
            return own + tag('endif')
        if kind in (13, 14, 15, 16):
            many = lambda: self.pick('xs', 'd', 't', 'range(3)', 'd.items()', 's', '[1, 2, 3]', "['a', 'b']", self.expr(1), self.expr(1))
            target = self.pick(*self.NAMES[:6]) if r.random() < 0.8 else 'a, b'
            own = space + tag(f'for {target} in {many()}' + (f' if {self.expr()}' if r.random() < 0.25 else '') + (' recursive' if r.random() < 0.05 else ''))
            self.loops += 1; own += body()
            if r.random() < 0.05: own += '{{ loop(xs) if loop.depth < 3 }}'
            self.loops -= 1
            if r.random() < 0.25: own += tag('else') + body()
            return own + tag('endfor')
        if kind == 17:
            name = f'm{len(self.macros)}'; count = r.randrange(3); loops, self.loops = self.loops, 0
            defaults = [r.random() < 0.4 for _ in range(count)]; defaults.sort()
            own = space + tag(f'macro {name}(' + ', '.join(f'p{i}' + (f'={self.expr()}' if has else '') for i, has in enumerate(defaults)) + ')')
            inner = body() + ''.join(self.pick('{{ p%d }}' % i, '') for i in range(count)) + (self.pick('{{ caller() }}', '{{ varargs }}', '{{ kwargs }}', "{{ caller(1) if caller is defined }}") if r.random() < 0.4 else '')
            self.macros.append((name, count)); self.loops = loops
            return own + inner + tag('endmacro')
        if kind == 18 and self.macros:
            name, count = r.choice(self.macros); loops, self.loops = self.loops, 0
            own = space + tag(self.pick('call ', 'call(p0) ', 'call(p0=2) ') + f'{name}({", ".join(self.expr(2) for _ in range(r.randrange(count + 1)))})') + body() + '{{ p0 }}' + tag('endcall')
            self.loops = loops; return own
        if kind == 19: return space + tag(f'set {self.target()}' + (f'|{self.filter(2)}' if r.random() < 0.3 else '')) + body() + tag('endset')
        if kind == 20: return space + tag(f'with {self.target()} = {self.expr()}' + (f', {self.target()} = {self.expr()}' if r.random() < 0.3 else '')) + body() + tag('endwith')
        if kind == 21: return space + tag(f'filter {self.pick("upper", "trim", "indent(2)", "replace(" + chr(39) + "a" + chr(39) + ", b)", "tojson", self.filter(2))}') + body() + tag('endfilter')
        if kind == 22:
            loops, self.loops = self.loops, 0
            own = space + tag('generation') + body() + tag('endgeneration')
            self.loops = loops; return own
        return space + tag(f'if {self.expr()}') + self.pick('x', '{{ a }}', tag('set a = 1')) + tag('endif')
    def template(self):
        self.macros = []; self.loops = 0
        return (('{% set ns = namespace(a=1, x=[]) %}' if self.rng.random() < 0.8 else '') + self.statements())[:4000]

def small_variables(rng):
    values = [1, 0, 'x', '', 'hello world', None, True, 2.5, [1, 2], [], {'a': 1}, 'Ab\ncD\n', ' pad ', 'a,b,,c', '𐀀𐀁 𐀂', [{'a': 1, 'b': 'x'}, {'a': 3, 'b': 'Y'}, {'a': 2}], {'key': 'v', 'a': {'x': 1}}, ['b', 'A', 'c', 'b'], {'b': 2, 'a': 1, 'C': None}]
    own = {name: rng.choice(values) for name in ('a', 'b', 'c') if rng.random() < 0.8}
    own.update(n=rng.choice([0, 1, 2, 3, -1]), s=rng.choice(['x', 'Hello, World', ' a b ', '𐀀a𐀁', 'aXbXc']), t=rng.choice([['x', 'y'], 'text', [1, 'a', None]]),
        xs=rng.choice([[3, 1, 2], ['b', 'a'], [{'a': 1, 'b': 'k'}, {'a': 0, 'b': 'K'}], [[1, 2], [0, 5]], [], [1.5, 2, 0.1, 0.2]]), d=rng.choice([{'a': 1, 'b': [1]}, {}, {'key': 'x', 'B': 'y', 'a': None}]))
    return own

PIECES = re.compile(r'\{[%{#][-+]?|[-+]?[%}#]\}|\w+|\s+|.', re.S)

def damaged(rng, text):
    own = PIECES.findall(text)
    for _ in range(rng.randrange(1, 4)):
        if not own: break
        at = rng.randrange(len(own)); kind = rng.randrange(4)
        if kind == 0: del own[at]
        elif kind == 1: own.insert(at, own[rng.randrange(len(own))])
        elif kind == 2: other = rng.randrange(len(own)); own[at], own[other] = own[other], own[at]
        else: own.insert(at, rng.choice(['(', ')', ',', '.', '|', '-', '{%', '%}', '}}', '{{', "'", ' not ', ' is ', ' in ', ':', '[', ']', '1', '=', '~', '{#', '#}', '\\', '\n', ' if ', 'else']))
    return ''.join(own)

# ---- The comparison

def reference(source):
    warnings.simplefilter('ignore', SyntaxWarning)
    from transformers.utils.chat_template_utils import _compile_jinja_template
    own = _compile_jinja_template(source)
    now = datetime.datetime.fromtimestamp(NOW, datetime.timezone.utc).replace(tzinfo=None)
    own.environment.globals['strftime_now'] = lambda format: now.strftime(format)
    return own

def folds(real, source, variables):
    """Whether jinja2 fails too when it doesn't calculate items of constants first. That way a constant like `true[1:]` is undefined, though
    it fails with the same value in a variable."""
    from jinja2 import nodes
    def impossible(self, eval_ctx=None): raise nodes.Impossible()
    kept = nodes.Getitem.as_const; nodes.Getitem.as_const = impossible
    try: real.environment.from_string(source).render(**variables); return False
    except Exception: return True
    finally: nodes.Getitem.as_const = kept

def texts_in(value):
    if isinstance(value, str): yield value
    elif isinstance(value, list):
        for one in value: yield from texts_in(one)
    elif isinstance(value, dict):
        for key, one in value.items(): yield key; yield from texts_in(one)

def check_marks(text, parts, names):
    """What stands for a user's letters is marked, and if no text has these characters, none of them is."""
    marked = bytearray(len(text))
    for start, end in parts: marked[start:end] = b'\1' * (end - start)
    for found in re.finditer(rb'\xf0\x90\x80[\x80-\x8b]', text):
        if any(byte != 1 for byte in marked[found.start():found.end()]): return f'{found.group().decode()} at {found.start()} is not marked'
    if not any(mark in own for own in names for mark in '<>|[]'):
        for i, byte in enumerate(text):
            if marked[i] and byte in b'<>|[]': return f'{chr(byte)} at {i} is marked'

def ask(program, questions):
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', encoding='utf-8') as file:
        for question in questions: file.write(json.dumps(question, ensure_ascii=False) + '\n')
        file.flush()
        done = subprocess.run([program, file.name], capture_output=True, timeout=300)
    if done.returncode: return None, done.stderr.decode(errors='replace')[-300:]
    return [json.loads(line) for line in done.stdout.decode('utf-8').split('\n') if line], ''

def compare(job):
    """Returns the counts, and what is wrong: the kind, the template's name, what happened, the template and the variables."""
    import jinja2
    program, kind, group = job
    questions, counts, wrong = [], collections.Counter(), []
    for name, source, many in group: questions += [{'template': source}] + [{'vars': own, 'now': NOW} for own in many]
    answers, trouble = ask(program, questions)
    if answers is None or len(answers) != len(questions): return counts, [(kind, group[0][0], f'the program ended early: {trouble}', group[0][1], None)]
    at = 0
    for name, source, many in group:
        own, answers_here = answers[at], answers[at + 1:at + 1 + len(many)]
        at += 1 + len(many)
        counts['templates'] += 1
        try: real = reference(source)
        except RecursionError: real = None
        except Exception as x: real = x
        if real is None: continue
        if 'refused' in own:
            if isinstance(real, Exception): counts['refused by both'] += 1
            elif own['reason'] == 'Unsupported': counts['unsupported: ' + own['refused'].split(': ', 1)[1]] += 1; wrong.append(('unsupported', name, own['refused'], source, None))
            else: wrong.append((kind, name, 'only the crate refuses: ' + own['refused'], source, None))
            continue
        if isinstance(real, Exception): wrong.append((kind, name, f'only jinja2 refuses: {type(real).__name__}: {real}', source, None)); continue
        for variables, answer in zip(many, answers_here):
            try: text = real.render(**variables)
            except RecursionError: continue
            except Exception as x: text = x
            if 'error' in answer:
                raised = type(text) is jinja2.exceptions.TemplateError
                if raised and answer['reason'] == 'Raised' and answer['error'].split('): ', 1)[-1] == str(text): counts['raised with the same words'] += 1; continue
                if isinstance(text, Exception) and not raised and answer['reason'] != 'Raised': counts['failed in both'] += 1; continue
                if answer['reason'] == 'Unsupported' and kind != 'conversation': counts['unsupported while it runs'] += 1; counts['~' + answer['error'].split(': ', 1)[1]] += 1; continue
                if kind != 'conversation' and folds(real, source, variables): counts["passed only by jinja2's constant folding"] += 1; continue
                wrong.append((kind, name, 'only the crate fails: ' + answer['error'], source, variables)); continue
            if isinstance(text, Exception): wrong.append((kind, name, f'only jinja2 fails: {type(text).__name__}: {text}', source, variables)); continue
            if text != answer['text']:
                same = next((i for i, (a, b) in enumerate(zip(text, answer['text'])) if a != b), min(len(text), len(answer['text'])))
                wrong.append((kind, name, f'at {same}: jinja2 {text[max(0, same - 20):same + 40]!r}, the crate {answer["text"][max(0, same - 20):same + 40]!r}', source, variables)); continue
            counts['same'] += 1
            if kind == 'conversation':
                names = [one for key, value in variables.items() if not key.endswith('_token') for one in texts_in(value)]
                trouble = check_marks(text.encode('utf-8', 'surrogatepass'), answer['untrusted'], names)
                if trouble: wrong.append((kind, name, trouble, source, variables))
    return counts, wrong

def main():
    options = argparse.ArgumentParser(); options.add_argument('program'); options.add_argument('--quick', action='store_true'); options.add_argument('--seed', type=int, default=20261224)
    options.add_argument('--show', type=int, default=12)
    options = options.parse_args(); rng = random.Random(options.seed); share = 10 if options.quick else 1
    failed = False
    done = subprocess.run([options.program], capture_output=True, text=True); print(done.stdout.strip() or done.stderr.strip())
    failed |= done.returncode != 0
    found = templates()
    jobs = [(options.program, 'conversation', [(name, source, conversations(rng) + [strange(rng) for _ in range(120 // share)])]) for name, source in found.items()]
    maker = Maker(rng)
    small = [(f'random {i}', maker.template(), [small_variables(rng) for _ in range(3)]) for i in range(30000 // share)]
    jobs += [(options.program, 'random', small[i:i + 250]) for i in range(0, len(small), 250)]
    broken = [(f'damaged {i}', damaged(rng, rng.choice(small)[1]), [small_variables(rng)]) for i in range(20000 // share)]
    jobs += [(options.program, 'damaged', broken[i:i + 250]) for i in range(0, len(broken), 250)]
    counts, wrong, bad, idle = collections.defaultdict(collections.Counter), [], set(), []
    with multiprocessing.Pool(WORKERS) as pool:
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl', encoding='utf-8') as file:
            for source in found.values(): file.write(json.dumps({'template': source}, ensure_ascii=False) + '\n')
            for _ in range(20): file.write(json.dumps({'vars': strange(rng)}, ensure_ascii=False) + '\n')
            file.flush()
            breaking = subprocess.Popen([options.program, 'damage', file.name, str(300_000 // share)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for job, (own, trouble) in zip(jobs, pool.imap(compare, jobs)):
                counts[job[1]].update(own); wrong += trouble
                if job[1] == 'conversation' and not own['same']: idle.append(job[2][0][0])
                if job[1] == 'conversation' and trouble: bad.add(job[2][0][0])
            said = breaking.communicate()[0]; print(said.strip()); failed |= breaking.returncode != 0
    for kind, own in counts.items():
        print(f'{kind}: ' + ', '.join(f'{count} {name}' for name, count in own.most_common() if ':' not in name and name[0] != '~'))
        for sign, title in ((':', 'refused by name when compiled'), ('~', 'refused by name while it runs')):
            some = [f'{name.split(": ", 1)[-1].lstrip("~")} ({count})' for name, count in own.most_common() if (name[0] == '~' if sign == '~' else ': ' in name and name[0] != '~')]
            if some: print(f'  {title}: ' + ', '.join(some[:25]))
    real = [one for one in wrong if one[0] != 'unsupported']
    for kind, name, trouble, source, variables in sorted(real, key=lambda one: len(one[3]))[:options.show]:
        print(f'\n[{kind}] {name}: {trouble}'); print('  ' + repr(source[:400]))
        if variables is not None: print('  ' + json.dumps(variables, ensure_ascii=False)[:500])
    for name in sorted({one[1] for one in wrong if one[0] == 'unsupported' and not one[1].startswith(('random', 'damaged'))}): bad.add(name); print('unsupported:', name)
    if idle: print(f'{len(idle)} templates fail in both with every conversation, so nothing is compared: ' + ', '.join(idle))
    print(f'{len(found) - len(bad)} of {len(found)} templates agree in every conversation' + (f'; not {", ".join(sorted(bad))}' if bad else ''))
    failed |= bool(real) or bool(bad)
    print('FAILED' if failed else 'passed', f'({len(real)} differences)')
    sys.exit(failed)

if __name__ == '__main__': main()

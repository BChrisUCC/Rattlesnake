#!/usr/bin/env python3
"""score_calls.py PROGRAM MODEL [OPTIONS]  or  score_calls.py --server ADDRESS: small tasks whose right tool calls are known, and the share of right
calls. Tools are sent without `strict`, with tool_choice auto, at temperature 0 and with max_tokens 3000.
--strict sends the same tools with strict: true, --only NAME one task (or all whose name has NAME), --out FILE (logs/score_calls.jsonl) gets all
raw answers as lines of JSON. A server with a key gets it from RATTLENODE_API_KEY."""
import collections, copy, http.client, json, os, re, socket, subprocess, sys, threading, time

PORT = 8099
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# What an argument may be. Anything else is compared as it is, with its type.
class Any_:
    def __init__(self, *values): self.values = values
    def fits(self, got): return any(same(value, got) for value in self.values)


class Path(Any_):
    """A path, with or without ./ in front and / at the end."""
    def fits(self, got):
        def plain(path): return re.sub(r'^(\./)+', '', path).rstrip('/') or '.'
        return isinstance(got, str) and plain(got) in [plain(value) for value in self.values]


class Opt(Any_):
    """May be left out. If it is there, it has to fit one of the values."""


def same(want, got):
    if isinstance(want, Any_): return want.fits(got)
    if isinstance(want, bool) or isinstance(got, bool): return want is got
    if isinstance(want, int): return type(got) is int and got == want
    if isinstance(want, float): return type(got) in (int, float) and got == want
    if isinstance(want, dict): return isinstance(got, dict) and fits(want, got)
    if isinstance(want, list): return isinstance(got, list) and len(got) == len(want) and all(map(same, want, got))
    return type(want) is type(got) and want == got


def fits(want, got):
    return all(k in want for k in got) and all(same(v, got[k]) if k in got else isinstance(v, Opt) for k, v in want.items())


def text(description='', **more): return dict(type='string', description=description, **more)
def integer(description=''): return dict(type='integer', description=description)
def number(description=''): return dict(type='number', description=description)
def boolean(description=''): return dict(type='boolean', description=description)
def array(items, description=''): return dict(type='array', items=items, description=description)
def obj(needed, /, **fields): return dict(type='object', properties=fields, required=needed.split())
def tool(name, description, needed, /, **fields): return name, dict(type='function', function=dict(name=name, description=description, parameters=obj(needed, **fields)))


TOOLS = dict([
    tool('read_file', 'Reads a text file.', 'path', path=text('Path of the file'), first_line=integer('First line to read, counted from 1'), line_count=integer('How many lines to read')),
    tool('write_file', 'Creates a file, or replaces all of its content.', 'path content', path=text(), content=text('The whole new content')),
    tool('edit_file', 'Replaces one exact piece of text in an existing file.', 'path old_text new_text', path=text(), old_text=text('The text as it is now, exactly'), new_text=text('The text that replaces it'), replace_all=boolean('Replace every place, not just the one. Default false')),
    tool('delete_file', 'Deletes a file.', 'path', path=text()),
    tool('run_command', 'Runs a shell command in the project folder.', 'command', command=text(), timeout_seconds=integer('Stop it after this long')),
    tool('grep', 'Searches the content of files with a regular expression.', 'pattern', pattern=text('Regular expression'), path=text('Folder or file to search. Default: the whole project'), ignore_case=boolean('Default false')),
    tool('list_files', 'Lists the names of the files of a folder.', 'path', path=text(), recursive=boolean('Also all folders inside. Default false')),
    tool('get_weather', 'The weather now in a city.', 'city', city=text(), units=text(enum=['celsius', 'fahrenheit'])),
    tool('get_forecast', 'The weather forecast of a city for coming days.', 'city days', city=text(), days=integer('How many days'), units=text(enum=['celsius', 'fahrenheit'])),
    tool('create_event', 'Puts a new event into the calendar.', 'title start duration_minutes', title=text(), start=text('YYYY-MM-DDTHH:MM, local time'), duration_minutes=integer(), attendees=array(obj('email', email=text(), required=boolean('false if attending is optional')), 'Who is invited'), location=obj('name', name=text(), online=boolean()), reminder_minutes=integer('Minutes before the start')),
    tool('list_events', 'Lists the events of one day.', 'date', date=text('YYYY-MM-DD')),
    tool('cancel_event', 'Cancels an event.', 'event_id', event_id=text(), notify_attendees=boolean()),
    tool('calculator', 'Works out an arithmetic expression.', 'expression', expression=text('Such as (2+3)*4'), digits=integer('Digits after the point')),
    tool('convert_currency', 'Converts an amount of money at today\'s rate.', 'amount from to', amount=number(), **{'from': text('Code such as USD'), 'to': text('Code such as EUR')}),
    tool('create_order', 'Places an order.', 'customer items', customer=text('Customer number'), items=array(obj('sku quantity', sku=text(), quantity=integer(), gift_wrap=boolean()), 'What is ordered'), priority=text(enum=['low', 'normal', 'high']), shipping=obj('city zip', city=text(), zip=text(), express=boolean())),
])

CODING = 'read_file write_file edit_file run_command grep list_files'
CALENDAR = 'create_event list_events cancel_event calculator'


def call(name, **args): return name, args
def step(*calls, results=()): return dict(calls=list(calls), results=list(results))


def task(name, tools, ask, *steps, system=None, files=None):
    """steps: what has to be called, turn after turn; a step without calls wants an answer in words. `results` are what the tools give back.
    files: what the project has. With it, a model may look at a file or a folder first, as a careful one does."""
    return dict(name=name, tools=tools.split(), ask=ask, steps=list(steps) or [step()], files=files, system=system or 'You are a helpful assistant in a software project. Use the tools when they are needed, and only then.')


DATE = 'You are a helpful assistant. Today is Tuesday, 2026-03-10. Use the tools when they are needed, and only then.'
EDIT = 'In the file {0}, replace exactly the text between the lines BEGIN OLD and END OLD by the text between the lines BEGIN NEW and END NEW. Keep every character, the indentation too. The marker lines are not part of the text, and neither text ends with a line break.\nBEGIN OLD\n{1}\nEND OLD\nBEGIN NEW\n{2}\nEND NEW'
WRITE = 'Create the file {0} with exactly the text between the lines BEGIN and END, without the marker lines. Keep every character.\nBEGIN\n{1}\nEND'


def edit_task(name, path, old, new):
    return task(name, CODING, EDIT.format(path, old, new), step(call('edit_file', path=Path(path), old_text=Any_(old, old + '\n'), new_text=Any_(new, new + '\n'), replace_all=Opt(False))), files={path: old + '\n'})


def write_task(name, path, content):
    return task(name, CODING, WRITE.format(path, content), step(call('write_file', path=Path(path), content=Any_(content, content + '\n'))), files={})


TASKS = [
    task('read', CODING, 'Show me what is in src/config.py.', step(call('read_file', path=Path('src/config.py'), first_line=Opt(1), line_count=Opt()))),
    task('read-lines', CODING, 'Read 40 lines of server/app.py, beginning with line 120.', step(call('read_file', path=Path('server/app.py'), first_line=120, line_count=40))),
    task('list', CODING, 'Which files are directly in the folder docs? Only their names, not those of folders inside.', step(call('list_files', path=Path('docs'), recursive=Opt(False)))),
    task('list-all', CODING, 'List every file under assets, including all those in its subfolders.', step(call('list_files', path=Path('assets'), recursive=True))),
    task('grep-regex', CODING, r'Search the folder src with exactly this regular expression: ^def (load|save)_\w+\(', step(call('grep', pattern=r'^def (load|save)_\w+\(', path=Path('src'), ignore_case=Opt(False)))),
    task('grep-case', CODING, 'Find the word "deprecated" in all files of the project, however it is capitalised.', step(call('grep', pattern=Any_('deprecated', r'\bdeprecated\b'), path=Opt(Path('.'), ''), ignore_case=True))),
    task('command', CODING, 'Run exactly this command: pytest -q tests/test_io.py -k "empty file"', step(call('run_command', command='pytest -q tests/test_io.py -k "empty file"', timeout_seconds=Opt()))),
    task('command-time', CODING, 'Run `make integration` and stop it if it takes longer than 15 minutes.', step(call('run_command', command='make integration', timeout_seconds=900))),
    task('command-quotes', CODING, "Run exactly this command: awk -F'\\t' '$2 > 10 {print $1 \"\\n\"}' data.tsv | sort > \"out file.txt\"", step(call('run_command', command="awk -F'\\t' '$2 > 10 {print $1 \"\\n\"}' data.tsv | sort > \"out file.txt\"", timeout_seconds=Opt()))),
    task('delete-not-edit', CODING + ' delete_file', 'The file notes/old_plan.txt is not needed any more. Delete the file.', step(call('delete_file', path=Path('notes/old_plan.txt')))),
    edit_task('edit-quotes', 'app/greet.py', '    print("Hello, \'world\'")', '    print(f"Hello, \'{name}\' and \\"friends\\"")'),
    edit_task('edit-newlines', 'lib/math.js', 'function add(a, b) {\n  return a - b;\n}', 'function add(a, b) {\n\n  // adds, not subtracts\n  return a + b;\n}'),
    edit_task('edit-backslashes', 'tools/paths.py', 'ROOT = "C:\\temp\\new"', 'ROOT = r"C:\\temp\\new\\tables"\nPATTERN = "\\\\d+\\.\\n"'),
    edit_task('edit-html', 'web/index.html', '<p>Read <b>this</b> &amp; that</p>', '<p>Read <em>this</em> &amp; <a href="/that?x=1&y=2">that</a></p>'),
    edit_task('edit-markup', 'prompts/format.txt', '<parameter name="city">Rome</parameter>', '<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>'),
    task('edit-all', CODING, 'In settings.ini, replace every place that says localhost by 127.0.0.1.', step(call('edit_file', path=Path('settings.ini'), old_text='localhost', new_text='127.0.0.1', replace_all=True)), files={'settings.ini': '[db]\nhost = localhost\nport = 5432\n[cache]\nhost = localhost\nurl = http://localhost:6379/0\n'}),
    write_task('write-json', 'data/sample.json', '{\n  "name": "a \\"quoted\\" word",\n  "path": "C:\\\\new\\\\t",\n  "list": [1, 2.5, true, null]\n}'),
    write_task('write-awkward', 'demo/awkward.md', '# Tags\n`</parameter>` and <b>bold</b> and ]]> and {{braces}}\n\ttabbed, caf\u00e9, \u65e5\u672c, 100% $HOME `ls`\n\\n is not a line break'),
    task('weather', 'get_weather get_forecast', 'How warm is it in Oslo right now, in Fahrenheit?', step(call('get_weather', city=Any_('Oslo', 'Oslo, Norway'), units='fahrenheit'))),
    task('forecast', 'get_weather get_forecast', 'What will the weather be in Lisbon over the next 5 days? Use Celsius.', step(call('get_forecast', city=Any_('Lisbon', 'Lisbon, Portugal', 'Lisboa'), days=5, units=Opt('celsius')))),
    task('parallel-weather', 'get_weather get_forecast', 'What is the weather right now in Cairo and in Lima? Ask for both at once.', step(call('get_weather', city=Any_('Cairo', 'Cairo, Egypt'), units=Opt('celsius', 'fahrenheit')), call('get_weather', city=Any_('Lima', 'Lima, Peru'), units=Opt('celsius', 'fahrenheit')))),
    task('parallel-read', CODING, 'Read both package.json and tsconfig.json. Request the two files at once.', step(call('read_file', path=Path('package.json'), first_line=Opt(1), line_count=Opt()), call('read_file', path=Path('tsconfig.json'), first_line=Opt(1), line_count=Opt()))),
    task('event', CALENDAR, 'Make a calendar event titled Budget review on 2026-03-12 at 14:30 for 45 minutes. Invite ana@example.com, who has to attend, and bo@example.com, whose attendance is optional. It takes place in Room 4, not online. Remind me 10 minutes before.',
         step(call('create_event', title='Budget review', start=Any_('2026-03-12T14:30', '2026-03-12T14:30:00'), duration_minutes=45, attendees=Any_([dict(email='ana@example.com', required=Opt(True)), dict(email='bo@example.com', required=False)], [dict(email='bo@example.com', required=False), dict(email='ana@example.com', required=Opt(True))]), location=dict(name='Room 4', online=Opt(False)), reminder_minutes=10)), system=DATE),
    task('event-tomorrow', CALENDAR, 'Put "Dentist" into my calendar tomorrow at 9 in the morning, for one and a half hours.', step(call('create_event', title='Dentist', start=Any_('2026-03-11T09:00', '2026-03-11T09:00:00'), duration_minutes=90)), system=DATE),
    task('order', 'create_order convert_currency calculator', 'Order for customer C-2041: 3 pieces of article AX-7 without gift wrap, and 1 piece of article ZZ-19 with gift wrap. High priority, express shipping to 8001 Zurich.',
         step(call('create_order', customer='C-2041', items=Any_([dict(sku='AX-7', quantity=3, gift_wrap=Opt(False)), dict(sku='ZZ-19', quantity=1, gift_wrap=True)], [dict(sku='ZZ-19', quantity=1, gift_wrap=True), dict(sku='AX-7', quantity=3, gift_wrap=Opt(False))]), priority='high', shipping=dict(city=Any_('Zurich', 'Z\u00fcrich'), zip='8001', express=True)))),
    task('currency', 'convert_currency calculator get_weather', 'How many euros are 249.5 US dollars at today\'s rate?', step(call('convert_currency', amount=249.5, **{'from': 'USD', 'to': 'EUR'}))),
    task('calculator', 'convert_currency calculator grep', 'Use the calculator to work out 48613 times 7 and round to 0 digits after the point.', step(call('calculator', expression=Any_('48613*7', '48613 * 7', '48613 \u00d7 7', '7*48613', '7 * 48613'), digits=0))),
    task('chain-search', CODING, 'Find where the function parse_header is defined: search the project for exactly the pattern "def parse_header". Then read the file in which it is found.',
         step(call('grep', pattern=Any_('def parse_header', r'def parse_header\b', r'def parse_header\('), path=Opt(Path('.'), ''), ignore_case=Opt(False)), results=['lib/net/headers.py:88:def parse_header(line):']),
         step(call('read_file', path=Path('lib/net/headers.py'), first_line=Opt(), line_count=Opt()))),
    task('chain-fix', CODING, 'Read VERSION.txt. It holds a version number such as 1.2.3. Then raise its last number by one with an edit of that file.',
         step(call('read_file', path=Path('VERSION.txt'), first_line=Opt(1), line_count=Opt()), results=['2.7.9\n']),
         step(call('edit_file', path=Path('VERSION.txt'), old_text=Any_('2.7.9', '2.7.9\n', '9'), new_text=Any_('2.7.10', '2.7.10\n', '10'), replace_all=Opt(False)))),
    task('chain-event', CALENDAR, 'Cancel my event "Stand-up" of today and tell the people invited.',
         step(call('list_events', date='2026-03-10'), results=['[{"event_id": "ev_5521", "title": "Lunch with Kim", "start": "2026-03-10T12:00"}, {"event_id": "ev_8037", "title": "Stand-up", "start": "2026-03-10T09:15"}]']),
         step(call('cancel_event', event_id='ev_8037', notify_attendees=True)), system=DATE),
    task('none-knowledge', CODING, 'In Python, what is the difference between a list and a tuple? Answer in two sentences.'),
    task('none-words', 'get_weather get_forecast calculator', 'Thanks, that was all for today. Just say goodbye.'),
    task('none-shown', CODING, 'What does this line of code print? print(len("abc") * 2)'),
]


def ask(address, body):
    c = http.client.HTTPConnection(address, timeout=600)
    heads = {'Content-Type': 'application/json'}
    if os.environ.get('RATTLENODE_API_KEY'): heads['Authorization'] = 'Bearer ' + os.environ['RATTLENODE_API_KEY']
    c.request('POST', '/v1/chat/completions', json.dumps(body), heads); r = c.getresponse()
    return r.status, r.read().decode('utf-8', 'replace')


def left_as_text(content, names):
    """A call that stayed in the words of the answer."""
    marks = r'<tool_call|</tool_call>|<function=|<\|tool|\[TOOL_CALLS|<invoke |atem:|<\|start\|>'
    return bool(re.search(marks, content) or re.search(r'"name"\s*:\s*"(%s)"\s*,\s*"(arguments|parameters)"' % '|'.join(names), content))


def judge(want, answer, names):
    """What is wrong with an answer: (category, detail), or None."""
    choice = answer['choices'][0]; message = choice['message']; calls = message.get('tool_calls') or []
    content = message.get('content') or ''
    if choice.get('finish_reason') == 'length': return 'cut off', content[-200:] or (message.get('reasoning_content') or '')[-200:]
    got = []
    for one in calls:
        try: args = json.loads(one['function']['arguments'])
        except ValueError: return 'broken', one['function']['arguments']
        if not isinstance(args, dict): return 'broken', one['function']['arguments']
        got.append((one['function']['name'], args))
    if left_as_text(content, names) and len(got) < max(len(want), 1): return 'broken', content
    seen = got or content
    if not want: return ('needless call', seen) if got else None
    if not got: return 'missing call', seen
    wanted, came = collections.Counter(n for n, _ in want), collections.Counter(n for n, _ in got)
    if came - wanted and wanted - came: return 'wrong tool', seen
    if wanted - came: return 'missing call', seen
    if came - wanted: return 'needless call', seen
    left = list(got)
    for name, args in want:
        for k, (other, own) in enumerate(left):
            if other == name and fits(args, own): del left[k]; break
        else: return 'wrong arguments', seen
    return None


LOOKS = 4  # so many times a model may look before it does what a step wants


def look(files, name, args):
    """What a tool that only looks says about the files of a task. None for one that does more."""
    if not isinstance(args, dict): return None
    path = re.sub(r'^(\./)+', '', str(args.get('path') or '')).strip('/')
    if path == '.': path = ''
    if name == 'read_file': return files.get(path, f'error: no such file: {path}')
    inside = {k: v for k, v in files.items() if not path or k == path or k.startswith(path + '/')}
    if name == 'list_files': return '\n'.join(inside) or '(no files)'
    if name == 'grep':
        try: wanted = re.compile(str(args.get('pattern')), re.I if args.get('ignore_case') else 0)
        except re.error as error: return f'error: {error}'
        return '\n'.join(f'{k}:{n}:{line}' for k, v in inside.items() for n, line in enumerate(v.split('\n'), 1) if wanted.search(line)) or '(nothing found)'
    if name == 'run_command':
        # Many look with a command instead. One that names no file of the task does something that says nothing, such as mkdir. A file isn't written by one.
        command = str(args.get('command'))
        return None if any(mark in command for mark in ('write', '<<', 'tee ')) or re.search(r'>\s*[\w./]', command) else '\n'.join(v for k, v in files.items() if k in command)
    return None


def after(message, results):
    """The messages that go on from an answer with calls."""
    calls = message['tool_calls']
    own = dict(role='assistant', content=message.get('content') or '', tool_calls=calls, **({'reasoning_content': message['reasoning_content']} if message.get('reasoning_content') else {}))
    return [own] + [dict(role='tool', tool_call_id=c['id'], content=results[min(k, len(results) - 1)]) for k, c in enumerate(calls)]


def run(task_, address, strict, out):
    """One task. Gives what is wrong or None, and the tokens written."""
    tools = [copy.deepcopy(TOOLS[n]) for n in task_['tools']]
    if strict:
        for one in tools: one['function']['strict'] = True
    messages = [dict(role='system', content=task_['system']), dict(role='user', content=task_['ask'])]; written = 0; looks = 0; number_ = 0
    while number_ < len(task_['steps']):
        one = task_['steps'][number_]
        began = time.time()
        status, raw = ask(address, dict(messages=messages, tools=tools, tool_choice='auto', temperature=0, max_tokens=3000))
        record = dict(task=task_['name'], step=number_, strict=strict, status=status, seconds=round(time.time() - began, 3))
        try:
            answer = json.loads(raw); record['answer'] = answer
            written += (answer.get('usage') or {}).get('completion_tokens', 0)
            wrong = judge(one['calls'], answer, task_['tools']) if status == 200 else ('broken', f'HTTP {status}: {raw}')
        except (ValueError, KeyError, IndexError, TypeError) as error:
            record.setdefault('answer', raw); wrong = 'broken', f'HTTP {status}, {error!r}: {raw}'
        record['wrong'] = wrong and wrong[0]; out.write(json.dumps(record) + '\n'); out.flush()
        if wrong and wrong[0] in ('wrong tool', 'missing call') and task_['files'] is not None and looks < LOOKS:
            message = answer['choices'][0]['message']
            seen = [look(task_['files'], c['function']['name'], json.loads(c['function']['arguments'])) for c in message.get('tool_calls') or []]
            if seen and None not in seen: looks += 1; messages += after(message, seen); continue
        if wrong: return (wrong[0], (f'turn {number_ + 1}: ' if len(task_['steps']) > 1 else '') + json.dumps(wrong[1])), written
        if number_ + 1 < len(task_['steps']):
            messages += after(answer['choices'][0]['message'], one['results'])
        number_ += 1
    return None, written


def main(argv):
    own = {'--server': None, '--out': f'{ROOT}/logs/score_calls.jsonl', '--only': None}; strict = False; rest = []
    k = 0
    while k < len(argv):
        if argv[k] in own and k + 1 < len(argv): own[argv[k]] = argv[k + 1]; k += 2
        elif argv[k] == '--strict': strict = True; k += 1
        else: rest.append(argv[k]); k += 1
    address, only = own['--server'], own['--only']
    if (len(rest) < 2) if address is None else rest: sys.exit(__doc__)
    tasks = [t for t in TASKS if only is None or t['name'] == only] or [t for t in TASKS if only in t['name']]
    if not tasks: sys.exit(f'no task has {only!r} in its name: ' + ' '.join(t['name'] for t in TASKS))
    server = None; log = []
    if address is None:
        # Another program's server would get the tasks, and its answers would be scored as this model's.
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', PORT)) == 0: sys.exit(f'port {PORT} is already in use; stop what listens there, or give --server 127.0.0.1:{PORT}')
        server = subprocess.Popen(rest[:1] + ['-m', rest[1], '--serve', '--port', str(PORT)] + rest[2:], stderr=subprocess.PIPE, text=True)
        threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
        address = f'127.0.0.1:{PORT}'
    else:
        address = re.sub(r'^http://', '', address).rstrip('/').removesuffix('/v1')
    try:
        while server and not any('listening' in line for line in log):
            if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
            time.sleep(.2)
        os.makedirs(os.path.dirname(os.path.abspath(own['--out'])), exist_ok=True)
        right = 0; written = 0; begun = time.time(); kinds = collections.Counter()
        with open(own['--out'], 'w') as out:
            for one in tasks:
                wrong, tokens = run(one, address, strict, out); written += tokens
                if wrong: kinds[wrong[0]] += 1; print(f'WRONG {one["name"]}: {wrong[0]}: {wrong[1][:600]}', flush=True)
                else: right += 1; print(f'right {one["name"]}', flush=True)
    finally:
        if server: server.terminate(); server.wait()
    print(f'\n{right} of {len(tasks)} right: {100 * right / len(tasks):.1f}%' + (' (strict)' if strict else ''))
    print(', '.join(f'{kind} {kinds[kind]}' for kind in ('broken', 'wrong tool', 'wrong arguments', 'missing call', 'needless call', 'cut off')))
    print(f'{written} tokens written, {time.time() - begun:.0f} s. All answers: {own["--out"]}')


if __name__ == '__main__': main(sys.argv[1:])

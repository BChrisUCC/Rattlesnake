#!/usr/bin/env python3
"""check_stats.py PROGRAM [MODEL [OPTIONS...]]: the statistics. Without a model: the sums against a twin in Python on random lines, the files and their rights,
the command `stats`, and /stats of the server for several models, of which none is loaded. Build //tests/tally:sums and //tests/serve:beside first, which has a server whose model only pretends. With MODEL, a file or a name such as
qwen4, only a real server: the lines against `timings`, that no text is kept, two answers at once, and `--count-answers no`. All in a folder of its own."""
import csv, datetime, http.client, io, json, math, os, random, resource, signal, socket, stat, struct, subprocess, sys, tempfile, threading, time, zoneinfo
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PROGRAM = os.path.abspath(sys.argv[1]); PARTS = f'{ROOT}/bazel-bin/tests/tally/sums'
ZONE = 'Europe/Berlin'; TZ = zoneinfo.ZoneInfo(ZONE); DAY = 86400; CAUSES = ['new', 'changed', 'mixed', 'turn', 'load']
bad = 0
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-1500:]}'), flush=True)
    return ok
usual = {k: v for k, v in os.environ.items() if not k.startswith(('RATTLE', 'XDG_'))}

# ---- the twin ----
def f32(own): return struct.unpack('f', struct.pack('f', own))[0]
def middle(own):
    own = sorted(own); half = len(own) // 2
    return None if not own else own[half] if len(own) % 2 else (own[half - 1] + own[half]) / 2
def ahead(at): return int(datetime.datetime.fromtimestamp(at, TZ).utcoffset().total_seconds())
def day_of(at): return (at + ahead(at)) // DAY
def start_of(day): own = datetime.date(1970, 1, 1) + datetime.timedelta(days=day); return int(datetime.datetime(own.year, own.month, own.day, tzinfo=TZ).timestamp())
def speed_of(own): return f32(own['written'] / f32(own['writing'])) if own['written'] >= 16 and own['writing'] > 0 else None
def first_of(own): return f32(f32(own['waited']) + f32(own['reading']))
def group(rows, reads):
    out = {key: sum(own[key] for own in rows) for key in ('chat', 'known', 'read', 'written', 'thoughts', 'waited', 'reading', 'thinking', 'writing')}
    known = [own['joules'] for own in rows if 'joules' in own]; mixed = len({own['model'] for own in rows}) > 1; speeds = [speed_of(own) for own in rows if speed_of(own) is not None]
    return {**out, 'answers': len(rows), 'saved': sum(own['known'] / reads[own['model']] for own in rows if reads[own['model']]), 'joules': sum(known) if known else None, 'measured': len(known), 'mixed': mixed,
            'first': middle([first_of(own) for own in rows]), 'timed': len(speeds), 'speed': None if mixed else middle(speeds)}
def groups(rows, key, names, reads): return [{'name': name, **group([own for own in rows if own[key] == name], reads)} for name in sorted({own[key] for own in rows}, key=lambda name: (-sum(own[key] == name for own in rows), names.index(name)))]
def twin(rows, changes, models, apps, skipped, now, wish):
    """What sums.rt says, written once more from its description. `models` and `apps` are the names in the order of the files."""
    begun = min((int(own['at']) for own in rows), default=None); to = wish.get('to') or now; start = wish.get('from') if wish.get('from') is not None else start_of(day_of(begun if begun is not None else to)); start = min(start, to)
    days = max(1, math.ceil((to - start) / DAY)); at_of = lambda own: int(own['at'])
    reads = {name: middle([f32(own['read'] / f32(own['reading'])) for own in rows if own['model'] == name and own['read'] >= 512 and own['reading'] > 0]) for name in models}
    mine = [own for own in rows if wish.get('model') in (None, own['model']) and wish.get('app') in (None, own['app'])]; here = [own for own in mine if start <= at_of(own) < to]
    back = lambda at: at - days * DAY + ahead(at) - ahead(at - days * DAY); low, high = back(start), back(to); compares = wish.get('from') is not None and begun is not None and begun <= low
    old = [own for own in mine if low <= at_of(own) < high]
    first, last = day_of(start), day_of(max(to - 1, start))
    if days <= 2: step, count = 3600, max(1, math.ceil((to - start) / 3600))
    elif last - first < 62: step, count = DAY, last - first + 1
    else: weeks = math.ceil((last - first + 1) / 7); many = math.ceil(weeks / 100); step, count = many * 7 * DAY, math.ceil(weeks / many)
    by_model = groups(here, 'model', models, reads); buckets = []
    for place in range(count):
        edge = lambda place: start + place * 3600 if step == 3600 else start_of(first + place * (step // DAY))
        inside = [own for own in here if (min(count - 1, (at_of(own) - start) // 3600) if step == 3600 else (day_of(at_of(own)) - first) // (step // DAY)) == place]; parts = []
        for name in [own['name'] for own in by_model]:
            some = [own for own in inside if own['model'] == name]; speeds = [speed_of(own) for own in some if speed_of(own) is not None]
            parts.append([sum(own['written'] for own in some), len(some), sum(own['reading'] + own['writing'] for own in some), sum(own.get('joules', 0) for own in some), middle(speeds), len(speeds)])
        buckets.append({'at': edge(place), 'end': edge(place + 1), 'models': parts})
    main = wish.get('model') if wish.get('model') else by_model[0]['name'] if by_model else None; main = main if main in models else None
    edges = [4000, 16000, 64000, 128000]; lengths = [[] for _ in range(5)]
    for own in here:
        if own['model'] == main and speed_of(own) is not None: lengths[sum(own['chat'] >= edge for edge in edges)].append(speed_of(own))
    firsts = [0] * 5; hours = [[0] * 24 for _ in range(7)]; per_day = {}
    for own in here:
        firsts[sum(first_of(own) >= edge for edge in (1, 3, 10, 30))] += 1; when = datetime.datetime.fromtimestamp(at_of(own), TZ); hours[when.weekday()][when.hour] += 1; per_day[day_of(at_of(own))] = per_day.get(day_of(at_of(own)), 0) + 1
    records = []
    for name, value in (('fastest', lambda own: speed_of(own) if own['written'] >= 100 else None), ('longest', lambda own: own['written'] - own['thoughts']), ('thinking', lambda own: own['thoughts']), ('chat', lambda own: own['chat']),
                        ('saved', lambda own: own['known'] / reads[own['model']] if reads[own['model']] else None)):
        best = max((value(own) for own in here if value(own)), default=0)
        if best > 0: records.append((name, best))
    if days > 1 and per_day: records.append(('day', max(per_day.values())))
    starts = {}
    for own in changes: starts.setdefault((own['at'], own['model']), []).append(own)
    starts = sorted(starts.items(), key=lambda own: own[0][0]); told = []
    for number, ((at, model), settings) in enumerate(starts):
        at = int(at); others = [int(own[0][0]) for own in starts[:number] if own[0][1] == model]; later = [int(own[0][0]) for own in starts[number + 1:] if own[0][1] == model]
        low, high = max([at - 7 * DAY] + others[-1:]), min([at + 7 * DAY] + later[:1]); near = [(int(own['at']), speed_of(own)) for own in rows if own['model'] == model and own['chat'] <= 50000 and speed_of(own) is not None]
        sides = [[speed for when, speed in near if low <= when < at], [speed for when, speed in near if at <= when < high]]
        told.append({'number': number + 1, 'at': at, 'model': model, 'settings': [{'name': own['change'], 'from': own['from'], 'to': own['to']} for own in settings], 'whole': begun is not None and begun <= low, 'over': now >= high,
                     'before': {'timed': len(sides[0]), 'speed': middle(sides[0])}, 'after': {'timed': len(sides[1]), 'speed': middle(sides[1])}})
    return {'since': begun, 'from': start, 'to': to, 'days': days, 'all': len(rows), 'skipped': skipped, 'cut': False,
            'names': {'models': sorted({own['model'] for own in rows}, key=lambda name: (min(int(own['at']) for own in rows if own['model'] == name), models.index(name))), 'apps': sorted(apps)},
            'now': {**group(here, reads), 'models': by_model, 'apps': groups(here, 'app', apps, reads)}, 'before': {**group(old, reads), 'models': groups(old, 'model', models, reads)} if compares else None,
            'main': main, 'step': step, 'buckets': buckets, 'slow': [{'cause': cause, 'answers': sum(own.get('slow') == cause for own in here), 'seconds': sum(first_of(own) for own in here if own.get('slow') == cause)} for cause in CAUSES],
            'lengths': [{'timed': len(own), 'speed': middle(own)} for own in lengths], 'firsts': firsts, 'hours': hours, 'records': records, 'changes': told[-30:]}
def differs(one, other, path=''):
    """Where two results differ, or None. Numbers may differ a little, since those of the program have few digits."""
    if isinstance(one, dict) and isinstance(other, dict):
        if set(one) != set(other): return f'{path}: {sorted(set(one) ^ set(other))}'
        return next((own for key in one if (own := differs(one[key], other[key], f'{path}.{key}'))), None)
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        if len(one) != len(other): return f'{path}: {len(one)} and {len(other)} parts'
        return next((own for at, (a, b) in enumerate(zip(one, other)) if (own := differs(a, b, f'{path}[{at}]'))), None)
    if isinstance(one, float) or isinstance(other, float):
        if one is None or other is None or abs(one - other) > 0.06 + 2e-5 * max(abs(one), abs(other)): return f'{path}: {one} and {other}'
        return None
    return None if one == other and isinstance(one, bool) == isinstance(other, bool) else f'{path}: {one} and {other}'
def line_of(own): return json.dumps(own, separators=(',', ':')) + '\n'
def made(rng, at, model, app):
    written, writing = rng.choice([1, 5, 15, 16, 99, 100, 300, 2000]), round(rng.uniform(0.05, 60), 3); read = rng.choice([0, 10, 511, 512, 9000, 60000])
    own = {'at': at, 'model': model, 'app': app, 'chat': rng.choice([10, 3999, 4000, 20000, 50000, 50001, 128000]), 'known': rng.choice([0, 100, 30000]), 'read': read, 'written': written, 'thoughts': rng.choice([0, written // 2, written]),
           'waited': rng.choice([0, 0, 1.5, 12.25]), 'reading': round(rng.uniform(0, 40), 3), 'thinking': 0, 'writing': writing}
    if rng.random() < 0.3: own['slow'] = rng.choice(CAUSES)
    if rng.random() < 0.6: own['joules'] = round(rng.uniform(1, 9000), 1)
    return {**own, 'end': 'stop'}

def sums(folder, now, wish): return json.loads(subprocess.run([PARTS, 'sums', folder, str(now), *(str(wish.get(key) if wish.get(key) is not None else '-') for key in ('from', 'to', 'model', 'app'))], capture_output=True, text=True, timeout=60, check=True, env={**usual, 'TZ': ZONE}).stdout)
def twins(home):
    for seed in range(40):
        rng = random.Random(seed); folder = f'{home}/twin{seed}'; os.makedirs(folder)
        # Around both changes of the clock, and over up to two years.
        end = rng.choice([1743296400, 1761440400, 1767225600]) + rng.randrange(DAY); span = rng.choice([1, 2, 8, 40, 200, 800]) * DAY
        names, users = ['qwen4', 'nemo "x" ü', 'c'][:rng.randint(1, 3)], ['Web page', 'app-1', 'Other']; rows, changes, models, apps, skipped = [], [], [], [], 0
        times = sorted(end - rng.randrange(span) for _ in range(rng.choice([0, 1, 30, 400]))); files = {}
        for at in times:
            at = at + rng.randrange(1000) / 1000; month = time.strftime('%Y-%m', time.gmtime(at)); kind = rng.random()
            if kind < 0.05: own = {'at': at, 'model': rng.choice(names), 'change': rng.choice(['draft', 'ctx-size']), 'from': '', 'to': 'x'}; files.setdefault(month, []).append((line_of(own), own))
            else: own = made(rng, at, rng.choice(names), rng.choice(users)); files.setdefault(month, []).append((line_of(own), own))
        # The newest month is read first, which gives the names their order.
        for month in sorted(files, reverse=True):
            with open(f'{folder}/{month}.jsonl', 'w') as file:
                for text, own in files[month]:
                    kind = rng.random()
                    if kind < 0.04: file.write(text[:rng.randrange(1, len(text) - 2)] + rng.choice(['\n', '']) if (cut := True) else ''); skipped += 1; is_open = True
                    if kind >= 0.04 and kind < 0.06: file.write('no line\n'); skipped += 1
                    # A cut line without an end is followed by a whole one, which counts.
                    file.write(text); (changes if 'change' in own else rows).append(own)
                    if own['model'] not in models: models.append(own['model'])
                    if 'app' in own and own['app'] not in apps: apps.append(own['app'])
        now = end + rng.choice([0, 3600, 9 * DAY])
        for wish in ({}, {'from': start_of(day_of(now))}, {'from': start_of(day_of(now) - 6)}, {'from': start_of(day_of(now) - 29), 'model': names[0]}, {'from': now - 400 * DAY, 'to': now - 3 * DAY, 'app': 'app-1'}, {'model': 'none'}):
            told = sums(folder, now, wish); own = twin(rows, changes, models, apps, skipped, now, wish); told['records'] = [(one['name'], one['value']) for one in told['records']]
            if where := differs(told, own): return check('the sums are those of the twin', False, (seed, wish, where))
    check('the sums are those of the twin, over 40 random folders with broken lines, 6 questions each', True)

def mode(path): return stat.S_IMODE(os.stat(path).st_mode)
def lines_in(folder): return [json.loads(line) for name in sorted(os.listdir(folder)) if name.endswith('.jsonl') for line in open(f'{folder}/{name}')]
def files(home):
    folder = f'{home}/deep/state/stats'; old = os.umask(0)
    try: ran = [subprocess.Popen([PARTS, 'add', folder, f'model{number}', '3000', str(64 << 20)], stderr=subprocess.PIPE, text=True) for number in range(4)]
    finally: os.umask(old)
    told = [own.communicate(timeout=60)[1] for own in ran]; rows = lines_in(folder)
    right = all([own['written'] for own in rows if own['model'] == f'model{number}'] == list(range(1, 3001)) for number in range(4))
    check('four programs write at once, and no line is lost or mixed', right and not any(told), (len(rows), told))
    check('the folder is 0700 and each file 0600', mode(folder) == 0o700 and all(mode(f'{folder}/{name}') == 0o600 for name in os.listdir(folder)), [(name, oct(mode(f'{folder}/{name}'))) for name in os.listdir(folder)])
    month = [name for name in os.listdir(folder) if name.endswith('.jsonl')][-1]; os.chmod(folder, 0o755); os.chmod(f'{folder}/{month}', 0o644)
    def add(count, most, where=folder): return subprocess.run([PARTS, 'add', where, 'late', str(count), str(most)], capture_output=True, text=True, timeout=60).stderr
    add(1, 64 << 20); check('open rights are closed again', mode(folder) == 0o700 and mode(f'{folder}/{month}') == 0o600, oct(mode(folder)))
    size = os.path.getsize(f'{folder}/{month}')
    for name in ('2020-01', '2020-02'): open(f'{folder}/{name}.jsonl', 'w').write('x' * 1000)
    open(f'{folder}/notes.txt', 'w').write('mine'); told = add(1, size + 1500); names = os.listdir(folder)
    check('beyond the limit the oldest month goes, and nothing else', '2020-01.jsonl' not in names and '2020-02.jsonl' in names and 'notes.txt' in names and month in names and 'is deleted' in told, (names, told))
    size = os.path.getsize(f'{folder}/{month}'); told = add(5, 1000)
    check('a month that is too long by itself stays, and gets no more', os.path.getsize(f'{folder}/{month}') == size and told.count("can't be written") == 1, told)
    blocked = f'{home}/file'; open(blocked, 'w').close(); told = add(700, 1 << 20, f'{blocked}/stats'); check('without a place there is one warning', told.count("can't be written") == 1, told)
    def small(): signal.signal(signal.SIGXFSZ, signal.SIG_IGN); resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000))
    told = subprocess.run([PARTS, 'add', f'{home}/full', 'late', '700', str(1 << 20)], capture_output=True, text=True, timeout=60, preexec_fn=small).stderr; add(1, 1 << 20, f'{home}/full'); name = next(name for name in os.listdir(f'{home}/full') if name.endswith('.jsonl'))
    now = int(time.time()); told_after = sums(f'{home}/full', now + 9, {}); check('a full disk gives one warning, and the line that was cut there harms no other', told.count("can't be written") == 1 and told_after['skipped'] == 1 and told_after['all'] == 1 + open(f'{home}/full/{name}').read()[:1000].count('}\n'), (told, told_after['skipped'], told_after['all']))

def command(home):
    env = {**usual, 'HOME': home, 'TZ': ZONE, 'CUDA_VISIBLE_DEVICES': ''}; folder = f'{home}/.local/state/rattlenode/stats'
    def run(*words, **more): own = subprocess.run([PROGRAM, 'stats', *words], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env={**env, **more}); return own.returncode, own.stdout, own.stderr
    code, out, err = run(); check('without lines', code == 0 and 'Nothing is counted yet' in out and not os.path.exists(f'{home}/.local'), (out, err))
    os.makedirs(folder); rng = random.Random(1); now = time.time(); rows = [made(rng, round(now - rng.randrange(1, 40) * DAY - 5, 3), name, 'app') for name in ('qwen4', 'nemochonk') for _ in range(60)] + [made(rng, now - 1, 'qwen4', 'app')]
    for own in sorted(rows, key=lambda own: own['at']): open(f"{folder}/{time.strftime('%Y-%m', time.gmtime(own['at']))}.jsonl", 'a').write(line_of(own))
    open(f"{folder}/{time.strftime('%Y-%m', time.gmtime(now))}.jsonl", 'a').write('{"at":17')
    for words, days in ((('today',), 0), ((), 6), (('week',), 6), (('month',), 29), (('all',), None)):
        code, out, err = run(*words); here = [own for own in rows if days is None or own['at'] >= start_of(day_of(int(now)) - days)]
        first = out.split('\n')[0].replace(',', ''); check(f"stats {' '.join(words)}", code == 0 and not err and f' {len(here)} answer' in first and f" {sum(own['written'] for own in here)} tokens" in first and '\x1b' not in out and '1 line ' in out, (out, err, len(here)))
        told = json.loads(run(*words, '--json')[1]); own = middle([speed_of(own) for own in here if own['model'] == 'qwen4' and speed_of(own)]); seen = next(one['speed'] for one in told['now']['models'] if one['name'] == 'qwen4'); check('  and its numbers', told['now']['answers'] == len(here) and abs(own - seen) < 0.01, (own, seen))
    check('wide lines are few', max(len(line) for line in out.split('\n')) <= 130, out)
    for words in (('yesterday',), ('--fast',), ('today', 'week'), ('--yes',), ('clear', '--json')): code, out, err = run(*words); check(f"refuses {' '.join(words)}", code != 0 and 'stats [today|week|month|all]' in err and not out, (out, err))
    code, out, err = run('clear'); check('clear without a terminal is refused', code != 0 and '--yes' in err and os.listdir(folder), (out, err))
    open(f'{folder}/notes.txt', 'w').close(); code, out, err = run('clear', '--yes'); check('clear --yes deletes the lines, and nothing else', code == 0 and os.listdir(folder) == ['notes.txt'], (out, err, os.listdir(folder)))
    # A terminal is asked.
    import pty
    for answer, left in ((b'n\n', 1), (b'y\n', 0)):
        open(f'{folder}/2026-01.jsonl', 'w').close(); one, other = pty.openpty(); own = subprocess.Popen([PROGRAM, 'stats', 'clear'], stdin=other, stdout=subprocess.PIPE, env=env); os.write(one, answer); out = own.communicate(timeout=30)[0].decode(); os.close(one); os.close(other)
        check(f'clear asks, and {answer.decode().strip()} is heard', '[y/N]' in out and ('2026-01.jsonl' in os.listdir(folder)) == bool(left), out)
    text = ''.join(line_of(made(rng, round(now - 60 * DAY + number * 5, 3), rng.choice(['qwen4', 'nemochonk']), 'app')) for number in range(10000)); name = f"{folder}/{time.strftime('%Y-%m', time.gmtime(now))}.jsonl"
    with open(name, 'w') as file:
        for _ in range(100): file.write(text)
    since = time.time(); told = json.loads(run('all', '--json')[1]); took = time.time() - since; most = int(subprocess.run(['/usr/bin/env', 'python3', '-c', f'import resource,subprocess,os; subprocess.run([{PROGRAM!r},"stats","all","--json"],stdout=subprocess.DEVNULL); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)'], capture_output=True, text=True, env=env).stdout)
    check(f'1,000,000 lines in {took:.2f} s and {most / 1024:.0f} MiB (at most 5 s and 400 MiB)', told['all'] == 1000000 and took < 5 and most < 400 << 10, (told['all'], took, most)); os.remove(name)

def ask(port, method, path, body=None, **headers):
    line = http.client.HTTPConnection('127.0.0.1', port, timeout=60); line.request(method, path, json.dumps(body) if body is not None else None, {'Content-Type': 'application/json', **{key.replace('_', '-'): own for key, own in headers.items()}}); own = line.getresponse(); return own.status, own.read().decode()
def free(): own = socket.socket(); own.bind(('127.0.0.1', 0)); port = own.getsockname()[1]; own.close(); return port
def routed(home):
    folder = f'{home}/.local/state/rattlenode/stats'; os.makedirs(folder); rng = random.Random(3); now = time.time(); names = ['qwen4', '=1+1', ' -a"b', '@x;y']
    rows = [made(rng, round(now - DAY + number, 3), rng.choice(names), 'app') for number in range(300)]
    for own in rows: open(f"{folder}/{time.strftime('%Y-%m', time.gmtime(own['at']))}.jsonl", 'a').write(line_of(own))
    open(f'{home}/x.gguf', 'w').write('GGUF'); open(f'{home}/models.ini', 'w').write(f'[one]\nmodel = {home}/x.gguf\ncount-answers = yes\n'); open(f'{home}/key', 'w').write('secret\n'); port = free()
    server = subprocess.Popen([PROGRAM, '--models', f'{home}/models.ini', '--port', str(port), '--api-key-file', f'{home}/key', '--allow-origin', 'tauri://app'], env={**usual, 'HOME': home, 'CUDA_VISIBLE_DEVICES': '', 'TZ': ZONE}, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(100):
            try: ask(port, 'GET', '/health'); break
            except OSError: time.sleep(0.1)
        key = {'Authorization': 'Bearer secret'}; app = {'Origin': 'tauri://app', **key}
        check('/stats needs the key', ask(port, 'GET', '/stats')[0] == 401 and ask(port, 'DELETE', '/stats')[0] == 401 and ask(port, 'GET', '/stats/table')[0] == 401)
        code, body = ask(port, 'GET', '/stats', **key); told = json.loads(body); check('/stats of the server for several models', code == 200 and told['counting'] is True and told['now']['answers'] == 300, body)
        code, body = ask(port, 'GET', '/stats?model=%3D1%2B1&from=1', **key); check('one model', code == 200 and json.loads(body)['now']['answers'] == sum(own['model'] == '=1+1' for own in rows), body[:300])
        check('a wrong question', ask(port, 'GET', '/stats?from=x', **key)[0] == 400 and ask(port, 'POST', '/stats', {}, **key)[0] == 405)
        code, body = ask(port, 'GET', '/stats/table', **key); table = list(csv.DictReader(io.StringIO(body))); check('the table has all lines, and no name begins a formula', code == 200 and len(table) == 300 and {own['model'] for own in table} == {'qwen4', "'=1+1", "' -a\"b", "'@x;y"} and all(float(one['written']) == own['written'] and float(one['at']) == own['at'] for one, own in zip(table, rows)), body[:600])
        check('a page of --allow-origin reads, but may not delete', ask(port, 'GET', '/stats', **app)[0] == 200 and ask(port, 'DELETE', '/stats', **app)[0] == 403 and lines_in(folder))
        check('other pages may nothing', ask(port, 'GET', '/stats', Origin='http://evil.example', **key)[0] == 403 and ask(port, 'DELETE', '/stats', Origin='http://evil.example', **key)[0] == 403 and lines_in(folder))
        # Many at once, which only one after the other computes.
        found = []; many = [threading.Thread(target=lambda: found.append(ask(port, 'GET', '/stats', **key)[0])) for _ in range(12)]; [own.start() for own in many]; [own.join() for own in many]; check('12 questions at once', found == [200] * 12, found)
        check('DELETE deletes', ask(port, 'DELETE', '/stats', Origin=f'http://127.0.0.1:{port}', **key)[0] == 200 and not os.listdir(folder) and json.loads(ask(port, 'GET', '/stats', **key)[1])['all'] == 0, os.listdir(folder))
    finally: server.send_signal(signal.SIGTERM); server.communicate(timeout=30)

# ---- with a model ----
def real(home, model, options, program=PROGRAM):
    folder = f'{home}/.local/state/rattlenode/stats'; plant = ['quokkazebra', 'wombatflute', 'lemurkettle', 'narwhalspoon', 'pangolinharp']; is_file = os.path.isfile(model); name = 'check-model' if is_file else model
    env = {**usual, 'HOME': home, 'HF_HOME': os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'RATTLESNAKE_SETTINGS': f'{home}/settings.ini'}
    def begin(count):
        port = free(); words = ['-m', os.path.abspath(model), '--serve', '--alias', name, '--ctx-size', '8192'] if is_file else ['serve', model]
        log = open(f'{home}/log', 'a'); server = subprocess.Popen([program, *words, '--port', str(port), '--count-answers', count, *options], env=env, stderr=log, stdout=log); since = time.time()
        while time.time() - since < 600:
            if server.poll() is not None: print(open(f'{home}/log').read()[-3000:]); sys.exit('the server ended')
            try:
                if ask(port, 'GET', '/health')[0] == 200: return server, port
            except OSError: pass
            time.sleep(0.5)
        server.kill(); sys.exit('the server did not begin')
    def finish(server):
        server.send_signal(signal.SIGTERM); server.wait(timeout=120)
    def rows(): return [own for own in lines_in(folder) if 'written' in own] if os.path.isdir(folder) else []
    def until(count):
        since = time.time()
        while len(rows()) < count and time.time() - since < 10: time.sleep(0.05)
        return rows()
    os.makedirs(folder); open(f'{folder}/last-settings', 'w').write(json.dumps({'model': name, 'settings': 'ctx-size=1024'}) + '\n')
    server, port = begin('yes')
    try:
        body = {'messages': [{'role': 'system', 'content': f'Your name is {plant[0]}.'}, {'role': 'user', 'content': f'Say the word {plant[1]} and the word {plant[4]}, and then count to forty.'}], 'max_tokens': 120, 'temperature': 0,
                'tools': [{'type': 'function', 'function': {'name': plant[2], 'description': f'Reads /home/{plant[3]}.txt', 'parameters': {'type': 'object', 'properties': {plant[3]: {'type': 'string'}}}}}]}
        code, text = ask(port, 'POST', '/v1/chat/completions', body, User_Agent='check-app/1.0 (secret words)'); times = json.loads(text)['timings']; own = until(1)[0]
        near = lambda one, other: abs(one - other / 1e3) < 0.002
        check('a line for each answer, with the numbers of `timings`', (own['known'], own['read'], own['written'], own['thoughts']) == (times['cache_n'], times['prompt_n'], times['predicted_n'], times['thought_n']) and near(own['reading'], times['prompt_ms'])
              and near(own['writing'], times['predicted_ms']) and near(own['waited'], times['waited_ms']) and near(own['thinking'], times['thought_ms']) and own['chat'] == own['known'] + own['read'] and own['app'] == 'check-app' and own['model'] == name and own.get('drafted', 0) == times.get('draft_n', 0), (own, times))
        changes = [own for own in lines_in(folder) if 'change' in own]; ctx = [own for own in changes if own['change'] == 'ctx-size']; check('the changed setting is told', len(ctx) == 1 and ctx[0]['from'] == '1024', changes)
        found = []; long = {'messages': [{'role': 'user', 'content': 'Write a long story about the sea.'}], 'max_tokens': 200}
        two = [threading.Thread(target=lambda: found.append(json.loads(ask(port, 'POST', '/v1/chat/completions', long, Origin=f'http://127.0.0.1:{port}', User_Agent='Mozilla/5.0')[1])['timings'])) for _ in range(2)]; [one.start() for one in two]; [one.join() for one in two]
        own = until(3)[1:3]; check('two at once have a line each, and their own numbers', len(own) == 2 and all(abs(one['waited'] - other['waited_ms'] / 1e3) < 0.002 and one['written'] == other['predicted_n'] and abs(one['writing'] - other['predicted_ms'] / 1e3) < 0.002 for one, other in zip(sorted(own, key=lambda one: one['waited']), sorted(found, key=lambda one: one['waited_ms']))) and all(one['app'] == 'Web page' for one in own), (own, found))
        # A stream that the client leaves.
        line = http.client.HTTPConnection('127.0.0.1', port, timeout=60); line.request('POST', '/v1/chat/completions', json.dumps({**long, 'stream': True, 'max_tokens': 2000}), {'Content-Type': 'application/json'}); answer = line.getresponse(); [answer.readline() for _ in range(40)]; answer.close(); line.close()
        own = until(4)[3]; check('an answer that was left has a line', own['end'] == 'left' and 5 < own['written'] < 2000 and own['app'] == 'Other', own)
        told = json.loads(ask(port, 'GET', '/stats')[1]); all_rows = rows(); check('/stats adds them up', told['counting'] and told['now']['answers'] == 4 and told['now']['written'] == sum(one['written'] for one in all_rows), (told['now'], all_rows))
        long_ones = [one for one in all_rows if one['reading'] + one['writing'] > 4]; print(f"       energy is known for {sum('joules' in one for one in all_rows)} of 4 answers ({len(long_ones)} took over 4 s): {[(round(one['reading'] + one['writing'], 1), one.get('joules')) for one in all_rows]}")
        if long_ones: check('with a card, the energy of a long answer is known and possible', all('joules' in one and 5 < one['joules'] / (one['reading'] + one['writing']) < 1500 for one in long_ones) or '--backend' in options, all_rows)
        # The server ends while an answer is written.
        def late():
            try: ask(port, 'POST', '/v1/chat/completions', long)
            except (OSError, http.client.HTTPException): pass
        one = threading.Thread(target=late); one.start(); time.sleep(0.5)
    finally: finish(server)
    one.join(); check('an answer that is written while the server ends has its line too', len(rows()) == 5, rows()[4:])
    seen = [(path, word) for place, _, files in os.walk(f'{home}/.local') for path in (os.path.join(place, file) for file in files) for word in (*plant, 'secret words', home, 'Mozilla') if word.encode() in open(path, 'rb').read()]
    check('no planted word is in any file', not seen, seen); before = {file: open(f'{folder}/{file}').read() for file in os.listdir(folder)}
    server, port = begin('no')
    try: ask(port, 'POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Hello'}], 'max_tokens': 30}); time.sleep(1); told = json.loads(ask(port, 'GET', '/stats')[1]); check('--count-answers no writes nothing, and says so', told['counting'] is False and {file: open(f'{folder}/{file}').read() for file in os.listdir(folder)} == before, told['counting'])
    finally: finish(server)

with tempfile.TemporaryDirectory() as home:
    if len(sys.argv) > 2: real(home, sys.argv[2], sys.argv[3:])
    else:
        ran = subprocess.run([PARTS, 'check', f'{home}/parts'], capture_output=True, text=True, timeout=60); check('the parts by themselves', ran.returncode == 0 and ran.stdout.endswith('all right\n'), ran.stdout + ran.stderr)
        open(f'{home}/x.gguf', 'w').close(); pretends = lambda home: real(home, f'{os.path.dirname(home)}/x.gguf', [], f'{ROOT}/bazel-bin/tests/serve/beside')
        for number, part in enumerate((twins, files, command, routed, pretends)): os.makedirs(f'{home}/{number}'); part(f'{home}/{number}')
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

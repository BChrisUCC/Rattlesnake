#!/bin/bash
# tools/report.sh [qwen4|nemochonk|muse|all] [LABEL]: a whole speed report. Each model is loaded once by tools/speed.sh with its run script's context, batch,
# threads and draft, and reads texts of 300, 2,048 and 8,000 tokens, each 3 times after one answer that isn't counted. TOKENS (128) are written after each.
# The report has the medians and is compared with the report before. It is printed and kept in logs/report/, with its numbers as .json beside it.
# The texts are token numbers in logs/report/ids/MODEL_ids. A missing file is taken from logs/speed/MODEL_ids if that has all three lengths, and else made
# from the .md files with the server's /tokenize, which loads the model once more. BIN= is another build. It refuses if the cards are in use.
cd "$(dirname "$0")/.." || exit 1
exec python3 -I - "$@" <<'END'
import glob, hashlib, http.client, json, os, re, socket, statistics, subprocess, sys, threading, time

USAGE = 'tools/report.sh [qwen4|nemochonk|muse|all] [LABEL]'
MODELS = dict(qwen4=('run-qwen4.sh', '40G'), nemochonk=('run-nemochonk.sh', '57G'), muse=('run-muse-glimmer.sh', '40G'))
SIZES = (300, 2048, 8000)
RUNS = 3
args = sys.argv[1:]
which = args[0] if args else 'all'
if len(args) > 2 or which not in [*MODELS, 'all']: sys.exit(USAGE)
label = args[1] if len(args) > 1 else 'report'
if not re.fullmatch(r'[\w.-]+', label): sys.exit('LABEL may have letters, digits, dots, dashes and underscores')
program = os.environ.get('BIN') or 'bazel-bin/app/rattlenode'
tokens = os.environ.get('TOKENS') or '128'


def ran(*command):
    try: return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired): return ''


def free_cards():
    try: busy = subprocess.run(['nvidia-smi', '--query-compute-apps=name,used_memory', '--format=csv,noheader'], capture_output=True, text=True)
    except OSError: sys.exit('nvidia-smi is missing')
    if busy.returncode: sys.exit('nvidia-smi failed: ' + busy.stdout + busy.stderr)
    if busy.stdout.strip(): sys.exit('the cards are in use:\n' + busy.stdout.strip())


def script_of(name):
    """The settings and the model file of a run script, as it has them with nothing set from outside."""
    text = open(MODELS[name][0]).read()
    def own(word, other=None):
        found = re.search(rf'^{word}=(?:\$\{{{word}:-)?([\w.]+)\}}?$', text, re.M)
        return found[1] if found else other
    model = re.search(r'^MODEL=\$\{\w+:-(.+)\}$', text, re.M)[1]
    draft = own('DRAFT_DEFAULT', 'none')
    draft_k = own('DRAFT_K_DEFAULT', '4')
    # run-muse-glimmer.sh upgrades DRAFT_DEFAULT to `model` when the dflash file exists beside the model.
    if name == 'muse' and 'dflash' in text:
        dflash = os.path.join(os.path.dirname(model), 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf')
        if os.access(dflash, os.R_OK):
            draft = 'model'
            draft_k = '2'
    options = ['--ctx-size', own('CONTEXT_DEFAULT'), '--batch-size', own('BATCH_DEFAULT', '1024'), '--threads', own('THREADS', '8'),
               '--draft', draft, '--draft-k', draft_k]
    return options, model


def lengths_in(path):
    """One line of each length, or None."""
    if not os.path.exists(path): return None
    found = {}
    for line in open(path):
        found.setdefault(len(line.split()), ' '.join(line.split()))
    return [found[size] for size in SIZES] if all(size in found for size in SIZES) else None


def made(name):
    """The three texts, from the .md files and the model's own tokenizer."""
    model = script_of(name)[1]
    text = ''.join(open(path, encoding='utf-8').read() for path in ['README.md', *sorted(glob.glob('docs/*.md'))] if os.path.exists(path))
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
    print(f'{name}: no texts yet. Loading the model to make them with /tokenize', flush=True)
    server = subprocess.Popen(['tools/capped.sh', MODELS[name][1], program, '-m', model, '--serve', '--port', str(port), '--ctx-size', '4096', '--threads', '8'], stderr=subprocess.PIPE, text=True)
    log = []
    threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
    try:
        while not any('listening' in line for line in log):
            if server.poll() is not None: raise RuntimeError('the server ended:\n' + ''.join(log[-20:]))
            time.sleep(.2)
        line = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
        while True:
            line.request('POST', '/tokenize', json.dumps(dict(content=text)), {'Content-Type': 'application/json'})
            numbers = json.loads(line.getresponse().read())['tokens']
            if len(numbers) >= max(SIZES): break
            if not text: raise RuntimeError('no text to make tokens of')
            text += text
    finally:
        server.terminate(); server.wait()
    return [' '.join(map(str, numbers[:size])) for size in SIZES]


def texts_of(name):
    path = f'logs/report/ids/{name}_ids'
    lines = lengths_in(path) or lengths_in(f'logs/speed/{name}_ids') or made(name)
    os.makedirs('logs/report/ids', exist_ok=True)
    with open(path, 'w') as out: out.write('\n'.join(lines) + '\n')
    return lines


def follow(name, path, count, over):
    """A line for each answer that is finished, with the time left by those so far. Nothing is written while one is measured."""
    done, begun, order = 0, None, ['first, not counted'] + [f'{size} tokens, run {run} of {RUNS}' for size in SIZES for run in range(1, RUNS + 1)]
    while not over.wait(1):
        try: told = open(path).read()
        except OSError: continue
        if begun is None and 'loaded in' in told: begun = time.time(); print(f'  {name} is loaded', flush=True)
        now = len(re.findall(r'^read \d+ tokens at', told, re.M))
        if begun is None or now <= done: continue
        done = now; left = (time.time() - begun) / done * (count - done)
        print(f'  answer {done} of {count} ({order[min(done, count) - 1]}) is done' + (f', about {left:.0f} s left' if done < count else ''), flush=True)


def measure(name, stamp):
    free_cards()
    lines = texts_of(name)
    # The first answer after a start is slower, so one comes before those that count.
    runs = [lines[0]] + [line for line in lines for _ in range(RUNS)]
    ids = f'logs/report/ids/{name}_runs'
    with open(ids, 'w') as out: out.write('\n'.join(runs) + '\n')
    options = script_of(name)[0]
    print(f'{name}: {len(runs)} answers of {tokens} tokens, {" ".join(options)}', flush=True)
    log = f'logs/speed/{name}-{label}-{stamp}'
    over = threading.Event()
    if sys.stdout.isatty(): threading.Thread(target=follow, args=(name, log + '.err', len(runs), over), daemon=True).start()
    result = subprocess.run(['tools/speed.sh', name, f'{label}-{stamp}', *options], env=dict(os.environ, IDS=ids, TOKENS=tokens, BIN=program), capture_output=True, text=True)
    over.set()
    told = open(log + '.err').read() if os.path.exists(log + '.err') else result.stdout + result.stderr
    loaded = re.search(r'loaded in ([\d.]+) s', told)
    pattern = r'^read (\d+) tokens at ([\d.]+)/s, \d+ more were known, first token after ([\d.]+) s, wrote \d+ at ([\d.]+)/s'
    reads = [line for line in told.splitlines() if re.match(pattern, line)]
    if result.returncode or not loaded or len(reads) != len(runs):
        raise RuntimeError(f'tools/speed.sh ended with {result.returncode}, {len(reads)} of {len(runs)} answers, see {log}.err\n' + (result.stdout + result.stderr)[-1500:])
    answers = [re.match(pattern, line).groups() for line in reads[1:]]
    sizes = {}
    for k, size in enumerate(SIZES):
        own = answers[k * RUNS:(k + 1) * RUNS]
        sizes[str(size)] = dict(read=statistics.median(float(a[1]) for a in own), first=statistics.median(float(a[2]) for a in own), write=statistics.median(float(a[3]) for a in own))
    most = lambda pattern: max((int(own) for own in re.findall(pattern, told)), default=None)
    cpu, heat = None, {}
    for line in open(log + '.watch'):
        parts = line.split(None, 4)
        if len(parts) < 5 or not parts[2].isdigit(): continue
        cpu = max(cpu or 0, int(parts[2]) / 1000)
        for number, card in enumerate(own for own in parts[4].split(';') if own.strip()):
            fields = [own.strip() for own in card.split(',')]
            if len(fields) > 1 and fields[1].isdigit(): heat[number] = max(heat.get(number, 0), int(fields[1]))
    return dict(sizes=sizes, load=float(loaded[1]), ram=most(r'RAM (\d+) MiB'), cards={str(n): most(rf'card {n} (\d+) MiB') for n in (0, 1)}, swap=most(r'(\d+) bytes in swap'),
                cpu_heat=cpu, card_heat={str(n): own for n, own in heat.items()}, options=' '.join(options), tokens=tokens,
                texts=hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:12], log=log)


def versions():
    commit = ran('git', 'rev-parse', '--short', 'HEAD') + (' with uncommitted changes' if ran('git', 'status', '--porcelain', '--untracked-files=no') else '')
    driver = '; '.join(ran('nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader').splitlines())
    nvcc = re.search(r'release ([\d.]+)', ran('/usr/local/cuda-12.9/bin/nvcc', '--version'))
    built = time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(program))) if os.path.exists(program) else 'missing'
    return dict(commit=commit, program=f'{program}, built {built}', cards=driver, cuda=nvcc[1] if nvcc else 'unknown', kernel=os.uname().release,
                rattle=ran('git', '-C', '/mnt/Stuff/rattle', 'rev-parse', '--short', 'HEAD') or 'unknown', power_mode=ran('powerprofilesctl', 'get') or 'unknown')


def before(name):
    """The newest earlier report that has this model."""
    for path in sorted(glob.glob('logs/report/*.json'), reverse=True):
        try:
            own = json.load(open(path))
            if name in own['models']: return path, own['date'], own['versions']['commit'], own['models'][name]
        except (ValueError, KeyError, OSError): pass
    return None


def against(now, then, digits=1):
    if then is None: return '-'
    return f'{then:.{digits}f} ({100 * (now - then) / then:+.1f}%)' if then else f'{then:.{digits}f}'


if not os.path.isfile(program): sys.exit(f'{program} is missing. Build it with: tools/build.sh //app:rattlenode')
free_cards()
os.makedirs('logs/speed', exist_ok=True); os.makedirs('logs/report', exist_ok=True)
stamp = time.strftime('%Y-%m-%d_%H%M%S')
report = dict(date=time.strftime('%Y-%m-%d %H:%M %Z'), label=label, versions=versions(), models={})
failed = []
for name in (MODELS if which == 'all' else [which]):
    try: report['models'][name] = measure(name, stamp)
    except (RuntimeError, OSError, ValueError, KeyError, http.client.HTTPException) as error:
        failed.append(name); print(f'{name}: FAILED: {error}', flush=True)
if not report['models']: sys.exit('no model was measured')

out = [f'# Speed report: {label}, {report["date"]}', '']
out += [f'- {key.replace("_", " ")}: {value}' for key, value in report['versions'].items()]
out += ['', f'Medians of {RUNS} runs, greedy. "before" is the newest earlier report with the model, and in brackets the change of the new number against it.', '',
        '| Model | Text, tokens | Reading tok/s | before | Writing tok/s | before | First token, s | before |', '|---|---|---|---|---|---|---|---|']
facts = ['', '| Model | Load s | before | RAM MiB | before | Card 0 MiB | before | Card 1 MiB | before | Bytes in swap | Hottest CPU °C | Hottest cards °C |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
notes = ['']
for name, now in report['models'].items():
    old = before(name); then = old[3] if old else None
    if old:
        differs = [what for what, key in (('settings', 'options'), ('tokens written', 'tokens'), ('texts', 'texts')) if then.get(key) != now[key]]
        notes.append(f'- {name}: compared with {old[0]} ({old[1]}, commit {old[2]})' + (f'. Its {", ".join(differs)} differ, so the numbers do not compare directly' if differs else ''))
    else:
        notes.append(f'- {name}: no earlier report')
    notes.append(f'  Options {now["options"]}, {now["tokens"]} tokens written; the output of the program is in {now["log"]}.err')
    for size, own in now['sizes'].items():
        was = then['sizes'].get(size, {}) if then else {}
        out.append(f'| {name} | {size} | {own["read"]:.1f} | {against(own["read"], was.get("read"))} | {own["write"]:.1f} | {against(own["write"], was.get("write"))} | {own["first"]:.2f} | {against(own["first"], was.get("first"), 2)} |')
    was = then or {}
    known = lambda value, old, digits=0: ('-' if value is None else f'{value:.{digits}f}', '-' if value is None else against(value, old, digits))
    cells = [*known(now['load'], was.get('load'), 1), *known(now['ram'], was.get('ram'))]
    for card in ('0', '1'): cells += known(now['cards'][card], (was.get('cards') or {}).get(card))
    cells += ['-' if now['swap'] is None else str(now['swap']), '-' if now['cpu_heat'] is None else f'{now["cpu_heat"]:.0f}', ', '.join(map(str, now['card_heat'].values())) or '-']
    facts.append(f'| {name} | ' + ' | '.join(cells) + ' |')
text = '\n'.join(out + facts + notes + ([f'- FAILED, not measured: {", ".join(failed)}'] if failed else [])
                 + ['- Load time is one load, and the model file may or may not have been in the page cache.']) + '\n'
with open(f'logs/report/{stamp}-{label}.md', 'w') as file: file.write(text)
with open(f'logs/report/{stamp}-{label}.json', 'w') as file: json.dump(report, file, indent=1)
print('\n' + text + f'\nKept in logs/report/{stamp}-{label}.md')
sys.exit(bool(failed))
END

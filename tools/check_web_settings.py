#!/usr/bin/env python3
"""check_web_settings.py PROGRAM: the settings behind the page: who may ask, what is refused, saving, starting again in place, and falling back. It makes
up a tiny model that writes nonsense on the processor, in a folder of its own, so it needs no real model and no card, and changes nothing of the user's.
Usage: tools/capped.sh 6G python3 tools/check_web_settings.py bazel-bin/app/rattlenode"""
import http.client, json, os, pty, re, signal, socket, stat, struct, subprocess, sys, tempfile, threading, time
bad = 0; program = os.path.abspath(sys.argv[1]); root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-900:]}'), flush=True)

def tiny(path):
    """A model of Muse Glimmer's kind with one small block and random weights."""
    text = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
    pair = lambda key, kind, value: text(key) + struct.pack('<I', kind) + value
    number = lambda key, value: pair(key, 4, struct.pack('<I', value)); real = lambda key, value: pair(key, 6, struct.pack('<f', value))
    some = lambda key, kind, all, form: pair(key, 9, struct.pack('<IQ', kind, len(all)) + (b''.join(map(text, all)) if kind == 8 else struct.pack(f'<{len(all)}{form}', *all)))
    # The letters that GPT-2 writes for all bytes, and the marks of this kind of model.
    usual = [*range(0x21, 0x7f), *range(0xa1, 0xad), *range(0xae, 0x100)]; others = [byte for byte in range(256) if byte not in usual]
    marks = ['<|start|>', '<|message|>', '<|eom|>', '<|eot|>', '<|end_of_text|>']; tokens = [chr(byte) for byte in usual] + [chr(256 + at) for at in range(len(others))] + ['\u0120t'] + marks
    hidden, ffn, size = 64, 128, 32; own = 'muse-glimmer.'
    pairs = [pair('general.architecture', 8, text('muse-glimmer')), pair('general.name', 8, text('Tiny')), number(own + 'block_count', 1), number(own + 'embedding_length', hidden),
             number(own + 'feed_forward_length', ffn), number(own + 'attention.head_count', 2), number(own + 'attention.head_count_kv', 1), number(own + 'attention.key_length', size),
             number(own + 'attention.value_length', size), some(own + 'attention.sliding_window_pattern', 7, [False], '?'), number(own + 'attention.sliding_window', 1024),
             real(own + 'attention.layer_norm_rms_epsilon', 1e-5), real(own + 'rope.freq_base', 1e6), number(own + 'context_length', 8192), pair('tokenizer.ggml.model', 8, text('gpt2')),
             pair('tokenizer.ggml.pre', 8, text('qwen2')), some('tokenizer.ggml.tokens', 8, tokens, ''), some('tokenizer.ggml.token_type', 5, [1] * 257 + [3] * len(marks), 'i'),
             some('tokenizer.ggml.merges', 8, ['\u0120 t'], '')]
    shapes = {'token_embd': (hidden, len(tokens)), 'output_norm': (hidden,), 'output': (hidden, len(tokens)), **{f'blk.0.{name}': (hidden,) for name in ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm')},
              'blk.0.attn_q': (hidden, 2 * size), 'blk.0.attn_gate': (hidden, 2 * size), 'blk.0.attn_k': (hidden, size), 'blk.0.attn_v': (hidden, size), 'blk.0.attn_output': (2 * size, hidden),
              'blk.0.attn_q_norm': (size,), 'blk.0.attn_k_norm': (size,), 'blk.0.ffn_gate': (hidden, ffn), 'blk.0.ffn_up': (hidden, ffn), 'blk.0.ffn_down': (ffn, hidden)}
    infos, data, seed = [], b'', 1
    for name, shape in shapes.items():
        infos.append(text(name + '.weight') + struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, 0, len(data))); count = shape[0] * (shape[1] if len(shape) > 1 else 1); values = []
        for _ in range(count): seed = seed * 48271 % 2147483647; values.append(1.0 if 'norm' in name else (seed / 2147483647 - .5) / 4)
        data += struct.pack(f'<{count}f', *values); data += bytes(-len(data) % 32)
    head = b'GGUF' + struct.pack('<IQQ', 3, len(infos), len(pairs)) + b''.join(pairs) + b''.join(infos); open(path, 'wb').write(head + bytes(-len(head) % 32) + data)

# The table that the page shows, against the flags that the program takes.
table = json.load(open(f'{root}/app/src/settings.json')); rows = [row for group in table['groups'] for row in group['settings']]; keys = [row['key'] for row in rows]
usual = {k: v for k, v in os.environ.items() if not k.startswith(('RATTLE', 'HF_', 'XDG_'))}
flags = {word[2:] for word in re.split(r'[^A-Za-z0-9-]', subprocess.run([program, 'help', 'all'], capture_output=True, text=True, timeout=30).stdout) if word.startswith('--') and len(word) > 2} - {'undo', 'follow', 'json', 'markdown', 'whole', 'adapter', 'layers'}   # these belong to `connect`, `logs`, `stats`, `bench` and `directions`
names = {line.split()[0] for line in subprocess.run([program, 'config', 'names'], capture_output=True, text=True, timeout=30).stdout.split('\n\n')[0].splitlines()}
check('each flag is in the table, or among those that are no setting of a server', not flags - set(keys) - set(table['elsewhere']), flags - set(keys) - set(table['elsewhere']))
check('the table has no unknown name', not set(keys) - flags - names and not set(table['elsewhere']) - flags, (set(keys) - flags - names, set(table['elsewhere']) - flags))
check('what can be changed in the table can stand in the file', not {row['key'] for row in rows if 'locked' not in row} - names and not {row['key'] for row in rows if 'locked' in row} & (names - {'unload-after'}),
      ({row['key'] for row in rows if 'locked' not in row} - names, {row['key'] for row in rows if 'locked' in row} & names))
check('each name once, with all texts', len(keys) == len(set(keys)) and not set(keys) & set(table['elsewhere']) and all(row['name'] and row['note'] and row['kind'] in ('whole', 'number', 'text', 'switch', 'path', 'choice') and 'auto' in row for row in rows)
      and all('low' in row for row in rows if row['kind'] in ('whole', 'number')) and all(row.get('choices') for row in rows if row['kind'] == 'choice') and not set(table['common']) - set(keys))

with tempfile.TemporaryDirectory() as home:
    env = {**usual, 'HOME': home, 'CUDA_VISIBLE_DEVICES': ''}; file = f'{home}/.config/rattlesnake/settings.ini'; os.makedirs(os.path.dirname(file)); os.makedirs(f'{home}/models'); tiny(f'{home}/models/tiny.gguf')
    def free():
        with socket.socket() as own: own.bind(('127.0.0.1', 0)); return own.getsockname()[1]
    port = free()
    first = f'# A line of the user.\nport = {port}\nthreads = 2\n\n[tiny]\nmodel = ~/models/tiny.gguf\nbackend = cpu\nno-warmup = yes\nctx-size = 1024\ncache-gib = 1\nbatch-size = 64\ntemp = 0.5\n'; open(file, 'w').write(first)
    # A plan beside a server that runs counts on the memory that it is told, and asks no card.
    def plan(cards, ram): own = subprocess.run([program, 'serve', 'tiny', '--backend', 'cuda', '--show-plan'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30, env={**env, 'RATTLESNAKE_PLAN_CARDS': cards, 'RATTLESNAKE_PLAN_RAM': str(ram)}); return own.returncode, own.stdout + own.stderr
    a, b, c = plan(f'{4 << 30}:{8 << 30}:86', 16 << 30), plan(f'{1 << 20}:{8 << 30}:86', 16 << 30), plan(f'{1 << 20}:{8 << 30}:86', 0)
    check('a plan with cards that are only told', a[0] == b[0] == 0 and 'blocks 0 to 0: card 0' in a[1] and 'blocks 0 to 0: the processor' in b[1] and c[0] == 1 and "doesn't fit" in c[1], (a, b, c))
    logs = open(f'{home}/log', 'w+')
    def start(*words, **more): return subprocess.Popen([program, *words], stdin=subprocess.DEVNULL, stdout=logs, stderr=logs, env={**env, **more})
    def log(): return open(f'{home}/log').read()
    def ask(method, path, body=None, code=None, at=None, wait=60, **headers):
        try:
            line = http.client.HTTPConnection('127.0.0.1', at or port, timeout=wait); headers = {name.replace('_', '-'): value for name, value in headers.items()}
            if code: headers['X-Settings-Code'] = code
            if body is not None: headers.setdefault('Content-Type', 'application/json')
            line.request(method, path, body if isinstance(body, (bytes, str, type(None))) else json.dumps(body), headers); reply = line.getresponse(); text = reply.read().decode()
            seen.append(text)
            try: return reply.status, json.loads(text)
            except ValueError: return reply.status, text
        except (OSError, http.client.HTTPException) as error: return 0, repr(error)
        finally: line.close()
    seen = []
    def until(what, most=40):
        end = time.time() + most
        while time.time() < end:
            if what(): return True
            time.sleep(.1)
        return False
    def up(at=None): return until(lambda: ask('GET', '/health', at=at, wait=5)[0] == 200)
    def link(at=None): return open(f'{home}/.local/state/rattlenode/settings-link-{at or port}').read().strip()
    server = start('serve', 'tiny', '--log-level', 'info', RATTLESNAKE_TOP_K='40')
    try:
        check('the tiny model is served', up(), log()[-1500:])
        if bad: raise SystemExit(1)
        place = f'{home}/.local/state/rattlenode/settings-link-{port}'; check('the link is in a file that only the user can read', stat.S_IMODE(os.stat(place).st_mode) == 0o600 and re.fullmatch(rf'http://127.0.0.1:{port}/#settings=[0-9a-f]{{32}}', link()), link())
        code = link()[-32:]; check('the code is in no other line of the log', code not in log())

        a = ask('GET', '/openapi.json'); check('the description has these paths too', a[0] == 200 and {'/settings', '/restart', '/health'} <= set(a[1]['paths']), str(a)[:300])

        # Who may ask.
        for path, method in (('/settings', 'GET'), ('/settings', 'POST'), ('/restart', 'POST')):
            body = None if method == 'GET' else {'changes': {'temp': 1}}
            a, b = ask(method, path, body), ask(method, path, body, 'f' * 32); check(f'{method} {path} needs the code', a[0] == b[0] == 403 and a[1]['error']['code'] == b[1]['error']['code'] == 'settings_code' and code not in str((a, b)), (a, b))
            a = ask(method, path, body, code, Origin='https://example.com'); check(f'{method} {path} for a foreign page', a[0] == 403, a)
            a = ask(method, path, body, code, Host='example.com'); check(f'{method} {path} under a foreign name', a[0] in (403, 421), a)
        begun = time.time(); ask('GET', '/settings', code=code[:-1] + ('0' if code[-1] != '0' else '1')); check('a wrong code takes a moment', time.time() - begun > .25)
        a = ask('GET', '/settings', code=code[:-1]); b = ask('GET', f'/settings?code={code}'); check('neither a part of it nor one in the address', a[0] == b[0] == 403, (a, b))
        a = ask('POST', '/settings', '{"changes":{"temp":1}}', code, Content_Type='text/plain'); check('only JSON', a[0] == 415, a)
        a = ask('POST', '/settings', b'{' * 70000, code); check('a long body', a[0] == 413, a); a = ask('POST', '/settings', 'x', code); check('no JSON', a[0] == 400, a)
        a = ask('PUT', '/settings', '{}', code); check('another method', a[0] in (405, 501), a)

        # What there is.
        status, own = ask('GET', '/settings', code=code); values = own['values'] if status == 200 else {}
        check('all settings', status == 200 and set(values) == set(keys) and own['table'] == table and own['can_save'] and own['reason'] is None and not own['has_key'] and not own['waiting'] and own['failed'] is None, (status, str(own)[:600]))
        got = lambda name: (values[name]['value'], values[name]['source'], values[name]['for'], bool(values[name]['locked']))
        check('where each value comes from', got('temp') == ('0.5', 'file', 'model', False) and got('threads') == ('2', 'file', 'all', False) and got('top-k') == ('40', 'environment', 'model', True) and got('log-level') == ('info', 'flag', 'model', True) and got('top-p')[1] == 'automatic', [values[name] for name in ('temp', 'threads', 'top-k', 'log-level', 'top-p')])
        check('the file is shown', own['text'] == first and own['file'] == file, own['text'])

        # What is refused, without a trace in the file.
        change = lambda changes, **more: ask('POST', '/settings', {'changes': changes, **more}, code)
        for what, changes, status, why in (('an unknown name', {'tmp': 1}, 400, 'Did you mean `temp`?'), ('a wrong number', {'threads': 'many'}, 400, '`many` is no value for --threads'), ('a number that is too large', {'threads': 100}, 400, 'from 1 to 64'),
                                           ('one that only the sampler refuses', {'top-p': 3}, 400, 'top_p'), ('a line break', {'system-x\n': 1}, 400, 'no setting'), ('a line break in a value', {'think-end': 'a\nport = 1'}, 400, 'line break'),
                                           ('an invisible character', {'think-end': 'a\x1bb'}, 400, 'invisible'), ('a comment in a value', {'think-end': 'a # b'}, 400, 'a line of its own'), ('an empty value', {'temp': ' '}, 400, 'has no value'), ('a list', {'temp': [1]}, 400, 'has to be'),
                                           ('a flag that was typed', {'log-level': 'debug'}, 409, '--log-level'), ('a variable', {'top-k': 1}, 409, 'RATTLESNAKE_TOP_K'), ('what only goes in the command', {'allow-origin': 'https://example.com'}, 409, 'command'),
                                           ('the model', {'model': '/etc/passwd'}, 409, 'command'), ('an address in the network', {'host': '0.0.0.0'}, 400, 'only be this computer'), ('settings that contradict each other', {'draft-model': '/x'}, 400, '--draft'),
                                           ('a file that is not there', {'mmproj': '/nowhere.gguf'}, 400, '--mmproj'), ('a short key', {'api-key': 'abc'}, 400, '8 to 512'), ('a key with a line break', {'api-key': 'abcdefgh\nabcdefgh'}, 400, 'line break'), ('nothing', {}, 400, 'nothing to change')):
            a = change(changes); check(f'refuses {what}', a[0] == status and why in str(a[1]) and f'{home}/.config' not in str(a[1]) and open(file).read() == first, a)
        a = change({'temp': 0.7}, dry=True); check('only checking writes nothing', a[0] == 200 and a[1]['saved'] is False and 'temp = 0.7' in a[1]['text'] and open(file).read() == first, a)
        a = change({'temp': 0.7, 'threads': 3, 'min-p': '0.05', 'close-thoughts': True}); new = first.replace('temp = 0.5', 'temp = 0.7\nmin-p = 0.05\nclose-thoughts = yes').replace('threads = 2', 'threads = 3')
        check('saving changes each line where it stands', a[0] == 200 and a[1]['saved'] and a[1]['waiting'] and open(file).read() == new, (a, open(file).read())); status, own = ask('GET', '/settings', code=code); check('the page knows that a start is due', own['waiting'], str(own)[:300])
        a = change({'min-p': None, 'close-thoughts': None}); check('back to automatic', a[0] == 200 and open(file).read() == new.replace('min-p = 0.05\nclose-thoughts = yes\n', ''), open(file).read())
        check('no file is left', sorted(os.listdir(os.path.dirname(file))) == ['settings.ini'], os.listdir(os.path.dirname(file)))

        # Starting again, in the same place.
        def again(at=None):
            before = ask('GET', '/settings', code=code)[1]['started']; a = ask('POST', '/restart', '{}', code); check('a restart is taken', a[0] == 200 and a[1]['started'] == before, a)
            return until(lambda: (lambda own: own[0] == 200 and own[1]['started'] != before)(ask('GET', '/settings', code=code, at=at or port, wait=5))), a[1]
        chat = {'model': 'x', 'messages': [{'role': 'user', 'content': 'a'}], 'max_tokens': 8}; a = ask('POST', '/v1/chat/completions', chat); check('it writes', a[0] == 200, a)
        good, _ = again(); own = ask('GET', '/settings', code=code)[1]; check('the same process comes back with the new settings and the same code', good and server.poll() is None and link()[-32:] == code and own['values']['threads']['value'] == '3' and not own['waiting'] and own['failed'] is None, log()[-1500:])
        check('it says that it began again', 'starting again' in log()); a = ask('POST', '/v1/chat/completions', chat); check('it writes again', a[0] == 200, a)
        with open(f'/proc/{server.pid}/status') as own: threads = own.read()
        check('its name and its processors are those from before', 'Name:\trattlenode' in threads and re.search(r'Cpus_allowed_list:\s*(.*)', open(f'/proc/{server.pid}/status').read()), threads[:200])

        # A key, which no answer shows.
        secret = 'a-key-for-this-check'; a = change({'api-key': secret}); check('a key is saved in a file of its own', a[0] == 200 and secret not in open(file).read() and secret not in str(a[1]), a)
        made = [name for name in os.listdir(os.path.dirname(file)) if name.startswith('api-key-')]; check('which only the user can read', len(made) == 1 and stat.S_IMODE(os.stat(f'{os.path.dirname(file)}/{made[0]}').st_mode) == 0o600, made)
        ask('POST', '/restart', '{}', code); check('without the key, nothing is told any more', until(lambda: ask('GET', '/settings', code=code)[0] == 401), log()[-600:])
        a, b = ask('GET', '/settings', code=code, Authorization=f'Bearer {secret}'), ask('GET', '/settings', Authorization=f'Bearer {secret}'); check('both are needed', a[0] == 200 and a[1]['has_key'] and b[0] == 403, (a[0], b))
        a = ask('POST', '/settings', {'changes': {'api-key': None}}, code, Authorization=f'Bearer {secret}'); ask('POST', '/restart', '{}', code, Authorization=f'Bearer {secret}'); check('and it can go again', until(lambda: ask('GET', '/settings', code=code)[0] == 200) and os.listdir(os.path.dirname(file)) == ['settings.ini'], (a, os.listdir(os.path.dirname(file))))
        check('no answer had a key', not any(secret in own for own in seen))

        # New settings that don't work.
        good = open(file).read(); a = change({'ram-gib': 1}); check('1 GiB is enough for the tiny model', a[0] == 200, a); a = change({'ram-gib': None})
        with socket.socket() as other:
            other.bind(('127.0.0.1', 0)); other.listen(); taken = other.getsockname()[1]; a = change({'port': taken}); check('a port is only tried at the start', a[0] == 200, a)
            came, a = again(); own = ask('GET', '/settings', code=code)[1]
            check('the page is told the new address', a['address'] == f'http://127.0.0.1:{taken}', a)
            check('the settings from before come back', came and server.poll() is None and open(file).read() == good and own['failed'] and f'port {taken} is taken' in own['failed']['message'], (own.get('failed') if isinstance(own, dict) else own, log()[-1500:]))
            check('and the others are kept beside them', f'port = {taken}' in open(own['failed']['file']).read())
        moved = free(); a = change({'port': moved}); came, a = again(moved); check('another port', came and ask('GET', '/health', wait=5)[0] == 0 and link(moved)[-32:] == code, (a, log()[-900:]))
        port, old = moved, port; own = ask('GET', '/settings', code=code)[1]; check('what failed is forgotten after a good start', own['failed'] is None, own['failed'])
        # The file is broken by hand, and what was there before too. The second failure ends it.
        a = ask('POST', '/restart', '{}', code); good = open(file).read(); open(file, 'w').write('threads = 0\n' + good); os.rename(f'{home}/models/tiny.gguf', f'{home}/models/away.gguf')
        try: ended = server.wait(30)
        except subprocess.TimeoutExpired: ended = None
        check('a second failure ends it, without a loop', ended == 1 and log()[-3000:].count('are used again') >= 1, (ended, log()[-1200:])); os.rename(f'{home}/models/away.gguf', f'{home}/models/tiny.gguf')
        check('the settings from before are there then', open(file).read() == good, open(file).read())

        # Ctrl+C ends it as ever, also after a restart.
        server = start('serve', 'tiny'); check('a new start has a new code', up() and link()[-32:] != code); code = link()[-32:]; again(); server.send_signal(signal.SIGINT)
        try: ended = server.wait(20)
        except subprocess.TimeoutExpired: ended = None
        check('Ctrl+C after a restart', ended == 0 and not os.path.exists(f'{home}/.local/state/rattlenode/settings-link-{port}'), (ended, log()[-600:]))

        # A person at a terminal sees the link, before and after a restart.
        near, far = pty.openpty(); server = subprocess.Popen([program, 'serve', 'tiny'], stdin=subprocess.DEVNULL, stdout=far, stderr=far, env={**env, 'TERM': 'xterm'}); os.close(far); screen = []
        def listen():
            try:
                while part := os.read(near, 4096): screen.append(part.decode(errors='replace'))
            except OSError: pass
        threading.Thread(target=listen, daemon=True).start(); check('a start in a terminal', up()); code = link()[-32:]; again()
        check('the terminal shows the link that lets in, also after the restart', until(lambda: ''.join(screen).count(f'Its settings      http://127.0.0.1:{port}/#settings={code}') == 2, 5), ''.join(screen))
        a = ask('POST', '/v1/chat/completions', '{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}'); check('and the numbers of an answer, while the line for programs is only in the log', a[0] == 200 and until(lambda: 'tokens/s   total' in re.sub(r'\x1b\[[\d;]*m', '', ''.join(screen)), 5) and 'more were known' not in ''.join(screen), ''.join(screen)[-900:]); server.terminate(); server.wait(20)

        # Apps with an origin of their own, and a start with flags.
        at = free(); server = start('-m', f'{home}/models/tiny.gguf', '--serve', '--backend', 'cpu', '--no-warmup', '--ctx-size', '1024', '--port', str(at), '--threads', '2', '--allow-origin', 'https://app.example.com')
        check('a start with flags', up(at)); code = link(at)[-32:]; status, own = ask('GET', '/settings', code=code, at=at)
        check('its settings are only shown', status == 200 and not own['can_save'] and '`serve`' in own['reason'] and own['values']['threads'] == {**own['values']['threads'], 'value': '2', 'source': 'flag'} and own['text'] is None, str(own)[:500])
        a, b = ask('POST', '/settings', {'changes': {'temp': 1}}, code, at), ask('POST', '/restart', '{}', code, at); check('and neither saved nor restarted', a[0] == b[0] == 409, (a, b))
        app = {'Origin': 'https://app.example.com'}; a, b = ask('GET', '/health', at=at, **app), ask('GET', '/settings', code=code, at=at, **app); c = ask('OPTIONS', '/settings', at=at, **app, Access_Control_Request_Method='POST', Access_Control_Request_Headers='x-settings-code')
        check('an app of --allow-origin gets to the models, not to the settings', a[0] == 200 and b[0] == 403, (a, b, c)); server.terminate(); server.wait(20)

        # Several models.
        at = free(); open(f'{home}/several.ini', 'w').write(f'threads = 2\n[one]\nmodel = {home}/models/tiny.gguf\ntemp = 0.3\n[two]\nmodel = {home}/models/tiny.gguf\n'); server = start('--models', f'{home}/several.ini', '--port', str(at))
        check('a server for several models', up(at), log()[-600:]); code = link(at)[-32:]; status, own = ask('GET', '/settings', code=code, at=at)
        check('it shows the settings of each', status == 200 and not own['can_save'] and '--models' in own['reason'] and [one['name'] for one in own['models']] == ['one', 'two'] and own['models'][0]['values']['temp']['value'] == '0.3', str(own)[:500])
        a, b = ask('GET', '/settings', at=at), ask('POST', '/restart', '{}', code, at); check('with the same protection', a[0] == 403 and b[0] == 409, (a, b))
    finally:
        if server.poll() is None: server.kill(); server.wait()
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

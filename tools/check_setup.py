#!/usr/bin/env python3
"""check_setup.py PROGRAM MODEL [OPTIONS]: starts the server, and checks what `setup` prints for it, `setup --check`, and what a prompt that is
too long gets in each form. If Claude Code is installed, it runs with the printed settings: a third new chat has to find the system
prompt again. (The second one sets the mark at the place where the two part.)
Give a --ctx-size of 65536 or more, since Claude Code's own prompt is long."""
import http.client, json, os, re, shutil, subprocess, sys, tempfile, threading, time
PORT = 8099; bad = 0; log = []; program = sys.argv[1]
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def ask(path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=600); c.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse(); return r.status, r.read().decode()
def setup(*args, **env): r = subprocess.run([program, 'setup', *args], capture_output=True, text=True, timeout=900, env={**os.environ, **env}); return r.returncode, r.stdout, r.stderr
here = f'127.0.0.1:{PORT}'
code, out, err = setup('codex', here); check('without a server the settings say what is missing', code == 0 and '# model_context_window' in out and 'no server answers' in err, (out, err))
code, out, err = setup('codex', 'example.com:80'); check('no other computer is asked', code == 0 and 'on this computer' in err, (out, err))
code, out, err = setup('codex', here, '--ctx-size', '32768'); check('the length from an option', '\nmodel_context_window = 32768\n' in out and not err, (out, err))
code, out, err = setup('codex', here, '--check'); check('--check without a server names the step', code != 0 and '1. finding the model failed: no server answers' in err, err)
server = subprocess.Popen([program, '-m', sys.argv[2], '--serve', '--port', str(PORT)] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
        time.sleep(.2)
    most = json.loads(ask('/v1/models')[1])['data'][0]['max_model_len']
    code, claude, err = setup('claude-code', here); check('Claude Code gets the length', f'\nexport CLAUDE_CODE_MAX_CONTEXT_TOKENS={most}\n' in claude and ('AUTO_COMPACT_WINDOW=' in claude) == (most >= 100000) and 'ATTRIBUTION_HEADER=0' in claude and not err, (claude, err))
    code, out, err = setup('codex', here); check('Codex gets the length', f'\nmodel_context_window = {most}\n\n[model_providers' in out.replace('# The server only takes tools of the type `function`.\nweb_search = "disabled"\n', ''), out)
    code, out, err = setup('opencode', here); own = json.loads(out.split('\n', 1)[1]); check('opencode gets the length', own['provider']['rattlenode']['models']['default']['limit'] == dict(context=most, output=min(most // 4, 32000)), out)
    for tool in ('claude-code', 'codex', 'opencode'): code, out, err = setup(tool, here, '--check'); check(f'--check for {tool}: {" | ".join(out.splitlines()[1:4])}', code == 0 and len(out.splitlines()) == 5, (out, err))
    # `connect` and back, in a home of its own: a file with other settings, none, and one that was changed in between.
    def connect(*args, home): r = subprocess.run([program, 'connect', *args], capture_output=True, text=True, timeout=900, env={'PATH': os.environ['PATH'], 'HOME': home}); return r.returncode, r.stdout + r.stderr
    home = tempfile.mkdtemp(prefix='connect-'); own_file = f'{home}/.claude/settings.json'; os.mkdir(f'{home}/.claude'); before = '{ "model":"opus","env" :{"A":"1", "ANTHROPIC_MODEL":"mine"},\n\t"big": 12345678901234567890, "text": "\u00e9\\u00e9\\n" }'
    open(own_file, 'w').write(before); os.chmod(own_file, 0o640)
    code, out = connect('claude-code', here, home=home); now = json.load(open(own_file)); want = dict(re.findall(r'^export (\w+)=(.*)$', claude, re.M)); check('connect writes all settings, and keeps the others', code == 0 and now['env'] == {'A': '1'} | want and {k: v for k, v in now.items() if k != 'env'} == {k: v for k, v in json.loads(before).items() if k != 'env'} and os.stat(own_file).st_mode & 0o777 == 0o640, (out, now))
    code, out = connect('claude-code', here, home=home); check('a second time changes nothing', code == 0 and json.load(open(own_file)) == now, out)
    code, out = connect('--undo', 'claude-code', home=home); check('--undo gives the same bytes', code == 0 and open(own_file).read() == before, out)
    code, out = connect('--undo', 'claude-code', home=home); check('and only once', code != 0 and open(own_file).read() == before, out)
    connect('claude-code', here, home=home); own = json.load(open(own_file)); own['theme'] = 'dark'; own['env']['CLAUDE_CODE_SUBAGENT_MODEL'] = 'other'; json.dump(own, open(own_file, 'w'))
    code, out = connect('claude-code', here, home=home); code, out = connect('--undo', 'claude-code', home=home); own = json.load(open(own_file)); check('what was changed in between stays', code == 0 and own == json.loads(before) | {'theme': 'dark'} | {'env': own['env']} and own['env']['ANTHROPIC_MODEL'] == 'mine' and 'ANTHROPIC_BASE_URL' not in own['env'], (out, own))
    os.remove(own_file); connect('claude-code', here, home=home); is_there = os.path.exists(own_file) and os.stat(own_file).st_mode & 0o777 == 0o600; code, out = connect('--undo', 'claude-code', home=home); check('without a file before there is none after', is_there and not os.path.exists(own_file), out)
    open(own_file, 'w').write('{ // mine\n}'); code, out = connect('claude-code', here, home=home); check('a file that cannot be read stays as it is', code != 0 and open(own_file).read() == '{ // mine\n}' and 'panicked' not in out, out)
    os.remove(own_file); code, out = connect('claude-code', '127.0.0.1:1', home=home); check('without a server nothing is written', code != 0 and not os.path.exists(own_file), out); shutil.rmtree(home)
    # Too long, in the words and the code that coding programs look for.
    text = 'word ' * (most + 100); chat = [dict(role='user', content=text)]
    for path, body in (('/v1/chat/completions', dict(messages=chat)), ('/v1/completions', dict(prompt=text)), ('/v1/responses', dict(input=text)), ('/v1/responses', dict(input=text, stream=True)), ('/v1/messages', dict(messages=chat, max_tokens=9))):
        s, a = ask(path, body); e = json.loads(a)['error']; found = re.fullmatch(r'prompt is too long: (\d+) tokens > (\d+) maximum', e['message'])
        check(f'too long at {path}: {e["message"]}', s == 400 and found and int(found[1]) > int(found[2]) == most - 1 and e['type'] == 'invalid_request_error' and e.get('code') == (None if path.endswith('messages') else 'context_length_exceeded'), a)
    s, a = ask('/v1/chat/completions', dict(messages=[])); check('other mistakes have no code', s == 400 and json.loads(a)['error']['code'] is None, a)
    # Muse Glimmer reads it, but doubts it, so its thoughts count too.
    s, a = ask('/v1/messages', dict(messages=[dict(role='user', content='What is my cat called? Answer with the name.'), dict(role='system', content='The cat of the user is called Mitzi.')], max_tokens=4000, output_config=dict(effort='low'))); check('a system message at the end', s == 200 and 'Mitzi' in str(json.loads(a)['content']), a)
    s, a = ask('/v1/messages', dict(messages=[dict(role='system', content='Be kind.')], max_tokens=9)); check('but not alone', s == 400, a)
    if shutil.which('claude') and most >= 65536:
        with tempfile.TemporaryDirectory() as folder:
            env = dict(HOME=folder, PATH=os.environ['PATH'], CLAUDE_CONFIG_DIR=folder + '/own', **dict(re.findall(r'^export (\w+)=(\S+)$', claude, re.M)))
            def coder(text): r = subprocess.run(['claude', '-p', text, '--output-format', 'json'], cwd=folder, env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL); return r.stdout, r.stderr
            uses = []
            for text in ('Answer with one word: which city is the capital of Italy?', 'Answer with one word: which animal says moo?', 'Answer with one word: how many legs has a spider?'):
                out, err = coder(text)
                try: a = json.loads(out); u = a['usage']; uses.append((a['result'], u['input_tokens'], u['cache_read_input_tokens'], round(a['duration_ms'] / 1e3, 1)))
                except (ValueError, KeyError): check('Claude Code answers', False, (out, err)); break
            if len(uses) == 3: check(f'Claude Code: a third new chat finds the system prompt again: (answer, new tokens, known tokens, seconds) {uses}', 'Rome' in uses[0][0] and 'cow' in uses[1][0].lower() and uses[2][2] > 3 * uses[2][1], uses)
            out, err = coder('/context'); check('Claude Code knows the length', re.search(rf'{most / 1000:.0f}k|{most / 1000:.1f}k', out), (out, err))
finally: server.terminate(); server.wait()
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

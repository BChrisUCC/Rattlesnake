#!/usr/bin/env python3
"""check_settings.py PROGRAM: models by name and the settings file, with made-up files in a folder of its own. Needs no model and changes nothing of the user's."""
import os, subprocess, sys, tempfile, struct
bad = 0; program = os.path.abspath(sys.argv[1])
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-900:]}'), flush=True)
with tempfile.TemporaryDirectory() as home:
    usual = {k: v for k, v in os.environ.items() if not k.startswith(('RATTLE', 'HF_', 'XDG_'))}
    def run(*words, **env):
        r = subprocess.run([program, *words], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env={**usual, 'HOME': home, 'CUDA_VISIBLE_DEVICES': '', **env}); return r.returncode, r.stdout, r.stderr
    def shown(model, *more, **env):
        code, out, err = run('config', 'show', model, **env); return {line.split()[0]: (line[24:66].strip(), line[66:].strip()) for line in out.split('\n') if line.startswith('  ')} if code == 0 else err
    file = f'{home}/.config/rattlesnake/settings.ini'
    def put(text): os.makedirs(os.path.dirname(file), exist_ok=True); open(file, 'w').write(text)
    code, out, err = run('list'); check('list without models', code == 0 and out.count('not on this computer') == 3, (out, err))
    code, out, err = run('run', 'qwen4', 'hello'); check('a model that is not here', code == 1 and "isn't on this computer" in err and 'config set models-folder' in err and not out, err)
    # Two shards and a second version, as Hugging Face lays them, and one of which a part is missing.
    hub = f'{home}/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/UD-Q4_K_M'; os.makedirs(hub)
    for name in ('UD-Q4_K_M-00001-of-00002', 'UD-Q4_K_M-00002-of-00002', 'Q2_K-00001-of-00002'): open(f'{hub}/Qwen4-35B-A3B-{name}.gguf', 'w').write('GGUF')
    os.makedirs(f'{home}/own/muse'); open(f'{home}/own/muse/Muse-Glimmer-1.5-30B-Q4_0.gguf', 'w').write('GGUF'); open(f'{home}/own/muse/dflash-x.gguf', 'w').write('GGUF')
    code, out, err = run('list'); check('list finds whole models only', out.count('.gguf\n') == 1 and '00001-of-00002' in out and 'Q2_K' not in out, out)
    a = shown('qwen4'); check('automatic settings', a['ctx-size'] == ('262144, or what fits', 'automatic') and a['draft'][0] == 'model' and a['batch-size'][0] == '1024', a)
    check('the server counts its answers by itself', a['count-answers'] == ('yes', 'automatic'), a)
    check('no file is made by looking', not os.path.exists(file))
    for words, why in ((('set', 'qwen4', 'tmp', '1'), 'Did you mean `temp`?'), (('set', 'temp', 'hot'), 'temp'), (('set', 'draft', 'much'), '--draft is none'), (('set', 'use', 'slow'), 'long, fast or small'), (('set', 'count-answers', 'maybe'), 'yes or no'), (('set', 'qwen4', 'port', '1'), 'all models'), (('set', 'ctx-size'), 'config set'), (('sett',), '`config` takes')):
        code, out, err = run('config', *words); check(f'refuses config {" ".join(words)}', code == 1 and why in err and not os.path.exists(file), (code, out, err))
    code, out, err = run('config', 'set', 'models-folder', '~/own'); check('a folder of the user', code == 0 and 'Q4_0' in run('list')[1], (out, err, run('list')))
    a = shown('muse'); check('a drafter beside the model', 'dflash-x' in str(a['draft-model']) and a['ctx-size'][0].startswith('163840'), a)
    for words in (['serve', '--model', '/no/such.gguf'], ['run', '-m', '/no/such.gguf', 'hello'], ['serve', '--threads', '4', '--model', '/no/such.gguf']): code, out, err = run(*words); check(f'a file by its flag: {" ".join(words)}', code == 1 and 'there is no file /no/such.gguf' in err, err)
    code, out, err = run('serve', '--model'); check('the flag without a file', code == 1 and '--model needs one model' in err, err)
    code, out, err = run('config', 'set', 'pictures', 'yes'); code, out, err = run('serve', 'muse'); check('pictures without their file', code == 1 and 'mmproj' in err and 'line' in err, err)
    open(f'{home}/own/muse/mmproj-BF16.gguf', 'w').write('GGUF'); check('pictures with it', 'mmproj-BF16' in str(shown('muse').get('mmproj')), shown('muse')); run('config', 'reset', 'pictures')
    run('config', 'set', 'threads', '6'); run('config', 'set', 'qwen', 'threads', '4'); run('config', 'set', 'qwen4', 'temp', '0.7'); text = open(file).read()
    check('set writes into the right section', text.count('[qwen4]\n') == 2 and text.endswith('[qwen4]\nthreads = 4\ntemp = 0.7\n') and '\nmodels-folder = ~/own\nthreads = 6\n' in text, text)
    a, b, c = shown('qwen4'), shown('nemochonk'), shown('qwen4', RATTLESNAKE_THREADS='3')
    check('each source in its order', a['threads'][0] == '4' and 'line' in a['threads'][1] and b['threads'][0] == '6' and c['threads'] == ('3', 'environment, RATTLESNAKE_THREADS'), (a, b, c))
    run('config', 'set', 'count-answers', 'false'); check('and stops if it shall', shown('qwen4')['count-answers'][0] == 'no', shown('qwen4')); run('config', 'reset', 'count-answers')
    run('config', 'reset', 'qwen4', 'threads'); check('reset', shown('qwen4')['threads'][0] == '6' and '# port = 8080' in open(file).read(), open(file).read())
    run('config', 'set', 'qwen4', 'use', 'small'); a = shown('qwen4'); check('a named choice', a['ctx-size'][0].startswith('32768') and a['draft'][0] == 'none' and 'draft-k' not in a and a['cache-gib'][0] == '1' and 'line' in a['draft'][1], a)
    run('config', 'set', 'qwen4', 'cache-gib', '3'); check('one setting changes a named choice', shown('qwen4')['cache-gib'][0] == '3', shown('qwen4'))
    for text, why in (('threads 6\n', 'line 1'), ('\ntreads = 6\n', 'line 2: there is no setting `treads`. Did you mean `threads`?'), ('[mine]\ntemp = 1\n', '[mine] is no model'), ('temp = 1 # hot\n', 'comment')):
        put(text); code, out, err = run('serve', 'qwen4'); check(f'a wrong line is named: {text.strip()!r}', code == 1 and why in err and 'settings.ini' in err, err)
    put('\nthreads = many\n'); code, out, err = run('serve', 'qwen4'); check('a wrong value is found by its line', code == 1 and '`many` is no value for --threads (from the settings file, line 2)' in err, err)
    code, out, err = run('config', 'check'); check('config check finds it too', code == 1 and 'line 2' in err, err)
    code, out, err = run('serve', 'qwen4', '--threads', '4'); check('a flag wins over it', 'threads' not in err, err)
    put(f'port = 9\nkeep-chats = yes\n[mine]\nmodel = ~/own/muse/Muse-Glimmer-1.5-30B-Q4_0.gguf\ntemp = 0.5\n')
    a = shown('mine'); check('a model of the user, and chats that are kept', a['temp'][0] == '0.5' and 'chats' in a['cache-disk'][0] and 'ctx-size' not in a, a)
    code, out, err = run('run', 'mine', 'hello'); check('it starts, and what only a server has is left out', code == 1 and 'port' not in err and 'models' not in err and ('ends' in err or 'cut off' in err), err)
    # A version of a known model with a name of its own: that model's best settings, but not its section.
    key, word = b'general.architecture', b'qwen4exp'
    open(f'{home}/own/other.gguf', 'wb').write(b'GGUF' + struct.pack('<IQQQ', 3, 0, 1, len(key)) + key + struct.pack('<IQ', 8, len(word)) + word + bytes(64))
    put('[qwen4]\ntemp = 0.1\n[other]\nmodel = ~/own/other.gguf\ntop-k = 7\n')
    a, b = shown('other'), shown('qwen4'); check('a version with a name of its own', a['ctx-size'][0].startswith('262144') and a['draft'][0] == 'model' and a['top-k'][0] == '7' and 'temp' not in a and b['temp'][0] == '0.1' and 'top-k' not in b, (a, b))
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

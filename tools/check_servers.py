#!/usr/bin/env python3
"""check_servers.py PROGRAM [MODEL]: `status`, `stop` and `logs`, in a folder of its own. Without MODEL with servers for several models, which load none until they are
asked. MODEL is a name such as qwen4, which is then served for real (RATTLESNAKE_MODELS_FOLDER says where it is)."""
import json, os, signal, socket, subprocess, sys, tempfile, time
signal.signal(signal.SIGINT, signal.default_int_handler)
bad = 0; program = os.path.abspath(sys.argv[1])
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-900:]}'), flush=True)
def free():
    with socket.socket() as own: own.bind(('127.0.0.1', 0)); return own.getsockname()[1]
with tempfile.TemporaryDirectory() as home:
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(('XDG_', 'RATTLENODE_'))}, 'HOME': home}
    def run(*words): r = subprocess.run([program, *words], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=100, env=env); return r.returncode, r.stdout, r.stderr
    def wait(work, seconds=10):
        end = time.time() + seconds
        while time.time() < end:
            if work(): return True
            time.sleep(.05)
        return False
    state = f'{home}/.local/state/rattlenode'; files = f'{state}/servers'
    code, out, err = run('status'); check('status without a server', code == 0 and 'No server runs' in out, (out, err))
    code, out, err = run('status', '--json'); check('the same for programs', code == 0 and json.loads(out) == [], out)
    for word in ('stop', 'logs'): code, out, err = run(word); check(f'{word} without a server', code == 1 and 'no server runs' in err, err)
    open(f'{home}/a.gguf', 'w').write('GGUF'); open(f'{home}/models.ini', 'w').write(f'[a]\nmodel = {home}/a.gguf\n'); ports = [free(), free()]; servers = []
    for port in ports:
        servers.append(subprocess.Popen([program, '--models', f'{home}/models.ini', '--port', str(port), '--log-file', f'{home}/{port}.log'], env=env, stderr=subprocess.DEVNULL))
        check('it leaves its file', wait(lambda: os.path.exists(f'{files}/{port}.json')))
    check('only the user can read it', os.stat(files).st_mode & 0o777 == 0o700 and os.stat(f'{files}/{ports[0]}.json').st_mode & 0o777 == 0o600)
    code, out, err = run('status'); check('status shows both', code == 0 and all(f'127.0.0.1:{port}/v1' in out for port in ports), (out, err))
    code, out, err = run('status', '--json'); own = json.loads(out); check('both for programs', sorted(one['port'] for one in own) == sorted(ports) and {one['process'] for one in own} == {one.pid for one in servers}, out)
    code, out, err = run('stop'); check('stop asks which one', code == 1 and all(str(port) in err for port in ports) and all(one.poll() is None for one in servers), err)
    code, out, err = run('stop', '1'); check('a port that nobody has', code == 1 and 'no server has' in err, err)
    code, out, err = run('logs', str(ports[0])); check('logs', code == 0 and 'listening on' in out, (out, err))
    # The number of another program, with a time that isn't its own, as after the number was given again.
    other = subprocess.Popen(['sleep', '60']); own = json.load(open(f'{files}/{ports[0]}.json')); own.update(process=other.pid, port=7); json.dump(own, open(f'{files}/7.json', 'w'))
    code, out, err = run('stop', '7'); check('another program with the same number is left alone', code == 1 and other.poll() is None and not os.path.exists(f'{files}/7.json'), (out, err)); other.kill(); other.wait()
    open(f'{files}/8.json', 'w').write('{"process":'); check('a broken file does no harm', run('status')[0] == 0 and not os.path.exists(f'{files}/8.json'))
    code, out, err = run('stop', str(ports[0])); check('stop ends the right one', code == 0 and servers[0].wait(5) == 0 and servers[1].poll() is None, (out, err))
    servers[1].kill(); servers[1].wait(); code, out, err = run('status'); check('one that was killed is gone', 'No server runs' in out and not os.listdir(files), (out, os.listdir(files)))
    if len(sys.argv) > 2:
        port = free(); server = subprocess.Popen([program, 'serve', sys.argv[2], '--port', str(port)], env=env, stderr=subprocess.DEVNULL)
        check('while it loads', wait(lambda: 'loading' in run('status')[1]), run('status')); check('once it is ready', wait(lambda: 'ready for a question' in run('status')[1], 60), run('status')); print(run('status')[1])
        code, out, err = run('logs'); check('the log has its usual place, and tells of the start', code == 0 and 'loaded in' in out and 'listening' in out and os.path.exists(f'{state}/serve-{port}.log'), (out, err))
        code, out, err = run('stop'); check('stop', code == 0 and server.wait(5) == 0, (out, err)); print('      ' + out.strip())
        code, out, err = run('logs', str(port)); check('its log is still there afterwards', code == 0 and 'listening' in out, err)
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

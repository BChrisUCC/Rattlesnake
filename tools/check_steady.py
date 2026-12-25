#!/usr/bin/env python3
"""check_steady.py PROGRAM MODEL [OPTIONS]: a model that doesn't fit is refused in plain words, systemd's watchdog is told that all is well,
and a step that takes too long shows at /health and keeps the watchdog waiting. RATTLE_HANGS makes that 1 millisecond here, not 5 minutes."""
import json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
PORT = 8098; bad = 0; program, model, *more = sys.argv[1:]
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:600], flush=True)
def ask(path, body=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', body and json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as error: return error.code, error.read().decode()
own = subprocess.run([program, '-m', model, '--show-plan', '--gpu', '0', '--ctx-size', '1048576'], capture_output=True, text=True)
check('a context that is too long: ' + own.stderr.strip()[-330:], own.returncode != 0 and "doesn't fit" in own.stderr and ('--ctx-size' in own.stderr), own)
found = re.search(r'With --ctx-size (\d+)', own.stderr)
if found:
    own = subprocess.run([program, '-m', model, '--show-plan', '--gpu', '0', '--ctx-size', found[1]], capture_output=True, text=True)
    check(f'and the context that it names, {found[1]}, has a plan', own.returncode == 0, own)
with tempfile.TemporaryDirectory() as folder:
    path = folder + '/notify'; heard = []; listener = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); listener.bind(path)
    threading.Thread(target=lambda: [heard.append((time.time(), listener.recv(200).decode())) for _ in iter(int, 1)], daemon=True).start()
    log = []; server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), *more], stderr=subprocess.PIPE, text=True, env=dict(os.environ, NOTIFY_SOCKET=path, WATCHDOG_USEC='400000', RATTLE_HANGS='1'))
    threading.Thread(target=lambda: [log.append(line) for line in server.stderr], daemon=True).start()
    try:
        while not any('listening' in line for line in log):
            if server.poll() is not None: sys.exit(''.join(log))
            time.sleep(.1)
        time.sleep(1); words = [word for _, word in heard]
        check('READY=1 once, and WATCHDOG=1 again and again, also while the model is loaded', words.count('READY=1') == 1 and words.index('READY=1') > 3 and words.count('WATCHDOG=1') > 5, words)
        check('/health', ask('/health') == (200, '{"status":"ok"}'))
        done = []; asks = threading.Thread(target=lambda: done.append(ask('/v1/completions', dict(prompt='one two three ' * 2500, max_tokens=5)))); asks.start()
        seen = []
        while asks.is_alive(): seen.append(ask('/health')); time.sleep(.01)
        hung = [text for status, text in seen if status == 503]
        check('/health while a step takes long: ' + (hung or [''])[0], hung and "hasn't ended" in hung[0], seen[:3])
        check('the log tells it', any("no longer told that all is well" in line for line in log), log[-5:])
        check('the answer came all the same', done and done[0][0] == 200, done)
        time.sleep(.5); check('afterwards all is well', ask('/health')[0] == 200 and time.time() - heard[-1][0] < .3)
        numbers = ask('/metrics')[1]; check('/metrics', 'rattlenode_bad_scores_total 0\n' in numbers and 'rattlenode_known_texts_relieved_total 0\n' in numbers)
    finally: server.terminate(); server.wait()
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

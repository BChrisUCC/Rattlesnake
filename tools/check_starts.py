#!/usr/bin/env python3
"""check_starts.py PROGRAM MODEL [OPTIONS]: how much sooner the first answer after a start comes with --starts (docs/SPEEDUPS.md). Starts the server three
times: a chat with a system prompt of about 20,000 tokens, then another chat with the same one after a restart without the file, and with it."""
import http.client, json, os, subprocess, sys, tempfile, threading, time
program, model, more = sys.argv[1], sys.argv[2], sys.argv[3:]
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = 8105
system = 'You help with this project.\n' + open('docs/BUILD.md').read() + open('docs/SPEEDUPS.md').read()[:30000]


def run(name, question, starts, waits):
    log = []
    server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), *(['--starts', starts] if starts else []), *more], stderr=subprocess.PIPE, text=True)
    threading.Thread(target=lambda: [log.append(line) for line in server.stderr], daemon=True).start()
    try:
        while not any('listening' in line for line in log):
            if server.poll() is not None: sys.exit('FAILED: ' + ''.join(log[-20:]))
            time.sleep(.2)
        if waits:
            end = time.time() + 300
            while not any('tokens ahead' in line for line in log):
                if time.time() > end or server.poll() is not None: sys.exit('FAILED: nothing was read ahead: ' + ''.join(log[-20:]))
                time.sleep(.2)
        line = http.client.HTTPConnection('127.0.0.1', PORT, timeout=900); start = time.time()
        line.request('POST', '/v1/chat/completions', json.dumps(dict(messages=[dict(role='system', content=system), dict(role='user', content=question)], temperature=0, max_tokens=64)), {'Content-Type': 'application/json'})
        answer = json.loads(line.getresponse().read()); times = answer['timings']; took = time.time() - start; own = answer['choices'][0]['message']
        print(f"{name}: {times['prompt_n']} tokens read, {times['cache_n']} known, {took:.2f} s for 64 tokens", flush=True)
        for line in log:
            if 'ahead' in line: print('   ', line.strip())
        time.sleep(1)
        return took, times['cache_n'], (own.get('reasoning_content') or '') + (own.get('content') or '')
    finally: server.terminate(); server.wait()


with tempfile.TemporaryDirectory() as folder:
    path = folder + '/starts'
    run('the first chat', 'What is this?', path, False)
    if not os.path.exists(path): sys.exit('FAILED: no file was written')
    if os.stat(path).st_mode & 0o77: sys.exit('FAILED: others can read the file')
    before = run('after a restart, without the file', 'How is it tested?', None, False)
    after = run('after a restart, with it', 'How is it tested?', path, True)
print(f'first answer after a restart: {before[0]:.2f} s, now {after[0]:.2f}, ' + ('the same text' if before[2] == after[2] else 'another text'))
sys.exit(after[1] < 1000)

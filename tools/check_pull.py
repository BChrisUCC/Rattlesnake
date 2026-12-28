#!/usr/bin/env python3
"""check_pull.py PROGRAM: `pull` against a small server on this computer that stands for Hugging Face, in a folder of its own. It breaks connections, damages
a file and refuses, and nothing comes from the web. Takes some seconds."""
import hashlib, http.server, json, os, random, re, signal, subprocess, sys, tempfile, threading, time
program = os.path.abspath(sys.argv[1]); home = tempfile.mkdtemp(prefix='pull-'); bad = 0
sha = '0123456789abcdef0123456789abcdef01234567'; rng = random.Random(1)
files = {f'big/Some-Q4_K_M-0000{n}-of-00002.gguf': rng.randbytes(size) for n, size in ((1, 3_000_000), (2, 1_000_000))} | {'Some-Q8_0.gguf': rng.randbytes(500_000), 'Some-Q8_0-other.gguf': rng.randbytes(1000)}
fault = {}; asked = []
class Hub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        asked.append((self.path, self.headers.get('Range'), dict(self.headers))); path = self.path
        if path == '/api/models/some/project': return self.give(json.dumps({'sha': sha}).encode())
        if path.startswith(f'/api/models/some/project/tree/{sha}'):
            return self.give(json.dumps([{'type': 'file', 'path': p, 'size': len(d), 'lfs': {'oid': hashlib.sha256(d).hexdigest(), 'size': len(d)}} for p, d in files.items()] + [{'type': 'file', 'path': '../../evil.gguf', 'size': 1, 'lfs': {'oid': '0' * 64, 'size': 1}}, {'type': 'file', 'path': 'README.md', 'size': 3}]).encode())
        name = path.removeprefix(f'/some/project/resolve/{sha}/')
        if name in files:
            data = files[name]
            if fault.get('damage'): fault['damage'] -= 1; data = data[:-5] + b'wrong'
            return self.give(data, True)
        self.send_error(404)
    def give(self, data, is_file=False):
        start = int(re.match(r'bytes=(\d+)-', self.headers['Range'])[1]) if self.headers.get('Range') else 0
        self.send_response(206 if start else 200); self.send_header('Content-Length', str(len(data) - start)); self.send_header('Accept-Ranges', 'bytes')
        if start: self.send_header('Content-Range', f'bytes {start}-{len(data) - 1}/{len(data)}')
        self.end_headers(); rest = data[start:]
        if is_file and fault.get('break'): fault['break'] -= 1; self.wfile.write(rest[:len(rest) // 2]); self.wfile.flush(); self.close_connection = True; return
        if is_file and fault.get('slow'):
            for at in range(0, len(rest), 50_000):
                try: self.wfile.write(rest[at:at + 50_000]); self.wfile.flush()
                except OSError: return
                time.sleep(.1)
            return
        self.wfile.write(rest)
hub = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Hub); threading.Thread(target=hub.serve_forever, daemon=True).start()
env = {k: v for k, v in os.environ.items() if not k.startswith(('HF_', 'RATTLE'))} | {'HOME': home, 'XDG_CONFIG_HOME': f'{home}/config', 'XDG_STATE_HOME': f'{home}/state', 'HF_ENDPOINT': f'http://127.0.0.1:{hub.server_port}'}
def run(*words, **more): own = subprocess.run([program, 'pull', *words], env=env | more, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60); return own.returncode, own.stdout + own.stderr
def check(name, ok, why=''):
    global bad; bad += not ok; print(name, 'ok' if ok else f'FAILED {str(why)[-600:]}', flush=True)
root = f'{home}/.cache/huggingface/hub/models--some--project'; blobs = f'{root}/blobs'
def right(*names): return all(open(f'{root}/snapshots/{sha}/{n}', 'rb').read() == files[n] for n in names)
two = [n for n in files if n.startswith('big/')]

code, out = run('some/project'); check('without a word it lists the files', code != 0 and 'which file' in out and all(n in out for n in files) and 'evil' not in out and 'README' not in out, out)
code, out = run('some/project', 'q8_0'); check('a word that fits two versions is refused', code != 0 and 'Which one' in out and not os.path.exists(f'{root}/snapshots'), out)
fault['break'] = 3; code, out = run('some/project', 'q4_k_m'); check('a broken connection goes on where it was', code == 0 and right(*two) and sum(1 for a in asked if a[1]) >= 3, out)
check('the links show to files named by their checksum', all(os.readlink(f'{root}/snapshots/{sha}/{n}') == f'../../../blobs/{hashlib.sha256(files[n]).hexdigest()}' for n in two) and not [n for n in os.listdir(blobs) if '.' in n], os.listdir(blobs))
check('nothing personal is sent', all(set(a[2]) <= {'Host', 'User-Agent', 'Accept', 'Range'} and a[2]['User-Agent'] == 'rattlesnake' for a in asked), asked[-1])
before = len(asked); code, out = run('some/project', 'q4_k_m'); check('a second time loads nothing', code == 0 and not [a for a in asked[before:] if 'resolve' in a[0]], out)
fault['damage'] = 1; code, out = run('some/project', 'Q8_0-other'); check('a damaged file is loaded once more', code == 0 and 'checksum' in out and right('Some-Q8_0-other.gguf'), out)
os.remove(f'{root}/snapshots/{sha}/Some-Q8_0-other.gguf'); os.remove(f'{blobs}/{hashlib.sha256(files["Some-Q8_0-other.gguf"]).hexdigest()}')
fault['damage'] = 9; code, out = run('some/project', 'Q8_0-other'); check('and thrown away if it is wrong again', code != 0 and 'twice' in out and not os.path.lexists(f'{root}/snapshots/{sha}/Some-Q8_0-other.gguf') and len(os.listdir(blobs)) == 2, (out, os.listdir(blobs))); fault.clear()
for n in two: os.remove(f'{root}/snapshots/{sha}/{n}'); os.remove(f'{blobs}/{hashlib.sha256(files[n]).hexdigest()}')
fault['slow'] = 1; own = subprocess.Popen([program, 'pull', 'some/project', 'q4_k_m'], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)); time.sleep(2)
os.killpg(own.pid, signal.SIGINT); own.wait(10); time.sleep(.5); part = f'{blobs}/{hashlib.sha256(files[two[0]]).hexdigest()}.incomplete'; had = os.path.getsize(part) if os.path.exists(part) else 0; time.sleep(.5)
check('Ctrl+C stops it, also curl, and no half model is found', 0 < had < len(files[two[0]]) and os.path.getsize(part) == had and not os.path.lexists(f'{root}/snapshots/{sha}/{two[0]}'), had)
fault.clear(); before = len(asked); code, out = run('some/project', 'q4_k_m'); check('and the next start goes on from there', code == 0 and right(*two) and any(a[1] == f'bytes={had}-' for a in asked[before:]) and 'the other' in out, (out, had))
code, out = run('some/nothing', 'x'); check('a project that is not there', code != 0 and '404' in out, out)
for words in (['../x', 'y'], ['a/b/c', 'x'], ['-x/y', 'q'], ['nonsense'], [], ['qwen4', '--what']): code, out = run(*words); check(f'refused: pull {" ".join(words)}', code != 0 and 'panicked' not in out, out)
os.makedirs(f'{home}/empty', exist_ok=True); code, out = run('some/project', 'q8_0-other', PATH=f'{home}/empty'); check('without curl it says so', code != 0 and 'curl' in out, out)
code, out = run('some/project', 'q4_k_m', HF_ENDPOINT='http://example.org'); check('an address without encryption is not used', 'http://example.org' not in out, out) if '--web' in sys.argv else None
own = subprocess.run([program, 'run', 'qwen4', 'Hi'], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30); check('run without the model names pull, and asks nobody who cannot answer', own.returncode != 0 and '`pull qwen4`' in own.stderr, own.stderr)
print(f'{bad} failed' if bad else 'all ok'); sys.exit(bad > 0)

#!/usr/bin/env python3
"""check_terminal.py PROGRAM [MODEL [OPTIONS]]: checks `chat` and the line editor with a small server of its own, which needs no model. With MODEL also the
program without a server: a conversation, prompts from a file and a pipe, stop texts, and the limit on thoughts. That loads the model five times."""
import fcntl, http.server, json, os, pty, re, select, signal, struct, subprocess, sys, tempfile, termios, threading, time, unicodedata
# A shell that starts this with `&` has Ctrl+C ignored, and the programs below would inherit that.
signal.signal(signal.SIGINT, signal.default_int_handler)
bad = 0; program = sys.argv[1:2] + ['-m'] + sys.argv[2:]; asked = []; loads = []; PROMPT = b'\n> '; UP, DOWN, RIGHT, LEFT = (b'\x1b[' + x for x in (b'A', b'B', b'C', b'D'))
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-900:]}'), flush=True)
def run(args, given=''):
    r = subprocess.run(program + args, input=given, capture_output=True, text=True, timeout=600); return r.returncode, r.stdout, r.stderr
def typed(command, steps, columns=80, lines=24, patience=600, **env):
    """Runs a command in a terminal. Each step is what to wait for and what to type then, at once or as a list of keys. Gives the exit code, the output, and whether the terminal is as before."""
    one, other = pty.openpty(); fcntl.ioctl(other, termios.TIOCSWINSZ, struct.pack('HHHH', lines, columns, 0, 0)); usual = termios.tcgetattr(other)
    p = subprocess.Popen(command, stdin=other, stdout=other, stderr=other, env={**os.environ, 'TERM': 'xterm', **env}, preexec_fn=lambda: (os.setsid(), fcntl.ioctl(0, termios.TIOCSCTTY, 0)))
    seen = b''; at = 0; steps = list(steps); end = time.time() + patience
    while time.time() < end:
        if select.select([one], [], [], .1)[0]: seen += os.read(one, 65536)
        elif p.poll() is not None: break
        while steps and (found := seen.find(steps[0][0], at)) >= 0:
            at = found + len(steps[0][0]); keys = steps.pop(0)[1]
            if callable(keys): keys(p)
            else:
                for part in keys if isinstance(keys, list) else [keys]: os.write(one, part); time.sleep(.005)
    else: p.kill()
    same = termios.tcgetattr(other) == usual; os.close(one); os.close(other); return p.wait(), seen, same and not steps
def screen(data, columns, lines, all_=True):
    """What a terminal of this size shows, with the lines that went out at its top, and the cursor's place. Without `all_`, only the window."""
    rows, row, col, top, kept, first = [[]], 0, 0, 0, (0, 0), None
    for own in re.findall(r'\x1b\[[?\d;]*[A-Za-z]|\x1b[78D]|[^\x1b]', data.decode(errors='replace')):
        end = own[-1]; numbers = [int(x) for x in own[2:-1].split(';') if x.isdigit()] if own[:2] == '\x1b[' else []; count = numbers[0] if numbers else 1
        if own == '\r': col = 0
        elif own in ('\n', '\x1bD'): row += 1
        elif own == '\x1b7': kept = (row - top, col)
        elif own == '\x1b8': row, col = kept[0] + top, kept[1]
        elif own in ('\x1b[?1049h', '\x1b[?1049l'):
            if end == 'h': first = (rows, row, col, top); rows, row, col, top = [[]], 0, 0, 0
            elif first: (rows, row, col, top), first = first, None
        elif own[0] == '\x1b':
            if '?' in own: continue
            if end == 'A': row = max(row - count, top)
            elif end == 'B': row = min(row + count, top + lines - 1)
            elif end == 'C': col = min(col + count, columns - 1)
            elif end == 'H': row, col = top + count - 1, (numbers[1] if len(numbers) > 1 else 1) - 1
            elif end == 'K' and row < len(rows): rows[row] = rows[row][:col]
            elif end == 'J' and numbers == [2]: del rows[top:]
            elif end == 'J' and row < len(rows): rows[row] = rows[row][:col]; del rows[row + 1:]
        elif unicodedata.combining(own): rows[row][col - 1] += own
        else:
            wide = 1 + (unicodedata.east_asian_width(own) in 'WF')
            if col + wide > columns: row += 1; col = 0
            while len(rows) <= row: rows.append([])
            rows[row] += [' '] * (col + wide - len(rows[row])); rows[row][col:col + wide] = [own] + [''] * (wide - 1); col += wide
        while len(rows) <= row: rows.append([])
        top = max(top, row - lines + 1)
    return [''.join(own).rstrip() for own in (rows if all_ else rows[top:])], (row, col)
# A server that answers with the question, thinks before, writes for ever, fails, or breaks off.
class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def give(self, status, body): self.send_response(status); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self):
        if self.path == '/steer': return self.give(200, [dict(id=0, name='calm', path='/calm.gguf', scale=1), dict(id=1, name='b "2"', path='/b.gguf', scale=0)])
        if self.path == '/lora-adapters': return self.give(200, [dict(id=0, name='tale', path='/tale.gguf', scale=1), dict(id=1, name='rhyme', path='/rhyme.gguf', scale=0)])
        if self.path == '/when-refused': return self.give(200, dict(when_refused='off'))
        if self.path == '/numbers': return self.give(200, dict(model='made-up', state='loading' if loads else 'ready'))
        self.give(*((200, dict(data=[dict(id='made-up')])) if self.headers.get('Authorization') in (None, 'Bearer right') else (401, dict(error=dict(message='wrong key')))))
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length']))); asked.append(body); text = body['messages'][-1]['content']
        if text == 'fail': return self.give(400, dict(error=dict(message='no \x1b[31m luck')))
        self.send_response(200); self.end_headers()
        def say(end=None, **delta): self.wfile.write(b'data: ' + json.dumps(dict(choices=[dict(delta=delta, finish_reason=end)])).encode() + b'\n\n'); self.wfile.flush()
        try:
            if text == 'load': loads.append(1); time.sleep(3); loads.clear(); time.sleep(1.5)
            say(role='assistant', content='')
            if text == 'numbers':
                for own in (dict(total=31200, cache=300, processed=10600, time_ms=4000), dict(total=31200, cache=300, processed=31200, time_ms=14000)): self.wfile.write(b'data: ' + json.dumps(dict(choices=[dict(delta={}, finish_reason=None)], prompt_progress=own)).encode() + b'\n\n'); self.wfile.flush(); time.sleep(1.5)
            say(reasoning_content='hm \x1b[5m')
            if text == 'break': return
            if text == 'later': self.wfile.write(b'data: {"error": {"message": "too much"}}\n\n'); return
            if text == 'slow':
                for i in range(600): say(content=f'tick{i} '); time.sleep(.05)
            say(content='you said: '); say(content=text); say('length' if text == 'long' else 'stop')
            if text == 'numbers': self.wfile.write(b'data: ' + json.dumps(dict(choices=[], timings=dict(cache_n=300, prompt_n=30900, prompt_ms=14100, predicted_n=412, predicted_ms=5000, draft_n=100, draft_n_accepted=71, thought_n=230, thought_ms=2800, waited_ms=0, context_n=262144, why_slow='Slow \x1b[31m start.'))).encode() + b'\n\n')
            self.wfile.write(b'data: [DONE]\n\n')
        except OSError: asked.append('closed')
server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Fake); threading.Thread(target=server.serve_forever, daemon=True).start()
here = f'127.0.0.1:{server.server_port}'; chat = sys.argv[1:2] + ['chat', here]; os.environ.pop('RATTLENODE_API_KEY', None)
def piped(command, given, **env): asked.clear(); r = subprocess.run(command, input=given, capture_output=True, text=True, timeout=60, env={**os.environ, **env}); return r.returncode, r.stdout, r.stderr
def lines(steps, **more): asked.clear(); return typed(chat, steps, patience=30, **more)
def bare(own): return re.sub(rb'\x1b\[[\d;]*m', b'', own)
def bodies(): return [body for body in asked if body != 'closed']
def questions(): return [body['messages'][-1]['content'] for body in bodies()]
for args in (['chat', '127.0.0.1:1'], ['chat', 'example.com:80'], ['chat', here, '--what'], ['chat', here, '-n', '0'], ['chat', here, '--think', 'x'], ['chat', here, '--system'], ['chat', here, 'a', 'b']):
    code, out, err = piped(sys.argv[1:2] + args, 'hello\n'); check(f'refuses {" ".join(args).replace(here, "ADDRESS")}', code == 1 and not out and err.count('\n') == 1 and not asked, (code, out, err))
code, out, err = piped(chat, 'a\n', RATTLENODE_API_KEY='wrong'); check('a wrong key', code == 1 and 'wrong key' in err, err)
code, out, err = piped(chat + ['own', '--system', 'Be "kind".', '-n', '7', '--think', 'off'], 'one\\\ntwo\n\nfail\nbreak\nlater\nlong\n/back\n/back\n/back\nthree\nfour\n/new\nfive\n/quit\nnever\n', RATTLENODE_API_KEY='right')
first, last = asked[0], asked[-2]
check('chat through a pipe: the answers', code == 0 and out == ''.join(f'you said: {x}\n' for x in ('one\ntwo', 'long', 'three', 'four', 'five')).replace('you said: long', '\n\nyou said: long') and '> ' not in err, (code, out, err))
check('the fields of a request', {k: v for k, v in first.items() if k != 'messages'} == dict(model='own', stream=True, max_tokens=7, reasoning_effort='none') and first['messages'] == [dict(role='system', content='Be "kind".'), dict(role='user', content='one\ntwo')], first)
check('its errors, and the answers that broke off, are told and left out', all(x in err for x in ('(that failed: no \x1b[31m luck)', '(that failed: the answer broke off)', '(that failed: too much)', '(stopped after the most tokens', '(taken back: long)', '(taken back: one\ntwo)', '(nothing to take back)', '(a new conversation)')), err)
check('the conversation with its thoughts, and /new', last['messages'][1:] == [dict(role='user', content='three'), dict(role='assistant', content='you said: three', reasoning_content='hm \x1b[5m'), dict(role='user', content='four')] and len(asked[-1]['messages']) == 2, asked[-2:])
# In a terminal: the line editor.
code, seen, same = lines([(PROMPT, b'helo' + LEFT + b'l\x1b[Hoh \x1b[F!\r'), (PROMPT, b'new' + UP + DOWN + b'\x7f\x7fo\r'), (PROMPT, UP + UP + b'\x17\xc3\xa4\xe6\xbc\xa2e\xcc\x81' + LEFT + LEFT + b'\x1b[3~\r'), (PROMPT, b'a b' + b'\x1b[1;5D' + b'\x15c\x05\x04\r'), (PROMPT, b'x\x1b'), (b'x', lambda p: time.sleep(.4)), (b'', b'y\r'), (PROMPT, b'\x04')])
check('keys', code == 0 and same and questions() == ['oh hello!', 'no', 'oh \xe4e\u0301', 'cb', 'xy'], (code, same, questions(), seen))
check('pale thoughts, and no answer steers the terminal', re.search(rb'\x1b\[2mhm \xe2\x90\x9b\[5m\x1b\[0m\s*you said: oh hello!', seen), seen)
code, seen, same = lines([(PROMPT, b'one\\\rtwo\r'), (PROMPT, b'\x1b[200~def f():\r\n\treturn 1\r\x1b[2'), (b'', lambda p: time.sleep(.4)), (b'', b'01~end\r'), (PROMPT, UP + UP + UP + b'X\r'), (PROMPT, b'a\rb\r'), (PROMPT, b''), (PROMPT, b'never\x03')])
check('texts of several lines, and two messages at once', code == 0 and same and questions() == ['one\ntwo', 'def f():\n\treturn 1\nend', 'defX f():\n\treturn 1\nend', 'a', 'b'], (code, same, questions(), seen))
code, seen, same = lines([(PROMPT, b'first\r'), (PROMPT, b'secnd\r'), (PROMPT, b'/back\r'), (PROMPT, LEFT + LEFT + b'o\r'), (PROMPT, b'/back\r'), (PROMPT, b'\x15/new\r'), (PROMPT, b'/back\r'), (PROMPT, b'\x04')])
check('/back puts the question into the line', code == 0 and same and questions() == ['first', 'secnd', 'second'] and len(asked[-1]['messages']) == 3 and b'(nothing to take back)' in seen, (code, same, asked, seen))
code, seen, same = lines([(PROMPT, b'slow\r'), (b'tick3', b'\x03'), (PROMPT, b'next\r'), (PROMPT, b'\x03')])
check('Ctrl+C ends an answer, and what came stays', code == 0 and same and b'(stopped)' in seen and 'closed' in asked and bodies()[-1]['messages'][1]['content'].startswith('tick0 tick1 tick2 tick3') and b'tick99' not in seen, (code, same, asked, seen))
code, seen, same = lines([(PROMPT, b'half a line'), (b'line', lambda p: p.send_signal(signal.SIGTERM))]); check('a signal gives the terminal back', code == -signal.SIGTERM and same and seen.endswith(b'\x1b[?2004l'), (code, same, seen))
code, seen, same = lines([(PROMPT, b'plain\r'), (PROMPT, b'\x04')], TERM='dumb'); check('a terminal that knows no marks gets plain lines', code == 0 and questions() == ['plain'] and b'\x1b[J' not in seen, (code, asked, seen))
# The commands.
code, seen, same = lines([(PROMPT, b'numbers\r'), (PROMPT, b'/set numbers off\r'), (PROMPT, b'numbers\r'), (PROMPT, b'/stats\r'), (PROMPT, b'\x04')])
line, second = b'read 30,900 tokens in 14 s, 2,191 tokens/s   under 1% known   first word 14 s', b'wrote 412 tokens in 5.0 s, 82 tokens/s   drafts 71% right   total 19 s   chat 12% full'
check('how far the prompt is read, the numbers of an answer, and why it was slow', code == 0 and same and bare(seen).count(line) == bare(seen).count(second) == 1 and re.search(rb'Reading  .*1\d,\d\d\d of 31,200 tokens.*2,575 tokens/s.* s left', seen)
    and seen.count(b'Slow \xe2\x90\x9b[31m start.') == 2 and b'230 tokens in 2.8 s' in seen and bodies()[0]['return_progress'] and bodies()[0]['timings_per_token'] and not any('Reading' in own for own in screen(seen, 80, 24)[0]), (code, same, seen))
code, seen, same = lines([(PROMPT, b'numbers\r'), (PROMPT, b'\x04')], NO_COLOR='1'); check('no colors if they are not wanted', code == 0 and line in seen and not re.search(rb'\x1b\[[\d;]*m', seen) and b's left' in seen, (code, seen))
code, seen, same = typed(sys.argv[1:2] + ['--plain'] + chat[1:], [(PROMPT, b'numbers\r'), (PROMPT, b'\x04')], patience=30); check('--plain: no colors, and nothing that is written over', code == 0 and same and line in seen and not re.search(rb'\x1b\[[\d;]*m|\x1b7|\?2026', seen) and b'left' not in seen, (code, seen))
code, seen, same = lines([(PROMPT, b'load\r'), (PROMPT, b'slow\r'), (b'tick9', b'\x03'), (PROMPT, b'\x04')])
check('a server that loads the model first, and times without its numbers', code == 0 and same and re.search(rb'Loading the model  .*Waiting  .*model loaded in [2-4]\.\d s   first word [0-3]\.\d s', seen, re.S) and len(re.findall(rb'total \d\.\d s', seen)) == 2 and b'Loading' not in seen.split(b'> slow')[-1], (code, same, seen))
code, seen, same = lines([(PROMPT, b'numbers\r'), (PROMPT, b'\x04')], columns=40); check('a narrow window: the bar stays in its line', code == 0 and all(len(re.sub(r'\x1b\[[\d;?]*[A-Za-z]', '', own)) < 40 for own in re.split(r'[\r\n]|\x1b8', seen.decode()) if 'Reading' in own), seen)
with tempfile.TemporaryDirectory() as folder:
    note, picture = f'{folder}/my note.txt', f'{folder}/p.png'; open(note, 'w').write('17 marbles'); open(picture, 'wb').write(b'\x89PNG\r\n\x1a\nab'); open(f'{folder}/raw', 'wb').write(b'\xff\x00\xfe')
    code, seen, same = lines([(PROMPT, b'/fi\t' + folder.encode() + b'/my\thow many?\r'), (PROMPT, b'/file ' + folder.encode() + b'/raw\r'), (PROMPT, b'/image ' + folder.encode() + b'/p\t\r'), (PROMPT, b'/image ' + note.encode() + b'\r'), (PROMPT, b'see\r'),
        (PROMPT, b'/retry\r'), (PROMPT, b'/back\r'), (PROMPT, b'\x15/set temp .5\r'), (PROMPT, b'/set top_k 40\r'), (PROMPT, b'/set tmp 1\r'), (PROMPT, b'/set temp x\r'), (PROMPT, b'/think off\r'), (PROMPT, b'/think lots\r'), (PROMPT, b'/system Be brief.\r'), (PROMPT, b'again\r'),
        (PROMPT, b'/new\r'), (PROMPT, b'/system\r'), (PROMPT, b'/etc/fstab?\r'), (PROMPT, b'/retri\r'), (PROMPT, b'/r\t\r'), (PROMPT, b'/help\r'), (PROMPT, b'/s\t'), (b'/stats\r\n', b'\x15/quit\r')])
    all_ = bodies(); shown = [dict(type='image_url', image_url=dict(url='data:image/png;base64,iVBORw0KGgphYg==')), dict(type='text', text='see')]
    check('/file with the Tab key, and what is no text', len(all_) == 6 and all_[0]['messages'][0]['content'] == f'{note}:\n```\n17 marbles\n```\n\nhow many?' and b"raw isn't a text file" in seen, (len(all_), all_[:1], seen))
    check('/image and /retry', len(all_) == 6 and all_[1]['messages'][-1]['content'] == shown == all_[2]['messages'][-1]['content'] and len(all_[1]['messages']) == len(all_[2]['messages']) == 3 and b"isn't a PNG or JPEG" in seen, all_[1:3])
    check('/set, /think and /system', len(all_) == 6 and all_[3]['temperature'] == .5 and all_[3]['top_k'] == 40 and all_[3]['reasoning_effort'] == 'none' and all_[3]['messages'][0] == dict(role='system', content='Be brief.') and all_[3]['messages'][-1]['content'][1]['text'] == 'again'
        and all(x in seen for x in (b'Did you mean temp?', b'(x is no value for temp)', b'(/think is off, low, medium, high, max)')), (all_[3:4], seen))
    check('a path is no command, and a wrong command is told', code == 0 and same and len(all_) == 6 and all_[4]['messages'] == [dict(role='user', content='/etc/fstab?')] == all_[5]['messages'] and b"/retri isn't a command. Did you mean /retry?" in seen and b'/set   /steer   /system   /save   /stats' in seen, (code, same, all_[4:], seen))
# Help while typing, the search, and chats that are saved. All in a folder of its own.
with tempfile.TemporaryDirectory() as folder:
    env = dict(HOME=folder, XDG_STATE_HOME=folder, VISUAL='', EDITOR=f'sh {folder}/editor'); saved = f'{folder}/rattlenode/saved'; open(f'{folder}/editor', 'w').write('printf " and more" >> "$1"\n')
    code, seen, same = lines([(PROMPT, b'/sa'), (b'only you can read', b'\x15first one\r'), (PROMPT, b'second\r'), (PROMPT, b'\x12one\r'), (PROMPT, b'draft\x12sec\x03!\r'), (PROMPT, b'\x04')], **env)
    check('help while a command is typed, and Ctrl+R', code == 0 and same and questions() == ['first one', 'second', 'first one', 'draft!'] and 'only you can read' not in '\n'.join(screen(seen, 80, 24)[0]), (code, questions(), seen))
    code, seen, same = lines([(PROMPT, b'/copy\r'), (PROMPT, b'/load\r'), (PROMPT, b'code:\\\r```\\\rx = 1\\\r```\r'), (PROMPT, b'/copy code\r'), (PROMPT, b'/save my chat\r'), (PROMPT, b'/system Be kind.\r'), (PROMPT, b'more\r'), (PROMPT, b'/save\r'), (PROMPT, b'/new\r'), (PROMPT, b'other\r'), (PROMPT, b'/copy\r'), (PROMPT, b'/save my-chat\r'),
        (PROMPT, b'/save ../x\r'), (PROMPT, b'/save\r'), (PROMPT, b'/chats\r'), (PROMPT, b'/load my-chat\r'), (PROMPT, f'/export {folder}/out.md\r'.encode()), (PROMPT, f'/export {folder}/out.md\r'.encode()), (PROMPT, b'/edit some\r'), (PROMPT, b'\r'), (PROMPT, b'/load\r'), (b'Which chat?', UP + b'\r'), (PROMPT, b'/load nothing\r'), (PROMPT, b'\x04')], **env)
    files = sorted(os.listdir(saved)) if os.path.isdir(saved) else []; told = bare(seen).decode(errors='replace'); all_ = bodies()
    check('/save, /load and /chats', code == 0 and same and files == ['my-chat.json', 'other.json'] and all(os.stat(f'{saved}/{x}').st_mode & 0o777 == 0o600 for x in files) and os.stat(saved).st_mode & 0o777 == 0o700
        and all(x in told for x in ('(there is no answer yet)', '(no chat is saved yet', '(saved as my-chat.', 'a chat named my-chat already', '(a name has letters', '(saved as other.', '(my-chat is loaded, 2 answers. The last question was: more)', 'there is no chat named nothing')), (code, same, files, told))
    check('a loaded chat goes on, and /edit', len(all_) == 4 and [x['content'] for x in all_[3]['messages']] == ['Be kind.', 'code:\n```\nx = 1\n```', 'you said: code:\n```\nx = 1\n```', 'more', 'you said: more', 'some and more'], all_[3:])
    check('/copy', seen.count(b'\x1b]52;c;') == 2 and b'\x1b]52;c;eCA9IDEK\x07' in seen and b'\x1b]52;c;eW91IHNhaWQ6IG90aGVy\x07' in seen, seen)
    check('/export writes a new file only', os.path.exists(f'{folder}/out.md') and open(f'{folder}/out.md').read().count('## Answer') == 2 and 'is there already' in told, told)
code, seen, same = lines([(PROMPT, b'/steer\r'), (PROMPT, b'one\r'), (PROMPT, b'/steer 2\r'), (PROMPT, b'two\r'), (PROMPT, b'/steer calm off\r'), (PROMPT, b'three\r'), (PROMPT, b'/steer nobody 1\r'), (PROMPT, b'/steer 5000\r'), (PROMPT, b'/steer x\r'), (PROMPT, b'\x04')])
check('/steer', code == 0 and same and [own.get('steer') for own in bodies()] == [None, {'calm': 2, 'b "2"': 2}, {'calm': 0, 'b "2"': 2}] and all(x in seen for x in (b'calm is at 1, b "2" is off', b'calm is off, b "2" is at 2', b'there is no file nobody', b'from -1000 to 1000', b'is a number, or off')), (code, same, seen))
code, seen, same = lines([(PROMPT, b'/lora rhyme 0.5\r'), (PROMPT, b'one\r'), (PROMPT, b'/lora off\r'), (PROMPT, b'two\r'), (PROMPT, b'\x04')])
check('/lora', code == 0 and same and [own.get('lora') for own in bodies()] == [[dict(id=0, scale=1), dict(id=1, scale=.5)], [dict(id=0, scale=0), dict(id=1, scale=0)]] and b'tale is at 1, rhyme is at 0.5' in seen, (code, same, seen))
code, seen, same = lines([(PROMPT, b'/when-refused\r'), (PROMPT, b'one\r'), (PROMPT, b'/when-refused steer:1\r'), (PROMPT, b'two\r'), (PROMPT, b'/when-refused\r'), (PROMPT, b'/when-refused off\r'), (PROMPT, b'three\r'), (PROMPT, b'\x04')])
check('/when-refused', code == 0 and same and [own.get('when_refused') for own in bodies()] == [None, 'steer:1', 'off'] and b'stays as it is' in seen and seen.count(b'is written again with steer:1') == 2, (code, same, seen))
# What the screen shows after changes in lines that wrap, against the text itself.
for name, text, columns, high in (('a long line', 'abcdefghij' * 9, 20, 24), ('one that ends at the edge', 'x' * 38, 20, 24), ('wide characters', '\u6f22a' * 25, 21, 24), ('more than the screen has', ''.join(f'{i:03} ' for i in range(150)), 20, 8)):
    keys = [x.encode() for x in text] + [LEFT] * 30 + [b'-'] + [RIGHT] * 5 + [b'\x7f', b'\x1b[F', b'\r']
    want = text[:-30] + '-' + text[-30:]; want = want[:-26] + want[-25:]
    code, seen, same = lines([(PROMPT, keys), (PROMPT, b'\x04')], columns=columns, lines=high)
    rows, _ = screen(seen, columns, high); shown = '\n'.join(rows); own = ''.join(rows[next(i for i, row in enumerate(rows) if row.startswith('> ')):]).split('hm ')[0]
    squeezed = lambda t: t.replace(' ', ''); check(f'the screen with {name}', code == 0 and same and questions() == [want] and (high < 24 or squeezed(own) == '>' + squeezed(want)) and squeezed(want)[-60:] in squeezed(own), (questions(), shown))
# The bars with made-up numbers: a line of the log in the middle, all ways to end, other terminals, and a window that gets narrower.
def demo(*words, steps=(), **more): return typed(sys.argv[1:2] + ['demo', *words], steps, patience=30, **more)
def narrower(p): fcntl.ioctl(os.open(f'/proc/{p.pid}/fd/2', os.O_RDWR | os.O_NOCTTY), termios.TIOCSWINSZ, struct.pack('HHHH', 24, 60, 0, 0)); time.sleep(.3)
for columns in (60, 80, 120, 200):
    code, seen, same = demo('loading', 'quick', columns=columns); rows, at = screen(seen, columns, 24); shown = '\n'.join(rows)
    check(f'the loading of a model in {columns} columns', code == 0 and same and len(rows[0]) <= columns and 'a made-up warning' in rows[0] and rows[1 + (len(rows[1]) < 30 and 'middle' in rows[1])].startswith('\u2713 Made-up 35B is ready') and '%' not in shown and at[1] == 0 and all(x in shown for x in ('weights 2.1', '7.4 of   8.6 GB', 'RAM')) and seen.endswith(b'\n'), shown)
code, seen, same = demo('loading', 'quick', steps=[(b'warning', narrower)]); check('a window that gets narrower', code == 0 and same and '%' not in '\n'.join(screen(seen, 80, 24)[0][-8:]), seen)
for name, act, ends in (('Ctrl+C', b'\x03', -signal.SIGINT), ('a signal', lambda p: p.send_signal(signal.SIGTERM), -signal.SIGTERM)):
    code, seen, same = demo('wait', steps=[(b'1.0 s', act)]); rows, at = screen(seen, 80, 24); check(f'{name} takes the bar away', code == ends and same and rows[at[0]] in ('', '^C') and not any('Doing' in own for own in rows) and seen.rfind(b'\x1b[?25h') > seen.rfind(b'\x1b[?25l'), (code, seen[-300:]))
code, seen, same = demo('fails'); rows, at = screen(seen, 80, 24); check('a fault takes the bar away', code == 1 and same and 'a made-up fault' in rows[0] and rows[1:] == [''] and seen.rfind(b'\x1b[?25h') > seen.rfind(b'\x1b[?25l'), (code, seen))
code, seen, same = demo('loading', 'quick', TERM='dumb'); check('nothing is drawn over in a terminal that knows no marks', code == 0 and b'\x1b' not in seen and b'is ready after' in seen, seen)
code, seen, same = demo('loading', 'quick', LC_ALL='C'); check('only plain signs without UTF-8', code == 0 and all(own < 128 for own in seen) and b'####' in seen, seen)
code, seen, same = demo('answer', 'quick'); rows, at = screen(seen, 80, 24); shown = '\n'.join(rows)
check('an answer with its shape', code == 0 and same and all(x in rows for x in ('A heading', '\u2022 the first point', '\u2502 A quote of somebody.', 'def add(one, other):  # a comment', '    return one + other + 17')) and not any(x in shown for x in ('tokens/s', '**', '```')) and 'Muse Glimmer \u2502     9 \u2502 18.3 GB' in rows, shown)
code, seen, same = demo('again'); rows, at = screen(seen, 80, 24); shown = '\n'.join(rows).rstrip()
check('an answer that is written again: the search and the comparing have a bar, and none stays', code == 0 and same and re.search(rb'Finding out how it refuses, once.*\d+ of 64.*Comparing other answers.*2 of 2', bare(seen), re.S)
    and 'Finding' not in shown and 'Comparing' not in shown and shown == 'Made-up thoughts.\n(this answer began as a refusal, so others are compared)\nThoughts of one try.\n\n(another try)\nThoughts of the next.\n\n(it is written with its refusal direction at strength 1)\n\nThe answer.', (code, rows))
for columns in (50, 80, 120):
    code, seen, same = demo('server', columns=columns); rows, at = screen(seen, columns, 24); shown = '\n'.join(rows); live = '\n'.join(own for part in seen.split(b'\x1b[?2026h')[1:] for own in screen(part, columns, 24)[0])
    check(f'the terminal of a server in {columns} columns', code == 0 and same and all(len(own) < columns for own in rows) and all(x in live for x in ('Reading', 'Thinking', 'Finding out how', 'Writing', 'RTX 3060 Ti', '1 waiting', 'Ready')) and 'Answering' not in shown and 'Ready' not in shown
        and re.search(r'✓ Web page   answered in 7\.5 s.*\n  ↻ began as a refusal, so it was written again', shown) and 'wrote 200 tokens in 2.5 s, 80 tokens/s' in shown and '! curl   left before the first word' in shown and '\n1 answer   ' in shown, shown)
code, seen, same = demo('server', steps=[(b'Thinking', b'typed\r'), (b'Writing', b'\x03')]); rows = screen(seen, 80, 24)[0]; check('keys don\'t show in it, and Ctrl+C takes its rows away', code == -signal.SIGINT and same and b'typed' not in seen and not any('Answering' in own for own in rows), (code, same, rows))
code, seen, same = typed(['bash', '-mc', '"$0" demo server & wait', *sys.argv[1:2]], [], patience=30); check('behind a shell, a server draws no rows', code == 0 and same and b'Answering' not in seen and b'answered in' in seen, seen)
code, out, err = piped(sys.argv[1:2] + ['demo', 'answer', 'quick'], ''); check('through a pipe, an answer stays as it was written', code == 0 and out == open(os.path.join(os.path.dirname(__file__), '../app/src/demo.md')).read() + '\n' and '\x1b' not in err, (out, err))
# The view of the whole window, with made-up numbers.
for columns, high in ((60, 24), (80, 24), (120, 40), (200, 60)):
    code, seen, same = demo('top', columns=columns, lines=high, steps=[(b'q ends', b'2'), (b'Were there', b'3'), (b'line 200', UP), (b'line', b'?'), (b'ends this view', b'1'), (b'q ends', b'')] + [(b'', lambda p: time.sleep(.3)), (b'', b'q')]); first = seen.split(b'\x1b[?1049l')[0]
    views = [screen(part, columns, high, False)[0] for part in (first[:first.find(b'Were there')], first)]; shown = '\n'.join(views[1])
    check(f'top in {columns} columns', code == 0 and same and all(len(own) <= columns for own in views[1]) and len(views[1]) <= high and all(x in shown for x in ('made-up', '462', 'RTX 3060 Ti', 'Tesla P100', 'RAM', '22,400 of 31,200 tokens', '76 \u00b0C hot', 'q ends')) and screen(seen, columns, high)[0] == [''] and seen.rfind(b'\x1b[?25h') > seen.rfind(b'\x1b[?25l'), (code, same, shown))
for name, act, ends in (('Esc', b'\x1b', 0), ('Ctrl+C', b'\x03', 0), ('a signal', lambda p: p.send_signal(signal.SIGTERM), -signal.SIGTERM)):
    code, seen, same = demo('top', steps=[(b'q ends', act)]); check(f'{name} ends top, and the first screen is back', code == ends and same and b'\x1b[?1049l' in seen and screen(seen, 80, 24)[0] == [''], (code, same, seen[-200:]))
code, seen, same = demo('top', columns=50, lines=10, steps=[(b'are needed', b'q')]); check('top says that a window is too small', code == 0 and same, seen)
code, out, err = piped(sys.argv[1:2] + ['top'], ''); check('top without a terminal', code == 1 and not out and 'status --json' in err, (code, out, err))
for columns in (60, 80, 120): code, seen, same = demo('bench', columns=columns); rows = screen(seen, columns, 60)[0]; check(f'the report of bench in {columns} columns', code == 0 and '8% more' in '\n'.join(rows) and '90.0 tokens/s' not in rows[0] and all(len(own) < columns for own in rows), '\n'.join(rows))
server.shutdown()
if len(sys.argv) < 3: print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)
with tempfile.NamedTemporaryFile('w', suffix='.txt') as f:
    f.write('The box holds 17 green marbles and 4 red ones.'); f.flush()
    # Mistakes, which are told before the model is loaded.
    for args in (['--chat', '--raw'], ['--chat', '--serve'], ['-f', '/nothing/here'], ['--raw', '-p', 'a', '--think-most', '5'], ['--think-most', 'x', '-p', 'a'], ['--stop']):
        code, out, err = run(args); check(f'refuses {" ".join(args)}', code != 0 and not out and err and 'panicked' not in err, (code, out, err))
    few = ['--temp', '0', '--think-most', '60', '-n', '300']
    code, out, err = run(few + ['-p', 'How many green marbles? Only the number.', '-f', f.name]); check('a file after the prompt', code == 0 and out.strip().startswith('17'), (code, out, err))
    code, out, err = run(['--raw', '--temp', '0', '-n', '40', '--stop', ' nine', '--stop', ' seven'], 'One, two, three, four, five,'); check('a pipe, and a text that ends the answer', code == 0 and 'six' in out and 'seven' not in out and '\x1b' not in out, (code, out, err))
    # A conversation through a pipe, with an answer for each message on standard output.
    code, out, err = run(few + ['--chat', '--system', 'Answer with one word.', '-p', 'My name is Zoe. Say hello.'], 'What is\\\nmy name?\n\n/new\nDo you know my name? Say yes or no.\n/quit\nnever read\n')
    lines = [line for line in out.split('\n') if line.strip()]; check('a conversation: it is remembered, and /new forgets it', code == 0 and len(lines) == 3 and 'Zoe' in lines[1] and lines[2].lower().startswith('no') and '\x1b' not in out + err, (code, lines, err))
# The same in a terminal: with a mark for the input, pale thoughts, and an end at Ctrl-D.
code, seen, same = typed(program + few + ['--chat'], [(PROMPT, b'Say exactly: blue whaXle' + LEFT * 2 + b'\x7f\n'), (PROMPT, b'/back\r'), (PROMPT, b'\x15Is there an earlier question in this chat? Say yes or no.\r'), (PROMPT, b'\x04')])
check('a conversation in a terminal', code == 0 and same and re.search(rb'\x1b\[2m.*\x1b\[0m\s*[Bb]lue whale', seen, re.S), seen)
check('/back is forgotten by the model', re.search(rb'\x1b\[0m\s*[Nn]o\b', seen.split(b'(taken back)')[-1]), seen)
code, seen, same = typed(program + ['--chat', '--temp', '0', '-n', '4000'], [(PROMPT, b'Count from 1 to 2000, all numbers.\r'), (b'\x1b[2m', lambda p: time.sleep(2)), (b'', b'\x03'), (PROMPT, b'\x04')])
check('Ctrl+C ends an answer of the model', code == 0 and same and b'(stopped)' in seen, seen)
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

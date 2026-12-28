#!/usr/bin/env python3
"""check_ahead.py PROGRAM QWEN4 [OPTIONS]: what reading the next prompt ahead (on by default) and drafts that follow changed names (RATTLE_FOLLOW=1)
gain with Qwen4, docs/SPEEDUPS.md. Needs both cards and an idle computer, and some five minutes. Starts four servers, one after another: with the
model's drafter and with --draft ngram, each without and with both. AHEAD_ONLY=1 leaves
the names out. Prints the times, and fails if a new message had to wait for the reading ahead."""
import json, os, re, subprocess, sys, threading, time, urllib.request
PORT = int(os.environ.get('PORT', '8098')); program, model = sys.argv[1:3]; more = sys.argv[3:]; bad = 0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if subprocess.run(['pgrep', '-x', 'ffmpeg|HandBrakeCLI'], stdout=subprocess.DEVNULL).returncode == 0 and 'ANYWAY' not in os.environ: sys.exit('a video conversion runs')
TOOLS = [dict(type='function', function=dict(name='read_file', description='Reads a part of a file.', parameters=dict(type='object', properties=dict(path=dict(type='string'), part=dict(type='integer')), required=['path', 'part'])))]
def user(text): return dict(role='user', content=text)
def said(answer): return {k: v for k, v in answer.items() if k in ('role', 'content', 'reasoning_content')}
def run(draft, on):
    log = []; env = dict(os.environ, RATTLE_AHEAD='log', RATTLE_FOLLOW='1' if on else '0'); out = {}
    # With both, it is the program's own default that is tested.
    if on: del env['RATTLE_AHEAD']
    server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), '--ctx-size', '65536', '--threads', '16', '--cache-gib', '4', '--draft', draft, '--draft-k', '2' if draft == 'model' else '4', *more], stderr=subprocess.PIPE, text=True, env=env)
    threading.Thread(target=lambda: [log.append(line) for line in server.stderr], daemon=True).start()
    def ask(name, messages, most=400, **fields):
        body = json.dumps(dict(messages=messages, max_tokens=most, temperature=0, **fields)).encode()
        start = time.time()
        with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=900) as r: a = json.loads(r.read())
        t = a['timings']; first = time.time() - start - t['predicted_n'] / max(t['predicted_per_second'], 1e-9); out[name] = (first, t['prompt_n'], t['predicted_per_second'], a['choices'][0]['message'].get('content'))
        print(f"  {name}: {t['prompt_n']} tokens read, first token after {first:.2f} s, {t['cache_n']} known, {t['predicted_n']} written at {t['predicted_per_second']:.1f} a second, {a['choices'][0]['finish_reason']}", flush=True)
        # Only a finished answer is followed by reading ahead.
        if 'the end' in name and a['choices'][0]['finish_reason'] != 'stop': print('NOT TESTED: this answer has no end of its own: ' + repr(a['choices'][0]['message'])[-300:])
        return a['choices'][0]['message']
    try:
        while not any('listening' in line for line in log):
            if server.poll() is not None: sys.exit(''.join(log[-20:]))
            time.sleep(.2)
        ask('to get warm', [user('Hi')], 24)
        if draft == 'model':
            chat = [user('How many days lie between 3 March and 19 November? Answer in one sentence.')]
            chat += [said(ask('a question with thoughts', chat, 2000)), user('And how many weeks is that?')]
            time.sleep(4); ask('the next message', chat, 16)
            # Twelve calls with their thoughts and results, as an agent sends them.
            text = open(ROOT + '/PROGRESS.md').read(); chat = [user('Read parts 0 to 11 of notes.md one after another and no others, then say in one short sentence what it is about.')]
            ask('a long task begins', chat, 8, tools=TOOLS)
            for k in range(12):
                call = dict(id=f'c{k}', type='function', function=dict(name='read_file', arguments=json.dumps(dict(path='notes.md', part=k))))
                chat += [dict(role='assistant', content='', reasoning_content=f'I need part {k} next. ' + text[60000 + 600 * k:60600 + 600 * k], tool_calls=[call]), dict(role='tool', tool_call_id=f'c{k}', content=text[3000 * k:3000 * k + 3000])]
                if k < 11: ask(f'call {k + 1}', chat, 8, tools=TOOLS)
            answer = said(ask('the end of the long task', chat, 6000, tools=TOOLS)); chat += [answer]
            ask('a message at once after it', chat + [user('Thanks. Is it about software?')], 16, tools=TOOLS)
            answer = said(ask('the end once more', chat[:-1], 6000, tools=TOOLS)); time.sleep(20)
            ask('a message some time after it', chat[:-1] + [answer, user('Which language is it written in?')], 16, tools=TOOLS)
        if 'AHEAD_ONLY' in os.environ: code = ''
        else: code = open(ROOT + '/engine/serve/src/lookup.rt').read()
        if code: ask('a name is changed', [user(f'```\n{code}```\nRename the struct `Lookup` to `RunTable` and the variable `text` to `written` everywhere. Give back the whole file, and nothing else.')], 5000, chat_template_kwargs=dict(enable_thinking=False))
        for line in log:
            if re.search(r'read again|tokens ahead', line): print('   ', line.strip())
        return out
    finally: server.terminate(); server.wait()
for draft in ('model',) if 'AHEAD_ONLY' in os.environ else ('model', 'ngram'):
    print(f'--draft {draft}, without', flush=True); before = run(draft, False)
    print(f'--draft {draft}, with both', flush=True); after = run(draft, True)
    for name in before:
        a, b = before[name], after[name]
        if 'message' in name: print(f'{name}: {a[0]:.2f} s before the first token, now {b[0]:.2f}')
        if 'name' in name: print(f'{name}: {a[2]:.1f} tokens a second, now {b[2]:.1f}, ' + ('the same text' if a[3] == b[3] else 'ANOTHER TEXT, look whether a rounding explains it'))
    if draft == 'model':
        a, b = before['a message at once after it'][0], after['a message at once after it'][0]
        # One part of 512 tokens may still have to end first.
        if b > 1.2 * a + .5: bad += 1; print('FAILED: a message at once after an answer took longer')
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

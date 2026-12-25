#!/usr/bin/env python3
"""check_lending.py PROGRAM MODEL DRAFTER [CONTEXT [OPTIONS]]: Muse Glimmer's drafter lends its memory to a long text and comes back for a short one, and all answers
are those of a server without drafts. Also prints the speeds of six questions. The limit is lowered to BOTH (4096) tokens. With BOTH=0 it is the real one
of about 85,000, whose texts take some 20 minutes to read."""
import json, os, re, subprocess, sys, threading, time, urllib.request
PORT = 8097; bad = 0; program, model, drafter = sys.argv[1:4]; context = sys.argv[4] if len(sys.argv) > 4 else '163840'; more = sys.argv[5:]; both = os.environ.get('BOTH', '4096')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS = ['Write a Python function that merges two sorted lists, with a docstring.', 'Explain in simple words why the sky is blue.', 'Write the beginning of a story about a lighthouse keeper.', 'What is 48 times 37? Show each step.', 'Give me a JSON object with five countries, their capitals and populations.', 'Erkläre auf Deutsch, wie ein Kühlschrank funktioniert.']
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:1500], flush=True)
def ask(path, body):
    with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=1800) as r: return json.loads(r.read())
def run(most, *options):
    """The answers and speeds of one server, and up to how many tokens the drafter stays. `most` is that number, or None to find it."""
    log = []; server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), '--ctx-size', context, '--threads', '16', '--batch-size', '512', *more, *options], stderr=subprocess.PIPE, text=True, env=dict(os.environ, RATTLE_PROFILE='1', **({} if both == '0' else dict(RATTLE_BOTH=both))))
    threading.Thread(target=lambda: [log.append(line) for line in server.stderr], daemon=True).start()
    try:
        while not any('listening' in line for line in log):
            if server.poll() is not None: sys.exit(''.join(log[-20:]))
            time.sleep(.2)
        most = most or next((int(own[1]) for own in (re.search(r'texts of more than (\d+) tokens', line) for line in log) if own), None)
        if most is None: sys.exit('the drafter lends nothing with this context')
        def fits(): return [line.strip() for line in log if '[profile fit]' in line]
        out = []
        def go(name, body, path='/v1/completions'):
            before = len(fits()); a = ask(path, dict(body, temperature=0)); c = a['choices'][0]; t = a['timings']
            out.append((name, c.get('text', str(c.get('message'))), t['predicted_per_second'], t['prompt_n'], t['cache_n'], fits()[before:])); print('  ', name, f"{t['predicted_n']} tokens at {t['predicted_per_second']:.1f} a second, {t['prompt_n']} read in {t['prompt_ms'] / 1e3:.1f} s, {t['cache_n']} known", *fits()[before:], flush=True)
            return a
        def question(k, name): go(name, dict(messages=[dict(role='user', content=QUESTIONS[k])], max_tokens=160), '/v1/chat/completions')
        go('to get warm', dict(prompt='Hi', max_tokens=24))
        for k in range(6): question(k, f'question {k + 1}')
        text = open(ROOT + '/PROGRESS.md').read(); tokens = ask('/tokenize', dict(content=text))['tokens'][:most - 100]
        while len(tokens) < most - 100: tokens += tokens[:most - 100 - len(tokens)]
        go('a text that grows past the limit while it is written', dict(prompt=tokens, max_tokens=260, ignore_eos=True))
        question(0, 'the first question again')
        go('the long text again, and more', dict(prompt=tokens + tokens[:300], max_tokens=60, ignore_eos=True))
        question(3, 'the fourth question again')
        go('exactly up to the limit', dict(prompt=tokens + tokens[:68], max_tokens=32, ignore_eos=True))
        return out, most, fits()
    finally: server.terminate(); server.wait()
print('with the drafter', flush=True); own, most, fits = run(None, '--draft', 'model', '--draft-model', drafter)
print(f'without drafts. The limit is {most} tokens', flush=True); other, _, _ = run(most, '--draft', 'none')
for a, b in zip(own, other): check(f'the same answer: {a[0]}, {b[2]:.1f} tokens a second without drafts and {a[2]:.1f} with them', a[1] == b[1], (a[1], b[1]))
check(f'the drafter left and came back: {fits}', sum('left' in line for line in fits) >= 2 and sum('came back' in line for line in fits) >= 2)
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

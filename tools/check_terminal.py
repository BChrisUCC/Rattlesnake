#!/usr/bin/env python3
"""check_terminal.py PROGRAM MODEL [OPTIONS]: checks the program without the server: a conversation, prompts from a file and a pipe, stop texts, and
the limit on thoughts. Loads the model four times."""
import os, pty, re, subprocess, sys, tempfile
bad = 0; program = sys.argv[1:2] + ['-m', sys.argv[2]] + sys.argv[3:]
def check(name, ok, seen=''):
    global bad; bad += not ok; print(('ok     ' if ok else 'FAILED ') + name + ('' if ok else f': {str(seen)[-900:]}'), flush=True)
def run(args, given=''):
    r = subprocess.run(program + args, input=given, capture_output=True, text=True, timeout=600); return r.returncode, r.stdout, r.stderr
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
one, other = pty.openpty(); p = subprocess.Popen(program + few + ['--chat'], stdin=other, stdout=other, stderr=other, close_fds=True); os.close(other); seen = b''; sent = 0
try:
    while part := os.read(one, 65536):
        seen += part
        if sent < seen.count(b'\n> '): sent += 1; os.write(one, b'Say exactly: blue whale\n' if sent == 1 else b'\x04')
except OSError: pass
check('a conversation in a terminal', p.wait(60) == 0 and sent == 2 and re.search(rb'\x1b\[2m.*\x1b\[0m\s*[Bb]lue whale', seen, re.S), seen)
print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

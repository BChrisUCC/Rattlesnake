#!/usr/bin/env python3
"""measure_chats.py follow|details|room PROGRAM MODEL [OPTIONS]: loads the model as a server and measures with chats at temperature 0. OPTIONS go to the program.
follow   three chats, each with an answer and then three long questions: how fast those are answered (for RATTLE_KEEP=1).
details  80 facts hidden in a text of about TOKENS (90000) tokens, and how many are found again (for another form of the chat memory, or a drafter).
room     questions that make the model think for long, with few tokens for the whole answer: how many get an answer (for --answer-room).
The last line has the result."""
import glob, hashlib, http.client, json, os, random, re, statistics, subprocess, sys, threading, time
if len(sys.argv) < 4 or sys.argv[1] not in ('follow', 'details', 'room'): sys.exit(__doc__)
mode, program, model, more = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = 8104


def ask(messages, most):
    line = http.client.HTTPConnection('127.0.0.1', PORT, timeout=3600)
    line.request('POST', '/v1/chat/completions', json.dumps(dict(messages=messages, temperature=0, max_tokens=most)), {'Content-Type': 'application/json'})
    answer = line.getresponse()
    body = json.loads(answer.read())
    if answer.status != 200: raise RuntimeError(f'{answer.status}: {body}')
    return body['choices'][0], body['timings']


def user(text): return dict(role='user', content=text)


# The documents in one order. They change with the version, so only runs of the same checkout can be compared.
text = '\n'.join(open(path, encoding='utf-8').read() for path in sorted(glob.glob('docs/*.md')))


def follow():
    speeds, reads, all_text = [], [], ''
    for chat in range(3):
        said = [user(['Explain how a bicycle stays upright.', 'Write a short story about a lighthouse.', 'How does a compiler work? Give an overview.'][chat])]
        for turn in range(4):
            if turn:
                start = (chat * 3 + turn) * 9000
                said.append(user(f'Here is a part of a document:\n\n{text[start:start + 6000]}\n\nGo on with your last answer, and use one thing from this document.'))
            choice, times = ask(said, 500)
            words = choice['message'].get('content') or ''
            all_text += (choice['message'].get('reasoning_content') or '') + words
            said.append(dict(role='assistant', content=words or '(no answer)'))
            print(f'chat {chat} turn {turn}: read {times["prompt_n"]} at {times["prompt_per_second"]:.1f}/s, wrote {times["predicted_n"]} at {times["predicted_per_second"]:.1f}/s', flush=True)
            if turn: speeds.append(times['predicted_per_second']); reads.append(times['prompt_per_second'])
    return f'follow-ups: wrote {statistics.median(speeds):.1f}/s (from {min(speeds):.1f} to {max(speeds):.1f}), read {statistics.median(reads):.0f}/s, text {hashlib.sha256(all_text.encode()).hexdigest()[:8]}'


def details():
    drawn = random.Random(5)
    many = 80
    names = [f'{a} {b}' for a in 'amber cobalt crimson ivory jade maroon ochre teal violet silver'.split() for b in 'falcon harbor lantern meadow orchard pebble quarry ribbon'.split()]
    facts = {name: str(drawn.randrange(10000, 99999)) for name in names[:many]}
    # About 3.3 characters are a token in these documents.
    size = int(int(os.environ.get('TOKENS', '90000')) * 3.3)
    whole = (text * (size // len(text) + 1))[:size]
    step = size // many
    parts = [whole[at * step:(at + 1) * step] + f'\nThe code of the {name} is {code}.\n' for at, (name, code) in enumerate(facts.items())]
    said = 'Read this text. Codes are hidden in it.\n\n' + ''.join(parts)
    order = list(facts)
    drawn.shuffle(order)
    right, speeds, size, reading = 0, [], 0, 0
    for at in range(0, many, 8):
        own = order[at:at + 8]
        # The question comes last, so that the text is read once.
        choice, times = ask([user(said + '\n\nGive the codes of these, one on each line as `name: code`: ' + ', '.join(own))], 1500)
        answer = choice['message'].get('content') or ''
        good = sum(bool(re.search(re.escape(name) + r'\W{1,12}' + facts[name], answer, re.I)) for name in own)
        right += good
        speeds.append(times['predicted_per_second'])
        if times['prompt_n'] > size: size, reading = times['prompt_n'], times['prompt_per_second']
        print(f'{good} of {len(own)}, wrote {times["predicted_n"]} at {times["predicted_per_second"]:.1f}/s', flush=True)
    return f'details: {right} of {many} right in {size} tokens, read {reading:.0f}/s, wrote {statistics.median(speeds):.1f}/s'


def room():
    questions = ['How many squares of any size are on a 9 by 9 board without its four corner fields?', 'In how many ways can 8 people sit at a round table if two certain ones never sit side by side?',
                 'What is the sum of all primes between 100 and 200?', 'A 13-digit number has only the digits 1 and 2, and no two 2s are neighbours. How many such numbers are there?',
                 'How many zeros are at the end of 1234! written in base 12?', 'Which number from 1 to 1000 has the longest Collatz sequence, and how long is it?',
                 'Find all integers x and y with x^2 - 7y^2 = 2 and 0 < x < 1000.', 'Work out 987654321 * 123456789 by hand and check it.']
    answered = 0
    for question in questions:
        choice, times = ask([user(question)], 1024)
        words = (choice['message'].get('content') or '').strip()
        answered += bool(words)
        print(f'{"answer" if words else "NONE  "} {choice["finish_reason"]}, {times["predicted_n"]} tokens: {words[:100]!r}', flush=True)
    return f'room: {answered} of {len(questions)} questions got an answer'


log = []
server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), *more], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log[-20:]))
        time.sleep(.2)
    print(dict(follow=follow, details=details, room=room)[mode]())
finally:
    server.terminate()
    server.wait()

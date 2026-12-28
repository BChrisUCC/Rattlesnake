#!/usr/bin/env python3
"""check_score.py PROGRAM MODEL TOKENS FILE LABEL=OPTIONS...: how likely the model finds each token of a text, with several ways to compute it, such as
  "cards=--gpu 0" "processor=--backend cpu". The first one is what the others are compared with: the perplexity in all and past 8,192 tokens, and how often
the best token is the same. FILE is any text of enough length. Each way starts the server once."""
import http.client, json, math, os, signal, socket, subprocess, sys, time
program, model, count, path = sys.argv[1:5]; count = int(count); text = open(path, errors='replace').read(); base = None; bad = 0
def free():
    with socket.socket() as own: own.bind(('127.0.0.1', 0)); return own.getsockname()[1]
def ask(port, path, body):
    own = http.client.HTTPConnection('127.0.0.1', port, timeout=3000); own.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'}); r = own.getresponse(); data = r.read(); own.close()
    if r.status != 200: sys.exit(f'{path}: {r.status} {data[:400]}')
    return json.loads(data)
for way in sys.argv[5:]:
    label, options = way.split('=', 1); port = free(); log = open(f'logs/score-{label}.log', 'w')
    server = subprocess.Popen([program, '-m', model, '--serve', '--no-warmup', '--port', str(port), '--ctx-size', str((count // 128 + 3) * 128), *options.split()], stderr=log)
    try:
        while server.poll() is None:
            try: socket.create_connection(('127.0.0.1', port), 1).close(); probe = http.client.HTTPConnection('127.0.0.1', port, timeout=5); probe.request('GET', '/health'); probe.getresponse().read(); break
            except OSError: time.sleep(.2)
        else: sys.exit(f'{label}: the server ended, see logs/score-{label}.log')
        tokens = ask(port, '/tokenize', {'content': text[:count * 8]})['tokens'][:count]
        if len(tokens) < count: sys.exit(f'the text has only {len(tokens)} tokens')
        since = time.time(); own = ask(port, '/v1/completions', dict(prompt=tokens, max_tokens=1, temperature=0, prompt_logprobs=1)); took = time.time() - since
        rows = (own.get('prompt_logprobs') or own['choices'][0].get('prompt_logprobs'))[1:]; assert len(rows) == count - 1, len(rows)
        # Each row has the token itself, and the best one if that is another.
        likely = [row[str(token)]['logprob'] for row, token in zip(rows, tokens[1:])]; best = [max(row.items(), key=lambda one: one[1]['logprob'])[0] for row in rows]
        ppl = lambda values: math.exp(-sum(values) / len(values)) if values else float('nan')
        line = f'{label:<12}{count} tokens in {took:6.1f} s   perplexity {ppl(likely):.5f}   past 8,192: {ppl(likely[8191:]):.5f}'
        if base:
            all_, late = ppl(likely) / ppl(base[0]) - 1, ppl(likely[8191:]) / ppl(base[0][8191:]) - 1 if count > 8300 else 0; same = sum(a == b for a, b in zip(best, base[1])) / len(best)
            ok = abs(all_) < .01 and abs(late) < .01; bad += not ok; line += f'   {all_:+.4%} and {late:+.4%}, the same best token in {same:.2%}   {"ok" if ok else "FAILED: more than 1%"}'
        else: base = likely, best
        print(line, flush=True)
    finally: server.send_signal(signal.SIGTERM); server.wait(60)
sys.exit(bad > 0)

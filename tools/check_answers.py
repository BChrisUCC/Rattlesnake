#!/usr/bin/env python3
"""check_answers.py PROGRAM MODEL [OPTIONS]: starts the server and checks kept answers of the Responses form: going on from one, reading, deleting and
cancelling it, answers in the background, streams that are read again, and that memory has a limit."""
import http.client, json, subprocess, sys, threading, time
PORT = 8101; bad = 0; log = []; begun = time.time()
def check(name, ok, seen=''):
    global bad; bad += not ok; print(f'{"ok    " if ok else "FAILED"} {name}' + ('' if ok else f': {str(seen)[:900]}'), flush=True)
def ask(path, body=None, method=None):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=90); c.request(method or ('GET' if body is None else 'POST'), path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse()
    return r.status, json.loads(r.read())
def events(path, body=None, most=None):
    "The events of a stream, or the first so many, after which the connection is closed."
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=90); c.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse(); out = []
    if r.status != 200: return r.status, json.loads(r.read())
    for line in r:
        if line.startswith(b'data: '): out.append(json.loads(line[6:]))
        if most and len(out) >= most: break
    c.close(); return 200, out
def text(answer): return ''.join(p['text'] for i in answer['output'] if i['type'] == 'message' for p in i['content'])
def wait(id, *states):
    for _ in range(600):
        s, a = ask('/v1/responses/' + id)
        if s != 200 or a['status'] in states: return a
        time.sleep(.1)
    return a
brief = dict(temperature=0, thinking_token_budget=20, max_output_tokens=150)
def new(input, **more): return ask('/v1/responses', dict(dict(brief, input=input), **more))
server = subprocess.Popen(sys.argv[1:2] + ['-m', sys.argv[2], '--serve', '--port', str(PORT), '--keep-answers', '1'] + sys.argv[3:], stderr=subprocess.PIPE, text=True)
threading.Thread(target=lambda: log.extend(iter(server.stderr.readline, '')), daemon=True).start()
try:
    while not any('listening' in line for line in log):
        if server.poll() is not None: sys.exit('the server ended:\n' + ''.join(log))
        time.sleep(.2)
    first = 'My cat is called Zorro and my dog is called Bruno. Just say OK.'; asked = 'What is my dog called? One word.'
    s, a = new(first); check('an answer is kept', s == 200 and a['store'] is True and ask('/v1/responses/' + a['id']) == (200, a), a)
    s, b = new(asked, previous_response_id=a['id']); check(f'the next one knows it: {text(b)!r}', s == 200 and 'Bruno' in text(b) and b['previous_response_id'] == a['id'], b)
    s, c = new([dict(role='user', content=first)] + a['output'] + [dict(role='user', content=asked)]); check('and reads the same as with the whole conversation sent', c['usage']['input_tokens'] == b['usage']['input_tokens'] and text(c) == text(b), (b, c))
    s, n = ask('/v1/responses/input_tokens', dict(input=asked, previous_response_id=a['id'])); check('counting knows it too', n['input_tokens'] == b['usage']['input_tokens'], n)
    s, d = new('And the cat? One word.', previous_response_id=b['id']); check(f'a third one: {text(d)!r}', 'Zorro' in text(d), d)
    s, e = new('Which animal has the name that I asked for? One word.', previous_response_id=b['id'], instructions='Begin every answer with the word ZEBRA.', thinking_token_budget=300, max_output_tokens=400); check(f'two go on from the same one, with other instructions: {text(e)!r}', s == 200 and 'dog' in text(e).lower() and 'ZEBRA' in text(e), e)
    s, l = ask(f'/v1/responses/{d["id"]}/input_items?order=asc'); users = [i for i in l['data'] if i.get('role') == 'user']; check('the input items', s == 200 and len(users) == 3 and all(i.get('id') and i.get('type') for i in l['data']) and l['first_id'] == l['data'][0]['id'] and not l['has_more'], l)
    s, m = ask(f'/v1/responses/{d["id"]}/input_items?limit=2'); s, k = ask(f'/v1/responses/{d["id"]}/input_items?limit=100&after={m["last_id"]}'); check('in pages, the newest first', m['has_more'] and (m['data'] + k['data'])[::-1] == l['data'], (m, k))
    check('deleting', ask('/v1/responses/' + a['id'], method='DELETE') == (200, dict(id=a['id'], object='response', deleted=True)) and ask('/v1/responses/' + a['id'])[0] == 404 and ask('/v1/responses/' + a['id'], method='DELETE')[0] == 404)
    s, x = new('And the dog? One word.', previous_response_id=d['id']); check('those that went on from it still know all', s == 200 and 'Bruno' in text(x), x)
    s, x = new('Hi', store=False); check('store: false', s == 200 and x['store'] is False and ask('/v1/responses/' + x['id'])[0] == 404, x)
    s, got = events('/v1/responses', dict(brief, input='Say hello.', stream=True)); w = got[-1]['response']; check('a stream is kept too', w['status'] == 'completed' and ask('/v1/responses/' + w['id']) == (200, w), got[-1])
    for what, r in dict(previous=new('Hi', previous_response_id='resp_none'), background=new('Hi', background=True, store=False), wrong=new('Hi', store='yes'), conversation=new('Hi', conversation='c')).items(): check('refuses ' + what, r[0] == 400 and 'error' in r[1], r)
    check('no address for this', ask('/v1/responses/x/other')[0] == 404 and ask(f'/v1/responses/{b["id"]}', {}, 'POST')[0] == 405 and ask(f'/v1/responses/{b["id"]}/cancel', {})[0] == 400 and ask(f'/v1/responses/{b["id"]}?stream=true')[0] == 400 and ask(f'/v1/responses/{b["id"]}/input_items?limit=0')[0] == 400)
    # In the background.
    line = 'Count from one to fifteen in words.'; s, want = new(line); t = time.time(); s, a = new(line, background=True); quick = time.time() - t; state = a['status']; a = wait(a['id'], 'completed', 'failed')
    check(f'in the background, told after {quick:.2f} s', s == 200 and quick < .5 and state == 'queued' and a['status'] == 'completed' and a['background'] is True and text(a) == text(want), (state, a, want))
    s, b = new('What was the last number? One word.', previous_response_id=a['id']); check('and one goes on from it', s == 200 and 'fifteen' in text(b).lower(), b)
    s, part = events('/v1/responses', dict(brief, input=line, background=True, stream=True), 12); id = part[0]['response']['id']; s, rest = events(f'/v1/responses/{id}?stream=true&starting_after=11'); s, whole = events(f'/v1/responses/{id}?stream=true')
    check('a broken stream goes on where it was', len(part) == 12 and part + rest == whole and [e['sequence_number'] for e in whole] == list(range(len(whole))) and whole[-1]['type'] == 'response.completed' and text(whole[-1]['response']) == text(want) and ask('/v1/responses/' + id)[1] == whole[-1]['response'], (part[-1], rest[:1], whole[-1]))
    long = dict(input='Write a very long story about a lighthouse.', max_output_tokens=4000, temperature=0)
    s, a = ask('/v1/responses', dict(long, background=True)); wait(a['id'], 'in_progress'); time.sleep(1); t = time.time(); s, b = ask(f'/v1/responses/{a["id"]}/cancel', method='POST')
    check(f'cancelling took {time.time() - t:.2f} s', s == 200 and b['status'] == 'cancelled' and time.time() - t < 2 and b['output'] and ask('/v1/responses/' + a['id'])[1] == b, b)
    t = time.time(); s, x = new('Say hi.'); check(f'the model is free again after {time.time() - t:.2f} s', s == 200 and time.time() - t < 10, x)
    many = [ask('/v1/responses', dict(long, background=True)) for _ in range(18)]; made = [a['id'] for s, a in many if s == 200]; check('no more than 16 at once', [s for s, _ in many] == [200] * 16 + [503] * 2, [s for s, _ in many])
    for id in reversed(made): ask(f'/v1/responses/{id}/cancel', method='POST')
    check('all of them end', all(ask('/v1/responses/' + id)[1]['status'] == 'cancelled' for id in made) and ask('/slots')[1][0]['requests'] == [])
    # One MiB in all. Each of these takes about 150 KB, for what it repeats of its request.
    ids = []
    for k in range(12): s, a = new('Hi', max_output_tokens=1, metadata=dict(note='x' * 150000)); ids.append((s, a.get('id')))
    there = [ask('/v1/responses/' + i)[0] == 200 for _, i in ids]; check(f'the oldest go: {sum(there)} of 12 are left', there == sorted(there) and 3 <= sum(there) <= 7, (ids, there))
finally:
    server.terminate(); server.wait()
print(f'{time.time() - begun:.0f} s in all'); print('all ok' if not bad else f'{bad} FAILED'); sys.exit(bad > 0)

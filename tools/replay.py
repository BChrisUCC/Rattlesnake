#!/usr/bin/env python3
"""replay.py LOGFILE [--server ADDRESS] [--at-pace] [--limit N]: sends the requests of a --log-prompts file again, and compares times, tokens and
text with what the log has. ADDRESS is 127.0.0.1:8080 unless given, and a key comes from RATTLENODE_API_KEY. Requests go one after another in the
order in which they came, or with --at-pace at the times at which they came. All are asked as streams, so that the first token can be timed."""
import http.client, json, math, os, re, sys, threading, time


def post(address, path, body, timeout=3600):
    line = http.client.HTTPConnection(address, timeout=timeout)
    heads = {'Content-Type': 'application/json'}
    if os.environ.get('RATTLENODE_API_KEY'): heads['Authorization'] = 'Bearer ' + os.environ['RATTLENODE_API_KEY']
    line.request('POST', path, json.dumps(body), heads)
    return line, line.getresponse()


def listed(own): return own if isinstance(own, list) else [own]


def send(address, old):
    """One request again. A dict with what came: status, ttft (s), speed (tokens/s), prompt, known, written, texts, ids."""
    path, body = old['request']['path'], dict(old['request']['body'])
    body['stream'] = True
    counts_ids = path in ('/v1/chat/completions', '/v1/completions')
    if counts_ids: body.update(return_token_ids=True, stream_options=dict(body.get('stream_options') or {}, include_usage=True))
    # One that its client left is left again, after as many tokens.
    leaves = old['answer_tokens'] if 'left' in listed(old['end']) else None
    new = dict(status=0, ttft=None, speed=None, prompt=None, known=None, written=0, parts={}, ids={}, error=None)
    begun = time.monotonic(); first = last = None; deltas = 0; timings = {}
    try:
        line, answer = post(address, path, body); new['status'] = answer.status
        if answer.status != 200:
            new['error'] = answer.read().decode('utf-8', 'replace')[:300]; return new
        for raw in answer:
            raw = raw.decode('utf-8', 'replace').strip()
            raw = raw[6:] if raw.startswith('data: ') else raw
            if not raw.startswith('{'): continue
            event = json.loads(raw); parts = []; usage = event.get('usage') or {}
            if event.get('error'): new['error'] = json.dumps(event['error'])[:300]
            timings = event.get('timings') or timings
            for choice in event.get('choices') or []:
                number = choice.get('index', 0); delta = choice.get('delta') or {}
                new['ids'].setdefault(number, []).extend(choice.get('token_ids') or [])
                parts += [((number, name), delta[name]) for name in ('reasoning_content', 'content') if delta.get(name)]
                if choice.get('text'): parts.append(((number, 'text'), choice['text']))
                if delta.get('tool_calls'): parts.append(((number, 'call'), ''))
            kind = event.get('type', '')
            if kind == 'content_block_delta':
                delta = event['delta']; parts += [((event['index'], name), delta[name]) for name in ('thinking', 'text') if delta.get(name)]
                if delta.get('partial_json'): parts.append(((event['index'], 'call'), ''))
            elif kind.endswith('.delta') and isinstance(event.get('delta'), str):
                parts.append(((event.get('output_index', 0), 'call' if 'arguments' in kind else kind), '' if 'arguments' in kind else event['delta']))
            elif kind == 'message_start': usage = event['message']['usage']
            elif kind.startswith('response.'): usage = (event.get('response') or {}).get('usage') or {}
            message = event.get('message') if isinstance(event.get('message'), dict) else {}
            if path.startswith('/api/'):
                parts += [((0, name), own) for name, own in (('thinking', message.get('thinking') or event.get('thinking')), ('content', message.get('content') or event.get('response'))) if own]
                if message.get('tool_calls'): parts.append(((0, 'call'), ''))
                if event.get('done'): new['prompt'], new['written'] = event.get('prompt_eval_count'), event.get('eval_count') or new['written']
            if 'prompt_tokens' in usage:
                new['prompt'], new['written'], new['known'] = usage['prompt_tokens'], usage['completion_tokens'], (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            elif 'input_tokens' in usage:
                new['known'] = usage.get('cache_read_input_tokens', (usage.get('input_tokens_details') or {}).get('cached_tokens'))
                new['prompt'] = usage['input_tokens'] + usage.get('cache_read_input_tokens', 0)
                new['written'] = usage.get('output_tokens') or new['written']
            elif usage.get('output_tokens'): new['written'] = usage['output_tokens']
            if parts:
                last = time.monotonic(); first = first or last; deltas += 1
                for key, own in parts: new['parts'][key] = new['parts'].get(key, '') + own
            if leaves is not None and (sum(map(len, new['ids'].values())) if counts_ids else deltas) >= leaves: break
        line.close()
    except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
        new['error'] = repr(error)
    new['written'] = new['written'] or sum(map(len, new['ids'].values())) or deltas
    if first:
        new['ttft'] = first - begun
        new['speed'] = timings.get('predicted_per_second') or (new['written'] / (last - first) if last > first else None)
    return new


def same_text(address, old, new):
    """'same', 'differs', or why it can't be told."""
    answers = listed(old['answer']); left = 'left' in listed(old['end'])
    if new['ids'] and any(new['ids'].values()):
        texts = []
        for number in sorted(new['ids']):
            line, answer = post(address, '/detokenize', dict(tokens=new['ids'][number]), 60)
            if answer.status != 200: return f'not compared (/detokenize: HTTP {answer.status})'
            texts.append(json.loads(answer.read())['content']); line.close()
        same = len(texts) == len(answers) and all(n.startswith(o) if left else n == o for n, o in zip(texts, answers))
        return 'same' if same else 'differs'
    # Without token numbers there is only the answer as the client gets it, so its texts are looked for in the raw answer of the log.
    texts = [own.strip() for own in new['parts'].values() if own.strip()]
    if not texts: return 'not compared (no text, only calls)'
    same = all(any(text in answer for answer in answers) for text in texts) and (left or new['written'] == old['answer_tokens'])
    return 'same' if same else 'differs'


def fixed(body):
    """Whether the same text is to be expected."""
    options = body.get('options') or {}
    return any(own.get('temperature') == 0 or own.get('seed') is not None for own in (body, options))


def percentile(values, share):
    values = sorted(values)
    return values[max(0, math.ceil(share * len(values)) - 1)] if values else None


def shown(value, digits=0): return '-' if value is None else f'{value:.{digits}f}'


def main(argv):
    address, at_pace, limit, files = '127.0.0.1:8080', False, None, []
    k = 0
    while k < len(argv):
        if argv[k] == '--server' and k + 1 < len(argv): address = argv[k + 1]; k += 2
        elif argv[k] == '--limit' and k + 1 < len(argv) and argv[k + 1].isdigit(): limit = int(argv[k + 1]); k += 2
        elif argv[k] == '--at-pace': at_pace = True; k += 1
        elif argv[k].startswith('-'): sys.exit(__doc__)
        else: files.append(argv[k]); k += 1
    if len(files) != 1: sys.exit(__doc__)
    address = re.sub(r'^http://', '', address).rstrip('/').removesuffix('/v1')
    requests, skipped = [], 0
    with open(files[0], encoding='utf-8', errors='replace') as log:
        for text in log:
            try:
                own = json.loads(text); own['request']['body'].get; own['came'] + 0; requests.append(own)
            except (ValueError, KeyError, TypeError, AttributeError): skipped += 1
    if skipped: print(f'{skipped} lines have no request to send again (written by an older version, or broken)')
    requests.sort(key=lambda own: own['came']); requests = requests[:limit]
    if not requests: sys.exit('nothing to send')
    times = dict(old=[], new=[]); speeds = dict(old=[], new=[]); tally = dict(same=0, differs=0, expected=0, failed=0); told = threading.Lock()

    def one(number, old):
        new = send(address, old)
        old_first = (old['reading_ms'] + (old['waited_ms'] if at_pace else 0)) / 1000
        old_speed = old['answer_tokens'] / (old['writing_ms'] / 1000) if old['writing_ms'] > 0 and old['answer_tokens'] else None
        head = f'{number:3} {old["request"]["path"]}'
        if new['error'] or new['status'] != 200:
            with told: tally['failed'] += 1; print(f'{head}: FAILED, HTTP {new["status"]}: {new["error"]}', flush=True)
            return
        try: verdict = same_text(address, old, new)
        except (OSError, ValueError, KeyError, http.client.HTTPException) as error: verdict = f'not compared ({error!r})'
        with told:
            if new['ttft'] is not None: times['old'].append(old_first * 1000); times['new'].append(new['ttft'] * 1000)
            if old_speed and new['speed']: speeds['old'].append(old_speed); speeds['new'].append(new['speed'])
            if verdict in ('same', 'differs'):
                tally[verdict] += 1; tally['expected'] += verdict == 'differs' and fixed(old['request']['body'])
            print(f'{head}: first token {old_first * 1000:.0f} -> {shown(None if new["ttft"] is None else new["ttft"] * 1000)} ms, '
                  f'{shown(old_speed, 1)} -> {shown(new["speed"], 1)} tokens/s, prompt {old["prompt_tokens"]} ({old["known_tokens"]} known) -> {shown(new["prompt"])} ({shown(new["known"])}), '
                  f'written {old["answer_tokens"]} -> {new["written"]}, text {verdict}' + ('' if fixed(old['request']['body']) else ' (may differ: no temperature 0 or seed)'), flush=True)

    begun = time.monotonic(); threads = []
    for number, old in enumerate(requests, 1):
        if at_pace:
            time.sleep(max(0, old['came'] - requests[0]['came'] - (time.monotonic() - begun)))
            threads.append(threading.Thread(target=one, args=(number, old), daemon=True)); threads[-1].start()
        else:
            one(number, old)
    for thread in threads: thread.join()
    print(f'\n{len(requests)} requests, {tally["failed"]} failed, text same {tally["same"]}, differs {tally["differs"]} ({tally["expected"]} of them with temperature 0 or a seed)')
    print(f'first token is the time of reading in the log{" plus waiting" if at_pace else ""}, and now what this client measured')
    for name, own, digits in (('time to first token, ms', times, 0), ('tokens/s written', speeds, 1)):
        print(f'{name}: median {shown(percentile(own["old"], .5), digits)} -> {shown(percentile(own["new"], .5), digits)}, '
              f'90th percentile {shown(percentile(own["old"], .9), digits)} -> {shown(percentile(own["new"], .9), digits)} ({len(own["old"])} requests)')
    sys.exit(tally['failed'] > 0)


if __name__ == '__main__': main(sys.argv[1:])

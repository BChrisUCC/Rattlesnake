#!/usr/bin/env python3
"""Checks /v1/embeddings and /v1/rerank of a whole server, also while the large model writes.
Usage: tools/capped.sh 45G python3 tools/check_beside.py PROGRAM MODEL EMBEDDING_MODEL RERANKER"""
import base64, json, struct, subprocess, sys, threading, time, urllib.request
PORT = 8109
def ask(path, body, timeout=200):
    request = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', json.dumps(body).encode(), {'content-type': 'application/json'})
    return json.load(urllib.request.urlopen(request, timeout=timeout))
def main():
    program, model, embeds, ranks = sys.argv[1:]; failed = 0
    def check(name, good, shown=''):
        nonlocal failed
        failed += not good; print('ok: ' if good else 'BAD:', name, shown, flush=True)
    log = open('logs/beside.log', 'w')
    server = subprocess.Popen([program, '-m', model, '--serve', '--port', str(PORT), '--ctx-size', '8192', '--embeddings', embeds, '--rerank', ranks], stdout=log, stderr=log)
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2); break
            except OSError: time.sleep(.2)
            if server.poll() is not None: sys.exit('the server ended, see logs/beside.log')
        texts = ['Cats sleep most of the day.', 'A kitten naps for hours.', 'The stock market fell sharply on Monday.']
        first = ask('/v1/embeddings', {'model': 'x', 'input': texts}); vectors = [own['embedding'] for own in first['data']]
        dot = lambda a, b: sum(x * y for x, y in zip(a, b))
        check('texts of one meaning are nearer', dot(vectors[0], vectors[1]) > dot(vectors[0], vectors[2]) + 0.2, f'{dot(vectors[0], vectors[1]):.3f} {dot(vectors[0], vectors[2]):.3f}')
        packed = ask('/v1/embeddings', {'input': texts[0], 'dimensions': 256, 'encoding_format': 'base64'})['data'][0]['embedding']
        short = struct.unpack('<256f', base64.b64decode(packed)); size = dot(vectors[0][:256], vectors[0][:256]) ** .5
        check('256 numbers in base64', max(abs(a - b / size) for a, b in zip(short, vectors[0])) < 1e-5)
        question = {'query': 'How do plants make sugar?', 'documents': ['Paris is in France.', 'Photosynthesis turns light, water and carbon dioxide into sugar.', 'Sugar is sold in shops.']}
        results = ask('/v1/rerank', question)['results']
        check('the right document is first', results[0]['index'] == 1 and results[0]['relevance_score'] > 0.5, str([(own['index'], round(own['relevance_score'], 4)) for own in results]))
        body = {'prompt': 'Count from one to two hundred in words: one, two, three,', 'max_tokens': 200, 'temperature': 0}
        ask('/v1/completions', body)
        start = time.time(); alone = ask('/v1/completions', body)['choices'][0]['text']; alone_took = time.time() - start
        written = {}
        def write(): start = time.time(); written['text'] = ask('/v1/completions', body)['choices'][0]['text']; written['took'] = time.time() - start
        thread = threading.Thread(target=write); thread.start(); count = 0; good = True
        while thread.is_alive():
            again = ask('/v1/embeddings', {'input': texts}); count += 1
            good &= max(abs(x - y) for a, b in zip(vectors, again['data']) for x, y in zip(a, b['embedding'])) < 1e-6
        thread.join()
        check('the same vectors while the model writes', good and count > 0, f'{count} requests')
        check('the same text beside them', written['text'] == alone, f'{alone_took:.2f} s alone, {written["took"]:.2f} s beside them')
        long = ask('/v1/embeddings', {'input': [' '.join(['word'] * 3000)] * 2})
        check('long texts', long['usage']['prompt_tokens'] > 6000)
    finally:
        server.terminate(); server.wait()
    sys.exit(1 if failed else 0)
if __name__ == '__main__': main()

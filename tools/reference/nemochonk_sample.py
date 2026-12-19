#!/usr/bin/env python3
"""The same as qwen4_sample.py for NemoChonk, whose tokenizer comes from its model file.
Usage: nemochonk_sample.py MODEL_SHARD PROMPTS_JSON WRITTEN OUT.json TEXT_FILE*5"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tekken
shard, prompts, written, out, *texts = sys.argv[1:]
t = tekken.load(shard); lines = open(written).read().split('\n')[:-1]; prompts = json.load(open(prompts)); assert len(lines) == len(prompts)
rows = [{'name': p['name'], 'ids': p['ids'] + [int(x) for x in line.split()], 'prompt': len(p['ids'])} for p, line in zip(prompts, lines)]
for path in texts:
    ids = t.encode_ordinary(open(path).read())[500:2500]; assert len(ids) == 2000, path
    rows.append({'name': 'sample ' + path.split('/')[-1], 'ids': ids})
json.dump(rows, open(out, 'w')); print(len(rows), 'texts,', sum(len(r['ids']) for r in rows), 'tokens')

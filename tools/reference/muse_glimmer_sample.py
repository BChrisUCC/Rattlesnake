#!/usr/bin/env python3
"""The same as nemochonk_sample.py for Muse Glimmer: the golden prompts with what our engine wrote, and 2,000 tokens of each text file.
Usage: muse_glimmer_sample.py MODEL PROMPTS_JSON WRITTEN OUT.json TEXT_FILE*5"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import inkling2
model, prompts, written, out, *texts = sys.argv[1:]
t = inkling2.load(model); lines = open(written).read().split('\n')[:-1]; prompts = json.load(open(prompts)); assert len(lines) == len(prompts)
rows = [{'name': p['name'], 'ids': p['ids'] + [int(x) for x in line.split()], 'prompt': len(p['ids'])} for p, line in zip(prompts, lines)]
for path in texts:
    ids = t.encode_ordinary(open(path).read())[500:2500]; assert len(ids) == 2000, path
    rows.append({'name': 'sample ' + path.split('/')[-1], 'ids': ids})
json.dump(rows, open(out, 'w')); print(len(rows), 'texts,', sum(len(r['ids']) for r in rows), 'tokens')

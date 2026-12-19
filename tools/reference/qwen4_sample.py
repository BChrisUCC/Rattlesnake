#!/usr/bin/env python3
"""Writes the inputs of the second reference run: each golden prompt with the 32 tokens that our engine wrote after it, and
the fixed sample of 10,000 tokens for the perplexity, as 5 texts of 2,000.
Usage: qwen4_sample.py TOKENIZER_JSON PROMPTS_JSON WRITTEN OUT.json TEXT_FILE*5   (WRITTEN: output of `pass write`)"""
import json, sys
from tokenizers import Tokenizer
tok, prompts, written, out, *texts = sys.argv[1:]
t = Tokenizer.from_file(tok); t.encode_special_tokens = True
lines = open(written).read().split('\n')[:-1]; prompts = json.load(open(prompts)); assert len(lines) == len(prompts)
rows = []
for p, line in zip(prompts, lines):
    new = [int(x) for x in line.split('\t')[0].split()]; rows.append({'name': p['name'], 'ids': p['ids'] + new, 'prompt': len(p['ids'])})
for path in texts:
    ids = t.encode(open(path).read(), add_special_tokens=False).ids[500:2500]; assert len(ids) == 2000, path
    rows.append({'name': 'sample ' + path.split('/')[-1], 'ids': ids})
json.dump(rows, open(out, 'w')); print(len(rows), 'texts,', sum(len(r['ids']) for r in rows), 'tokens')

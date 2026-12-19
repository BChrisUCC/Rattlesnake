#!/usr/bin/env python3
"""How many texts of a run of tests/cards:write equal the checked ones. Usage: check_written.py WRITTEN TEXTS_JSON"""
import json, sys
a = [line.split() for line in open(sys.argv[1])]
b = [[str(i) for i in t['ids'][t['prompt']:]] for t in json.load(open(sys.argv[2])) if 'prompt' in t]
same = sum(x == y for x, y in zip(a, b)); print(f"{'ok' if same == len(b) else 'FAILED'}: {same} of {len(b)} texts are the same"); sys.exit(same != len(b))

#!/usr/bin/env python3
"""settings.py qwen4|nemochonk|muse 'OPTIONS' 'OPTIONS' ...: compares settings. Each group of options is added to those of the model's run script, such as
'--batch-size 2048 --threads 12', and '' is the script as it is. The model is loaded once for each by tools/speed.sh and reads the texts of tools/report.sh
(300, 2,048 and 8,000 tokens, twice each after one that isn't counted), so run that first. Prints the better of the two speeds of reading and writing.
TOKENS (128) are written after each. BIN= is another build. Options before the first group: --draft-model FILE for all."""
import os, re, subprocess, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
name, groups = sys.argv[1], sys.argv[2:]
SCRIPTS = dict(qwen4='run-qwen4.sh', nemochonk='run-nemochonk.sh', muse='run-muse-glimmer.sh')
text = open(SCRIPTS[name]).read()
def own(word, other):
    found = re.search(rf'^{word}=(?:\$\{{{word}:-)?([\w.]+)\}}?$', text, re.M)
    return found[1] if found else other
base = ['--ctx-size', own('CONTEXT_DEFAULT', ''), '--batch-size', own('BATCH_DEFAULT', '1024'), '--threads', own('THREADS', '8'), '--draft', own('DRAFT_DEFAULT', 'none'), '--draft-k', own('DRAFT_K_DEFAULT', '4')]
lines = {len(line.split()): line.strip() for line in open(f'logs/report/ids/{name}_ids')}
sizes = sorted(lines); ids = f'logs/report/ids/{name}_settings'
with open(ids, 'w') as out: out.write('\n'.join([lines[sizes[0]]] + [lines[size] for size in sizes for _ in range(2)]) + '\n')
print('read and written tokens a second after ' + ', '.join(map(str, sizes)) + ' tokens; the texts that were written are compared with the first group\'s', flush=True)
first = None
for number, group in enumerate(groups):
    options = dict(zip(base[::2], base[1::2])); more = group.split(); options.update(zip(more[::2], more[1::2]))
    label = f'settings-{number}'
    ran = subprocess.run(['tools/speed.sh', name, label, *[word for pair in options.items() for word in pair]], env=dict(os.environ, IDS=ids, TOKENS=os.environ.get('TOKENS', '128')), capture_output=True, text=True)
    told = open(f'logs/speed/{name}-{label}.err').read(); wrote = open(f'logs/speed/{name}-{label}.out').read()
    found = [tuple(map(float, own)) for own in re.findall(r'^read \d+ tokens at ([\d.]+)/s, \d+ more were known, first token after [\d.]+ s, wrote \d+ at ([\d.]+)/s', told, re.M)][1:]
    if ran.returncode or len(found) != 2 * len(sizes): print(f'{group or "as the script":44} FAILED: {ran.stdout[-300:]} {told[-400:]}', flush=True); continue
    first = first or wrote
    best = [tuple(max(pair) for pair in zip(*found[2 * k:2 * k + 2])) for k in range(len(sizes))]
    print(f'{group or "as the script":44} ' + '   '.join(f'{read:6.1f} {written:5.1f}' for read, written in best) + ('' if wrote == first else '   another text'), flush=True)

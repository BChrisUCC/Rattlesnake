#!/usr/bin/env python3
"""Checks the planner's numbers against sums made here from the files' headers, at many limits.
Usage: check_plan.py PLAN_PROGRAM NAME=SHARD,SHARD..."""
import os, re, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe'))
from gguf_inventory import read
MIB, up = 1 << 20, lambda b: -(-b // 256) * 256
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 23: (256, 136), 30: (1, 2), 39: (32, 17)}
bad = runs = 0
def check(ok, *what):
    global bad
    if not ok: bad += 1; print('FAILED:', *what)
for model in sys.argv[2:]:
    name, shards = model.split('='); shards = shards.split(','); kv, tensors = {}, []
    for path in shards:
        _, own, ts, *_ = read(path); kv.update(own); tensors += ts
    arch = kv['general.architecture']; get = lambda k, d=0: kv.get(f'{arch}.{k}', d); at = lambda v, b: v[b] if isinstance(v, list) else v
    main = get('block_count') - get('nextn_predict_layers')
    dense, experts, conv = [0] * main, [0] * main, {}; embed = output = table = skipped = 0
    for t in tensors:
        shape, kind = t[1], t[2]; size = 1
        for d in shape: size *= d
        size = size // TYPES[kind][0] * TYPES[kind][1]; m = re.match(r'blk\.(\d+)\.(.*)', t[0])
        if m and int(m[1]) >= main: skipped += size
        elif m and '_exps.' in t[0]: experts[int(m[1])] += size
        elif m:
            dense[int(m[1])] += size
            if m[2] == 'ssm_conv1d.weight': conv[int(m[1])] = (shape[0] - 1) * shape[1] * 4
        elif t[0].startswith('per_layer_token_embd'): table += size
        elif t[0].startswith('token_embd'): embed += size
        else: output += size
    count = get('expert_count')
    def state(b, context):
        if b in conv: return get('ssm.inner_size') * get('ssm.state_size') * 4 + conv[b]
        group = max(1, at(get('attention.compress_ratios', 1), b))
        return context * at(get('attention.head_count_kv'), b) * (get('attention.key_length') + get('attention.value_length')) * 4 + -(-context // group) * get('attention.indexer.key_length') * 4
    for context in (4096, 32768, 262144):
        for ram in (200, 2000, 12000, 20000, 33000, 47 * 1024, 60000):
            for gpus in ((7699, 11929), (7699, 0), (500, 11929), (30000, 60000)):
                for where in ('notable', 'table'):
                    out = subprocess.run([sys.argv[1], *map(str, (context, ram, *gpus, 512)), where, *shards], capture_output=True, text=True, check=True).stdout
                    runs += 1; what = (name, context, ram, gpus, where)
                    if out.startswith('refused'):
                        missing = int(re.search(r'missing: (\d+)', out)[1])
                        if 'RamTooSmall' in out: check(embed > ram * MIB and missing == embed - ram * MIB, 'refused for no reason', *what)
                        else:  # no split of the blocks fits
                            fits = False; lacks = []; cards = [g * MIB - 512 * MIB for g in gpus if g]
                            for k in range(main + 1) if len(cards) == 2 else [main]:
                                need = [sum(up(dense[b]) + up(state(b, context)) for b in r) for r in (range(k), range(k, main))]
                                need[0 if k == main else 1] += up(output); fits |= all(n <= c for n, c in zip(need, cards)); lacks.append(sum(max(0, n - c) for n, c in zip(need, cards)))
                            check(not fits, 'refused for no reason', *what); check(missing == min(lacks), 'another number of missing bytes', missing, min(lacks), *what)
                        continue
                    rows = {l.split()[0]: l.split()[1:] for l in out.split('\n') if l}; split = int(rows['split'][0]); slots = list(map(int, rows['slots']))
                    cached = sum(slots[b] * (experts[b] // count) for b in range(main)); left = sum(experts) - cached
                    for g in range(sum(x > 0 for x in gpus)):
                        own = [b for b in range(main) if (b >= split) == bool(g)]; d, s, e, scratch, total, free = map(int, rows[f'GPU{g}'])
                        check(d == sum(up(dense[b]) for b in own) + (up(output) if own and own[-1] == main - 1 else 0), 'dense', *what)
                        check(s == sum(up(state(b, context)) for b in own), 'state', *what)
                        check(e == sum(slots[b] * up(experts[b] // count) for b in own), 'experts', *what)
                        check(total == d + s + e + scratch <= free, 'over the GPU\'s memory', *what)
                    used, cap = map(int, rows['RAM']); pool = out.split('pool ')[1].split('\n')[0]; disk = int(rows['Disk'][0])
                    own = sum(experts[b] for b in range(main) if slots[b] < count)
                    held = own if pool == 'All' else left - (int(pool[5:-1]) if pool.startswith('Part') else 0)
                    in_ram = used - embed - held; check(in_ram in (0, table) and used <= cap == ram * MIB, 'RAM', used, held, *what)
                    check(disk == (0 if in_ram else table) + (int(pool[5:-1]) if pool.startswith('Part') else 0), 'disk', *what)
                    check(pool == 'All' or embed + own > cap, 'the pool would fit', *what)
                    check(int(rows['skipped'][0]) == skipped, 'skipped', *what)
print(f'{runs} plans, {bad} failed checks'); sys.exit(bool(bad))

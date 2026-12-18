#!/usr/bin/env python3
"""Header-only GGUF v3 inventory, written from the format spec. No dependencies, reads no tensor data.
Usage: gguf_inventory.py SHARD... > out.md   (add --json FILE for the raw tensor list)"""
import collections, json, math, re, struct, sys
FMT = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def read(path):
    f = open(path, 'rb')
    u = lambda c: struct.unpack('<'+c, f.read(struct.calcsize(c)))[0]
    s = lambda: f.read(u('Q')).decode('utf-8', 'replace')
    def val(t):
        if t == 8: return s()
        if t == 9:
            et, n = u('I'), u('Q'); return [val(et) for _ in range(n)]
        return u(FMT[t])
    assert f.read(4) == b'GGUF', 'bad magic'
    ver, nt, nkv = u('I'), u('Q'), u('Q')
    kv = {}
    for _ in range(nkv):
        k = s(); kv[k] = val(u('I'))
    ts = []
    for _ in range(nt):
        n = s(); d = [u('Q') for _ in range(u('I'))]; ts.append([n, d, u('I'), u('Q')])
    al = kv.get('general.alignment', 32); base = (f.tell()+al-1)//al*al
    f.seek(0, 2); return ver, kv, ts, base, al, f.tell()
def main():
    args = sys.argv[1:]; out = None
    if '--json' in args: i = args.index('--json'); out = args[i+1]; del args[i:i+2]
    allt = []; print('# GGUF inventory\n')
    for p in args:
        ver, kv, ts, base, al, size = read(p)
        # size of each tensor = gap to the next offset (includes padding), so it needs no type table
        order = sorted(ts, key=lambda t: t[3])
        for a, b in zip(order, order[1:]+[[0,0,0,size-base]]): a.append(b[3]-a[3])
        print(f'## {p.split("/")[-1]}\nversion {ver}, {len(kv)} keys, {len(ts)} tensors, alignment {al}, data at {base}, file {size}\n')
        for k, v in kv.items():
            if isinstance(v, list): v = f'[{len(v)}] ' + (str(v) if len(v) <= 64 else str(v[:8])+' ...')
            elif isinstance(v, str) and len(v) > 400: v = repr(v[:400])+f' ... ({len(v)} chars)'
            print(f'- `{k}` = {v}')
        print(); allt += ts
    g = collections.OrderedDict()
    for n, d, t, o, sz in allt:
        m = re.match(r'blk\.(\d+)\.(.*)', n); key = 'blk.N.'+m[2] if m else n
        e = g.setdefault((key, tuple(d), t), [0, 0, []]); e[0]+=1; e[1]+=sz; m and e[2].append(int(m[1]))
    def rng(x):
        x=sorted(x); r=[]
        for i in x:
            if r and r[-1][1]==i-1: r[-1][1]=i
            else: r.append([i,i])
        return ','.join(f'{a}-{b}' if a<b else str(a) for a,b in r)
    print('## Tensor groups\n\n| name | shape (ne) | type id | bits/elem | count | MiB | blocks |\n|---|---|---|---|---|---|---|')
    for (k,d,t),(c,sz,b) in g.items():
        print(f'| {k} | {"x".join(map(str,d))} | {t} | {sz*8/(math.prod(d)*c):.3f} | {c} | {sz/2**20:.2f} | {rng(b)} |')
    if out: json.dump([dict(name=n,shape=d,type=t,offset=o,size=sz) for n,d,t,o,sz in allt], open(out,'w'))
if __name__ == '__main__': main()

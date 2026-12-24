#!/usr/bin/env python3
"""timeline.py RECORDING.sqlite OUT.json [SECONDS]: turns what nsys recorded into the format of trace viewers, and says how busy each part was.
SECONDS keeps only the end of the recording (0: all). tools/timeline.sh makes the recording."""
import collections, json, sqlite3, sys


def main(path, out, last=0.0):
    d = sqlite3.connect(path); d.row_factory = sqlite3.Row
    tables = {r[0] for r in d.execute("select name from sqlite_master where type='table'")}
    texts = dict(d.execute('select id, value from StringIds'))
    threads = {}
    rows = []  # (row's number, its name, what, start, end, more), times in ns
    def every(table): return d.execute(f'select * from {table}') if table in tables else []
    for r in every('NVTX_EVENTS'):
        if r['end'] is not None and r['start'] is not None:
            own = threads.setdefault(r['globalTid'], len(threads))
            rows.append((own, 'Processor' + (f', thread {own + 1}' if own else ''), r['text'] or texts.get(r['textId'], '?'), r['start'], r['end'], {}))
    for r in every('CUPTI_ACTIVITY_KIND_KERNEL'):
        name = texts[r['demangledName']].split('(')[0].replace('void ', '')
        rows.append((10 * r['deviceId'] + 10, f'Card {r["deviceId"]}: kernels', name, r['start'], r['end'], dict(threads=r['gridX'] * r['gridY'] * r['gridZ'])))
    ways = {1: 'to the card', 2: 'to the computer', 8: 'within the card'}
    for r in every('CUPTI_ACTIVITY_KIND_MEMCPY'):
        rows.append((10 * r['deviceId'] + 11, f'Card {r["deviceId"]}: copies', ways.get(r['copyKind'], f'copy {r["copyKind"]}'), r['start'], r['end'], dict(bytes=r['bytes'])))
    if not rows: sys.exit('the recording has no events')
    stop = max(r[4] for r in rows)
    if last: rows = [r for r in rows if r[3] >= stop - last * 1e9]
    rows.sort(key=lambda r: (r[3], -r[4])); begin = rows[0][3]; whole = stop - begin
    names = {r[0]: r[1] for r in rows}
    events = [dict(name='thread_name', ph='M', pid=1, tid=n, args=dict(name=name)) for n, name in names.items()]
    events += [dict(name='thread_sort_index', ph='M', pid=1, tid=n, args=dict(sort_index=n)) for n in names]
    events += [dict(name=what, ph='X', pid=1, tid=n, ts=(a - begin) / 1e3, dur=(b - a) / 1e3, args=more) for n, _, what, a, b, more in rows]
    with open(out, 'w') as f: json.dump(dict(traceEvents=events, displayTimeUnit='ms'), f)
    print(f'{out}: {len(rows)} events in {whole / 1e9:.2f} s')
    for n in sorted(names):
        own = [r for r in rows if r[0] == n]; busy = 0; end = 0; kinds = collections.Counter(); times = collections.Counter()
        for _, _, what, a, b, _ in own:
            busy += max(0, b - max(a, end)); end = max(end, b); kinds[what] += b - a; times[what] += 1
        print(f'{names[n]}: busy {100 * busy / whole:.0f}% of the time')
        for what, t in kinds.most_common(6): print(f'    {what[:46]:46s} {t / 1e6:9.1f} ms, {times[what]} times')


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4): sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) == 4 else 0.0)

#!/usr/bin/env python3
"""Upper bounds on decode speed from a GGUF tensor inventory and memory bandwidths.

Usage: feasibility.py INVENTORY.json qwen4|nemochonk

INVENTORY.json is the output of gguf_inventory.py --json. Every weight byte that one token touches
is charged to the memory that holds it. Nothing else is charged except the fixed overhead printed
below, so the results are bounds and not predictions.

All speeds and free memory were measured on this machine on 2026-12-18 (docs/HOST_PROBE.md). The VRAM
reserve and the cost of handing a layer's misses to the CPU threads are assumptions, marked with *.
"""
import json
import re
import sys

MIB = 1 << 20
GIB = 1 << 30
RAM_BW = 39.3e9          # membench, 8 P cores, read
GPU_BW = {'3060 Ti': 580e9, 'P100': 454e9}        # gpuprobe, read
VRAM = {'3060 Ti': 7699 * MIB, 'P100': 11929 * MIB}       # gpuprobe, free with a CUDA context
VRAM_RESERVE = {'3060 Ti': 512 * MIB, 'P100': 512 * MIB}  # * scratch, recurrent state
ROUND_TRIP = 50e-6       # * a hop by gpuprobe is 18 us (3060 Ti) or 24 us (P100), plus waking CPU threads
RAM_CAP = 47 * GIB       # MemAvailable (51 GiB with the desktop in use) minus the 4 GiB of PROMPT.md
DISK_READ = {'SATA': 16 / 62e3, 'NVMe': 16 / 116e3}   # 16 random 4 KiB reads at 8 threads, s

MODELS = {
    'qwen4': dict(main=40, experts=256, used=8, moe_layers=40, kv_per_token=10 * 2 * 256 * 2 * 2),
    'nemochonk': dict(main=40, experts=512, used=10, moe_layers=28, kv_per_token=8 * 1 * 256 * 2 * 2),
}


def main():
    path, which = sys.argv[1:]
    model = MODELS[which]
    tensors = json.load(open(path))
    expert = table = embed = dense = skipped = 0
    for t in tensors:
        name, size = t['name'], t['size']
        block = re.match(r'blk\.(\d+)\.', name)
        if block and int(block[1]) >= model['main']:
            skipped += size                         # the next-token-prediction block
        elif '_exps.' in name:
            expert += size
        elif name.startswith('per_layer_token_embd'):
            table += size
        elif name.startswith('token_embd'):
            embed += size                           # one row a token, so it stays in RAM
        else:
            dense += size
    total = expert + table + embed + dense
    touched = expert * model['used'] / model['experts']
    print(f'{which}: experts {expert/GIB:.2f} GiB, dense {dense/GIB:.2f}, token embedding {embed/GIB:.2f}, '
          f'table {table/GIB:.2f}, not loaded (MTP) {skipped/GIB:.2f}')
    print(f'one token reads {touched/MIB:.0f} MiB of experts and {dense/MIB:.0f} MiB of dense weights')

    usable = sum(VRAM[g] - VRAM_RESERVE[g] for g in VRAM)
    vram_bw = usable / sum((VRAM[g] - VRAM_RESERVE[g]) / GPU_BW[g] for g in VRAM)  # the GPUs take turns
    for context in (8192, 32768, 262144):
        kv = model['kv_per_token'] * context
        cache = min(usable - dense - kv, expert)
        in_ram = expert - cache + embed + table
        share = cache / expert
        gpu = (dense + share * touched) / vram_bw
        cpu = (1 - share) * touched / RAM_BW
        hops = model['moe_layers'] * ROUND_TRIP if share < 1 else 0
        fits = 'fits' if in_ram <= RAM_CAP else 'DOES NOT FIT'
        print(f'context {context:6}: KV {kv/GIB:5.2f} GiB, experts in VRAM {cache/GIB:5.2f} GiB ({share:.0%}), '
              f'RAM {in_ram/GIB:5.2f} GiB of {RAM_CAP/GIB:.0f} ({fits})')
        print(f'    no routing skew: GPU {gpu*1e3:5.2f} ms + CPU {cpu*1e3:5.2f} ms + hops {hops*1e3:.1f} ms '
              f'-> at most {1/(gpu+cpu+hops):.0f} tok/s')
        for hit in (0.6, 0.8, 0.9):
            if hit > share:
                t = (dense + hit * touched) / vram_bw + (1 - hit) * touched / RAM_BW + hops
                print(f'    if the cache hits {hit:.0%}: at most {1/t:.0f} tok/s')
    print(f'all experts on the CPU, dense on GPU: at most '
          f'{1/(dense/vram_bw + touched/RAM_BW + model["moe_layers"]*ROUND_TRIP):.0f} tok/s')
    print(f'CPU only: at most {1/((dense + touched)/RAM_BW):.0f} tok/s')
    print(f'uploading every missed expert over PCIe instead, at 24.3 and 3.3 GB/s: '
          f'{touched/24.3e9*1e3:.0f} ms and {touched/3.3e9*1e3:.0f} ms for a token with no hits')
    if table:
        for disk, seconds in DISK_READ.items():
            print(f'table on {disk}: 16 random reads add about {seconds*1e3:.2f} ms a token')
    print(f'total to load: {total/GIB:.2f} GiB, {total/567e6:.0f} s from SATA at 567 MB/s')


if __name__ == '__main__':
    main()

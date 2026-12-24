#!/usr/bin/env python3
"""ref/.venv/bin/python tools/check_sight.py SEE MMPROJ.gguf [CARD]: compares the picture part with the official code (transformers), layer by layer, on a wide picture."""
import os, struct, subprocess, sys, tempfile, time
import numpy as np, torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
see, path = sys.argv[1:3]; card = sys.argv[3:]; W, H = 416, 224; torch.set_num_threads(8)
def tensors(path):
    data = np.memmap(path, np.uint8, 'r'); head = bytes(data[:16 << 20]); at = 24; out = {}
    u32 = lambda a: struct.unpack_from('<I', head, a)[0]; u64 = lambda a: struct.unpack_from('<Q', head, a)[0]
    width = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; count, pairs, align = u64(8), u64(16), 32
    for _ in range(pairs):
        n = u64(at); at += 8 + n; kind = u32(at); at += 4; many = 1
        if kind == 9: kind, many = u32(at), u64(at + 4); at += 12
        if kind == 8:
            for _ in range(many): at += 8 + u64(at)
        else: at += many * width[kind]
    infos = []
    for _ in range(count):
        n = u64(at); name = head[at + 8:at + 8 + n].decode(); at += 8 + n; dims = u32(at); at += 4; shape = [u64(at + 8 * i) for i in range(dims)]; at += 8 * dims; infos.append((name, shape, u32(at), u64(at + 4))); at += 12
    base = -(-at // align) * align
    for name, shape, kind, offset in infos:
        n = int(np.prod(shape)); raw = data[base + offset:base + offset + n * (4 if kind == 0 else 2)]
        own = {0: lambda: raw.view(np.float32).copy(), 1: lambda: raw.view(np.float16).astype(np.float32), 30: lambda: (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)}[kind]()
        out[name] = torch.from_numpy(own).reshape(shape[::-1])
    return out
t = tensors(path); model = Qwen4ExpVisionModel._from_config(Qwen4ExpVisionConfig(out_hidden_size=2048), dtype=torch.float32, attn_implementation='sdpa').eval()
names = {'patch_embed.proj.bias': 'v.patch_embd.bias', 'pos_embed.weight': 'v.position_embd.weight', 'merger.norm': 'v.post_ln', 'merger.linear_fc1': 'mm.0', 'merger.linear_fc2': 'mm.2'}
state = {'patch_embed.proj.weight': torch.stack([t['v.patch_embd.weight'], t['v.patch_embd.weight.1']], 2)}
parts = {'norm1': 'ln1', 'norm2': 'ln2', 'attn.qkv': 'attn_qkv', 'attn.proj': 'attn_out', 'mlp.linear_fc1': 'ffn_up', 'mlp.linear_fc2': 'ffn_down'}
for key in model.state_dict():
    if key in state: continue
    if key in names: state[key] = t[names[key]]; continue
    stem, end = key.rsplit('.', 1); state[key] = t[names[stem] + '.' + end] if stem in names else t['v.blk.{}.{}.{}'.format(stem.split('.')[1], parts[stem.split('.', 2)[2]], end)]
model.load_state_dict(state, strict=True)
# Smooth shapes, sharp edges and noise.
y, x = np.mgrid[0:H, 0:W]; rng = np.random.default_rng(1); p = np.stack([x * 255 / W, y * 255 / H, 127 + 120 * np.sin(x / 9) * np.cos(y / 5)], 2); p[60:120, 200:300] = [250, 10, 30]; p[150:, :80] = rng.integers(0, 256, (H - 150, 80, 3)); p = p.astype(np.uint8)
gh, gw = H // 16, W // 16; v = torch.from_numpy(p.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
patches = v.reshape(3, gh // 2, 2, 16, gw // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, 3, 1, 256).expand(-1, -1, 2, -1).reshape(gh * gw, -1)
seen = []; model.blocks[0].register_forward_pre_hook(lambda m, a, k: seen.append(a[0] if a else k['hidden_states']), with_kwargs=True)
for b in model.blocks: b.register_forward_hook(lambda m, a, o: seen.append(o[0] if isinstance(o, tuple) else o))
start = time.time()
with torch.no_grad(): out = model(patches, torch.tensor([[1, gh, gw]])).pooler_output
print(f'official: {time.time() - start:.2f} s'); seen.append(out)
with tempfile.TemporaryDirectory() as d:
    open(d + '/p', 'wb').write(p.tobytes()); r = subprocess.run([see, path, str(W), str(H), d + "/p", d + "/o", *card], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:])
    if r.returncode: sys.exit(1)
    own = np.fromfile(d + '/o', np.float32)
at, worst = 0, 0
for i, ref in enumerate(seen):
    ref = ref.numpy(); mine = own[at:at + ref.size].reshape(ref.shape); at += ref.size; far = np.linalg.norm(mine - ref) / np.linalg.norm(ref); worst = max(worst, far)
    if i in (0, 1, 5, 13, 26, 27, 28): print(f'{"rows" if i == 28 else f"layer {i}"}: off by {far:.1e}, largest {np.abs(mine - ref).max():.1e} of {np.abs(ref).max():.1f}')
ok = at == own.size and worst < 1e-3; print('all ok' if ok else 'FAILED'); sys.exit(not ok)

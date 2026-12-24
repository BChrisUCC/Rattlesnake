#!/usr/bin/env python3
"""ref/.venv/bin/python tools/check_sight_muse_glimmer.py SEE_MUSE_GLIMMER MMPROJ.gguf [CARD]: compares Muse Glimmer 1.5's picture part with the official code
(transformers), layer by layer, on a wide picture whose windows have different sizes: four, or six on a card, where two of the same size run together. The official code only has the order of version 1 for the learned positions, so
this script gives it each of the three orders in turn, and says which one the engine has. Each layer's weights are only read for its turn, to save RAM.

Up to layer 30 at most 1e-5 may differ, and 3e-4 later. Between layers 30 and 35 a few patches get very large numbers, and there the model itself enlarges the rounding: when
the official code's own numbers are changed by 3e-7 at random, its rows move by 6e-5 to 7e-5 if that is done once, and by 2.2e-4 to 2.7e-4 if it is done before each layer."""
import os, struct, subprocess, sys, tempfile, time
import numpy as np, torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as official
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerVisionConfig
from transformers.vision_utils import get_vision_interpolation_indices_and_weights as places
torch.set_num_threads(8); torch.set_grad_enabled(False)
def tensors(path):
    """Each tensor's name with a function that reads it."""
    data = np.memmap(path, np.uint8, 'r'); head = bytes(data[:16 << 20]); at = 24; out = {}
    u32 = lambda a: struct.unpack_from('<I', head, a)[0]; u64 = lambda a: struct.unpack_from('<Q', head, a)[0]
    width = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; count, pairs = u64(8), u64(16)
    for _ in range(pairs):
        n = u64(at); at += 8 + n; kind = u32(at); at += 4; many = 1
        if kind == 9: kind, many = u32(at), u64(at + 4); at += 12
        if kind == 8:
            for _ in range(many): at += 8 + u64(at)
        else: at += many * width[kind]
    infos = []
    for _ in range(count):
        n = u64(at); name = head[at + 8:at + 8 + n].decode(); at += 8 + n; dims = u32(at); at += 4; shape = [u64(at + 8 * i) for i in range(dims)]; at += 8 * dims; infos.append((name, shape, u32(at), u64(at + 4))); at += 12
    base = -(-at // 32) * 32
    def reader(shape, kind, offset):
        def read():
            raw = data[base + offset:base + offset + int(np.prod(shape)) * {0: 4, 30: 2}[kind]]
            return torch.from_numpy(raw.view(np.float32).copy() if kind == 0 else (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(shape[::-1])
        return read
    for name, shape, kind, offset in infos: out[name] = reader(shape, kind, offset)
    return out
def halves(x):
    """Queries and keys as the official code wants them: llama.cpp's converter put the numbers that turn together side by side."""
    return x.reshape(16, 48, 2, *x.shape[1:]).transpose(1, 2).reshape(x.shape)
def straight(grid, **more): return places(grid[:, [0, 2, 1]], **more)  # the official caller exchanges height and width, so this undoes it
def turned(grid, **more):
    at, shares = straight(grid, **more); return at % 32 * 32 + at // 32, shares
ORDERS = {'LineColumn': straight, 'ColumnLine': turned, 'Exchanged': places}

class Official:
    def __init__(self, path):
        self.t = tensors(path); self.config = MuseGlimmerVisionConfig(rope_parameters={'rope_type': 'axial', 'rope_theta': 10000.0}, _attn_implementation='sdpa')
        with torch.device('meta'): self.model = official.MuseGlimmerVisionModel(self.config).eval()
        self.adapter = official.MuseGlimmerVisionAdapter(MuseGlimmerConfig(out_hidden_size=6144, projector_hidden_size=4096, projector_hidden_act='gelu')); t = self.t
        self.model.rotary_emb = official.MuseGlimmerVisionRotaryEmbedding(self.config)
        fill = lambda module, state: module.load_state_dict(state, strict=True, assign=True)
        fill(self.model.patch_embedder, {'patch_embedding.weight': torch.stack([t['v.patch_embd.weight'](), t['v.patch_embd.weight.1']()], 1).flatten(1), 'position_embedding_table.weight': t['v.position_embd.weight']()})
        for own, name in ((self.model.ln_pre, 'v.pre_ln'), (self.model.ln_post, 'v.post_ln')): fill(own, {end: t[f'{name}.{end}']() for end in ('weight', 'bias')})
        fill(self.adapter, {'fc1.weight': t['mm.0.weight'](), 'fc2.weight': t['mm.1.weight']()}); self.projection = t['mm.2.weight'](); self.norm = official.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
        parts = {'norm1': 'ln1', 'norm2': 'ln2', 'attn.q_proj': 'attn_q', 'attn.k_proj': 'attn_k', 'attn.v_proj': 'attn_v', 'attn.proj': 'attn_out', 'mlp.fc1': 'ffn_up', 'mlp.fc2': 'ffn_down'}
        for i, block in enumerate(self.model.layers):
            def begin(block, args, i=i):
                fill(block, {f'{own}.{end}': (halves if own[5:7] in ('q_', 'k_') else lambda x: x)(t[f'v.blk.{i}.{name}.{end}']()) for own, name in parts.items() for end in ('weight', 'bias')})
            block.register_forward_pre_hook(begin); block.register_forward_hook(lambda block, args, out: (block.to_empty(device='meta'), None)[1])
    def patches(self, p):
        h, w = p.shape[0] // 14, p.shape[1] // 14; v = torch.from_numpy(p.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
        return v.reshape(3, h, 14, w, 14).permute(1, 3, 0, 2, 4)[:, :, None].expand(-1, -1, 2, -1, -1, -1).reshape(h * w, -1), torch.tensor([[1, h, w]])
    def run(self, p, order, see=None, layers=50):
        """The rows of a picture. `see` gets the input of the first layer and what each layer gives, window by window."""
        official.get_vision_interpolation_indices_and_weights = ORDERS[order]; all_layers = self.model.layers; self.model.layers = all_layers[:layers]
        hooks = [self.model.layers[0].register_forward_pre_hook(lambda m, a: see(a[0]))] + [b.register_forward_hook(lambda m, a, o: see(o)) for b in self.model.layers] if see else []
        try: out = self.model(*self.patches(p)).last_hidden_state
        finally:
            self.model.layers = all_layers
            for hook in hooks: hook.remove()
        return self.norm(self.adapter(out) @ self.projection.T)

def drawn(w, h):
    """Smooth shapes, sharp edges and noise."""
    y, x = np.mgrid[0:h, 0:w]; rng = np.random.default_rng(1); p = np.stack([x * 255 / w, y * 255 / h, 127 + 120 * np.sin(x / 9) * np.cos(y / 5)], 2)
    p[60:120, 200:300] = [250, 10, 30]; p[h // 2:, :80] = rng.integers(0, 256, (h - h // 2, 80, 3)); return p.astype(np.uint8)

if __name__ == '__main__':
    see, path = sys.argv[1:3]; card = sys.argv[3:]; W, H = (70 if card else 36) * 14, 34 * 14; p = drawn(W, H)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
        open(d + '/p', 'wb').write(p.tobytes()); r = subprocess.run([see, path, str(W), str(H), d + '/p', d + '/o', *card], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:])
        if r.returncode: sys.exit(1)
        own = np.fromfile(d + '/o', np.float32)
    model = Official(path); seen = []
    def first(order): seen.clear(); model.run(p, order, lambda x: seen.append(x), layers=1); return np.linalg.norm(seen[0].numpy().ravel() - own[:seen[0].numel()]) / np.linalg.norm(seen[0])
    far = {order: first(order) for order in ORDERS}; order = min(far, key=far.get); print('learned positions, off by', ', '.join(f'{k} {v:.1e}' for k, v in far.items()), f'-> the engine has {order}')
    seen.clear(); start = time.time(); seen.append(model.run(p, order, lambda x: seen.append(x))); print(f'official: {time.time() - start:.1f} s')
    at, early, worst = 0, 0, 0
    for i, ref in enumerate(seen):
        ref = ref.numpy(); mine = own[at:at + ref.size].reshape(ref.shape); at += ref.size; off = np.linalg.norm(mine - ref) / np.linalg.norm(ref); each = (np.linalg.norm(mine - ref, axis=1) / np.linalg.norm(ref, axis=1)).max(); worst = max(worst, off); early = max(early, off if i <= 30 else 0)
        if i in (0, 1, 3, 4, 12, 25, 40, 49, 50, 51): print(f'{"rows" if i == 51 else f"layer {i}"}: off by {off:.1e}, the worst row by {each:.1e}, largest {np.abs(mine - ref).max():.1e} of {np.abs(ref).max():.1f}')
    ok = at == own.size and len(seen) == 52 and early < 1e-5 and worst < 3e-4; print(f'worst {early:.1e} up to layer 30, and {worst:.1e} of all:', 'all ok' if ok else 'FAILED'); sys.exit(not ok)

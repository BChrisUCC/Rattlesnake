#!/usr/bin/env python3
"""ref/.venv/bin/python tools/check_sight_nemochonk.py SEE_NEMOCHONK MMPROJ.gguf [CARD]: compares NemoChonk's picture part with the official code, layer by
layer, on a wide picture. The layers are those of transformers (Pixtral and Mistral3's projector), one at a time to save memory. The stretched picture is
compared with mistral-common, run by the first Python that has it (MISTRAL_PYTHON names one), or else with torch's cubic, which is the same without it."""
import glob, os, struct, subprocess, sys, tempfile, time
import numpy as np, torch
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
from transformers.models.pixtral.modeling_pixtral import PixtralAttentionLayer, PixtralRMSNorm, PixtralVisionRotaryEmbedding
see, path = sys.argv[1:3]; card = sys.argv[3:]; W, H = 500, 300; torch.set_num_threads(8); torch.set_grad_enabled(False)
MEAN, STD = torch.tensor([0.48145466, 0.4578275, 0.40821073]), torch.tensor([0.26862954, 0.26130258, 0.27577711])
ok = True
def tell(name, mine, ref, most):
    global ok
    far = np.linalg.norm(mine - ref) / np.linalg.norm(ref); ok &= bool(far < most)
    return f'{name}: off by {far:.1e}, largest {np.abs(mine - ref).max():.1e} of {np.abs(ref).max():.1f}'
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
    def get(name):
        shape, kind, offset = out[name]; n = int(np.prod(shape)); raw = data[base + offset:base + offset + n * (4 if kind == 0 else 2)]
        own = {0: lambda: raw.view(np.float32).copy(), 1: lambda: raw.view(np.float16).astype(np.float32), 30: lambda: (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)}[kind]()
        return torch.from_numpy(own).reshape(shape[::-1])
    for name, shape, kind, offset in infos: out[name] = (shape, kind, offset)
    return get
def picture(W, H):  # Smooth shapes, sharp edges and noise.
    y, x = np.mgrid[0:H, 0:W]; rng = np.random.default_rng(1); p = np.stack([x * 255 / W, y * 255 / H, 127 + 120 * np.sin(x / 9) * np.cos(y / 5)], 2)
    p[H // 4:H // 2, W // 2:W * 3 // 4] = [250, 10, 30]; p[H * 2 // 3:, :W // 5] = rng.integers(0, 256, (H - H * 2 // 3, W // 5, 3)); return p.astype(np.uint8)
def run(args, W, H, p, d):
    p.tofile(d + '/p'); r = subprocess.run([see, args[0], str(W), str(H), d + '/p', d + '/o', *args[1:]], capture_output=True, text=True); ids = []
    for l in r.stdout.splitlines():
        if l.startswith('tokens '): ids = [int(i) for i in l.split()[1:]]
        else: print('  ' + l)
    if r.returncode: print(r.stderr[-1500:]); sys.exit(1)
    return np.fromfile(d + '/o', np.float32), ids
OFFICIAL = '''import sys, numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
w, h, p, o = int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]
e = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))(ImageChunk(image=Image.fromarray(np.fromfile(p, np.uint8).reshape(h, w, 3))))
e.image.astype(np.float32).tofile(o); print(e.image.shape[2], e.image.shape[1], *e.tokens)'''
found = [os.environ['MISTRAL_PYTHON']] if 'MISTRAL_PYTHON' in os.environ else [p.split('/lib/python')[0] + '/bin/python' for p in glob.glob(os.path.expanduser('~/.unsloth/studio/engines/vllm/*/lib/python*/site-packages/mistral_common'))]
def official(W, H, p, d):  # The normalized picture and its tokens.
    if found:
        r = subprocess.run([found[0], '-I', '-c', OFFICIAL, str(W), str(H), d + '/p', d + '/r'], capture_output=True, text=True)
        if r.returncode: print(r.stderr[-1500:]); sys.exit(1)
        w, h, *ids = map(int, r.stdout.split()); return torch.from_numpy(np.fromfile(d + '/r', np.float32)).reshape(3, h, w), ids
    by = max(W, H) / 1540; w, h = [(max(round(s / by), 1) if by > 1 else s) for s in (W, H)]; w, h = (w - 1) // 28 + 1, (h - 1) // 28 + 1
    v = torch.nn.functional.interpolate(torch.from_numpy(p).permute(2, 0, 1)[None].float(), (h * 28, w * 28), mode='bicubic', align_corners=False)[0]
    ids = ([10] * w + [12]) * h; ids[-1] = 13; return (v / 255 - MEAN[:, None, None]) / STD[:, None, None], ids
with tempfile.TemporaryDirectory() as d:
    print('stretching, against', 'mistral-common' if found else "torch's cubic")
    for w, h in ((3000, 1711), (1541, 90), (640, 2900), (7, 2000), (56, 28), (1540, 1540), (33, 1)):
        p = picture(max(w, 8), max(h, 8))[:h, :w].copy(); own, ids = run(['-'], w, h, p, d); v, want = official(w, h, p, d); own = (own.reshape(v.shape[1], v.shape[2], 3) / 255 - MEAN.numpy()) / STD.numpy()
        same = ids == want; ok &= same; print(tell(f'{w} x {h}', own, v.permute(1, 2, 0).numpy(), 1e-5), '' if same else 'OTHER TOKENS')
    p = picture(W, H); own, ids = run([path, *card], W, H, p, d); v, want = official(W, H, p, d); ok &= ids == want
gh, gw = v.shape[1] // 14, v.shape[2] // 14; at = v.numel()
print(tell('picture', (own[:at].reshape(gh * 14, gw * 14, 3) / 255 - MEAN.numpy()) / STD.numpy(), v.permute(1, 2, 0).numpy(), 1e-5))
# Ours has 2 x 2 neighbours after another, and the official code has lines.
order = torch.arange(gh * gw).reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1).numpy()
get = tensors(path); start = time.time()
config = PixtralVisionConfig(hidden_size=2048, intermediate_size=6144, num_hidden_layers=30, num_attention_heads=16, image_size=1540, patch_size=14, hidden_act='silu', rope_parameters={'rope_theta': 10000.0, 'rope_type': 'default'}, attn_implementation='sdpa')
def norm(name): n = PixtralRMSNorm(2048, 1e-5); n.weight.data = get(name); return n
def check(name, ref, shown=True):
    global at
    ref = ref.numpy(); mine = own[at:at + ref.size].reshape(ref.shape); at += ref.size; text = tell(name, mine, ref, 1e-4)
    if shown: print(text)
x = torch.nn.functional.conv2d(v[None], get('v.patch_embd.weight'), stride=14).flatten(2).transpose(1, 2); x = norm('v.pre_ln.weight')(x); check('patches', x[0][order])
places = torch.stack(torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing='ij'), -1).reshape(-1, 2)
turns = PixtralVisionRotaryEmbedding(config)(x, places); layer = PixtralAttentionLayer(config).eval()
# Transformers turns numbers that are half a head apart. The file has them side by side, as Mistral's own code does.
apart = lambda w: w.reshape(16, 64, 2, 2048).transpose(1, 2).reshape(2048, 2048)
for i in range(30):
    t = lambda part: get(f'v.blk.{i}.{part}.weight')
    layer.load_state_dict({'attention_norm.weight': t('ln1'), 'ffn_norm.weight': t('ln2'), 'attention.q_proj.weight': apart(t('attn_q')), 'attention.k_proj.weight': apart(t('attn_k')), 'attention.v_proj.weight': t('attn_v'),
        'attention.o_proj.weight': t('attn_out'), 'feed_forward.gate_proj.weight': t('ffn_gate'), 'feed_forward.up_proj.weight': t('ffn_up'), 'feed_forward.down_proj.weight': t('ffn_down')}, strict=True)
    x = layer(x, None, position_embeddings=turns); check(f'layer {i + 1}', x[0][order], i in (0, 4, 14, 24, 29))
whole = Mistral3Config(vision_config=config, text_config={'model_type': 'mistral', 'hidden_size': 3072, 'rms_norm_eps': 1e-5}, projector_hidden_act='gelu', multimodal_projector_bias=False, spatial_merge_size=2, vision_feature_layer=-1)
last = Mistral3MultiModalProjector(whole).eval()
last.load_state_dict({'norm.weight': get('mm.input_norm.weight'), 'patch_merger.merging_layer.weight': get('mm.patch_merger.weight'), 'linear_1.weight': get('mm.1.weight'), 'linear_2.weight': get('mm.2.weight')}, strict=True)
rows = last(x[0], torch.tensor([[gh * 14, gw * 14]])); full = torch.empty(len(ids) - 1, rows.shape[1]); kinds = torch.tensor(ids[:-1])
full[kinds == 10] = rows; full[kinds == 12] = get('v.token_embd.img_break').reshape(-1); check('rows with breaks', full)
print(f'official: {time.time() - start:.2f} s'); ok &= at == own.size; print('all ok' if ok else 'FAILED'); sys.exit(not ok)

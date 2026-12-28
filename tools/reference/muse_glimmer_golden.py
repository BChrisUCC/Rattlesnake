#!/usr/bin/env python3
"""Runs the OFFICIAL transformers Muse Glimmer forward pass over many prompts, layer by layer, on the dequantized GGUF weights
(FP32, CPU). Test-only reference, never linked into the engine. The model code is transformers' own (decoder layer, rotary
embedding, masks, norms), only weight loading is ours. It needs about 12 GB.

Usage: muse_glimmer_golden.py MODEL.gguf PROMPTS_JSON OUT_FOLDER
Writes the same files as qwen4_golden.py, for all prompts one after another, in FP32: hidden_NN.bin (tokens x 6656, after layer NN),
final.bin (after the last norm), top.npz (the five best logits of each position, and the log-probability of the token that follows)
and last.npz (all logits of each prompt's last position). With LAST_ONLY=1 only the newest hidden_NN.bin stays."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'), os.path.join(here, '..', 'probe')]
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as Q
from gguf.quants import dequantize
from gguf_inventory import read
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer import modeling_muse_glimmer as M
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
model, prompts_path, out = sys.argv[1:4]
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get('THREADS', 8)))
_, kv, ts, base, _, _ = read(model); mm = np.memmap(model, np.uint8, 'r'); T = {t[0]: (base + t[3], [n for i, n in enumerate(t[1]) if i == 0 or n > 1], Q(t[2])) for t in ts}
def raw(name):
    at, ne, q = T[name]; block, size = GGML_QUANT_SIZES[q]; n = int(np.prod(ne)) // block * size
    return mm[at:at + n].reshape(*ne[:0:-1], ne[0] // block * size), q
def W(name, lo=None, hi=None):
    d, q = raw(name); x = np.array(dequantize(np.array(d[lo:hi]), q), dtype=np.float32)
    # A matrix of NVFP4 has a scale of its own in another tensor.
    if q == Q.NVFP4: x *= np.float32(np.array(raw(name.removesuffix('.weight') + '.scale')[0]).reshape(-1).view(np.float32)[0])
    return torch.from_numpy(x)
k = lambda name: kv['muse-glimmer.' + name]
pattern = [bool(x) for x in k('attention.sliding_window_pattern')]; heads, few, D = k('attention.head_count'), k('attention.head_count_kv'), k('attention.key_length')
config = MuseGlimmerTextConfig(vocab_size=T['output.weight'][1][1], hidden_size=k('embedding_length'), intermediate_size=k('feed_forward_length'), num_hidden_layers=k('block_count'),
    num_attention_heads=heads, num_key_value_heads=few, head_dim=D, rms_norm_eps=k('attention.layer_norm_rms_epsilon'), sliding_window=k('attention.sliding_window'),
    rope_parameters={'rope_type': 'default', 'rope_theta': k('rope.freq_base')}, final_logit_softcapping=k('final_logit_softcapping'), output_multiplier=k('logit_scale'))
config._attn_implementation = 'eager'; LAYERS = config.num_hidden_layers
assert [t == 'sliding_attention' for t in config.layer_types] == pattern == [bool(x) for x in config.layer_rope_theta], 'the file and the official code disagree about the layers'

def turned(w, heads):   # the file has each head's rows in adjacent pairs, the official code in two halves
    return w.view(heads, D // 2, 2, -1).transpose(1, 2).reshape(w.shape)
NAMES = {'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output', 'self_attn.gate_proj': 'attn_gate',
    'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down', 'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'post_attention_norm',
    'pre_feedforward_layernorm': 'ffn_norm', 'post_feedforward_layernorm': 'post_ffw_norm'}
inner = ThreadPoolExecutor(8)
def layer(n):
    b = f'blk.{n}.'
    assert (W(b + 'attn_q_norm.weight') == torch.tensor(config.qk_scale_factor, dtype=torch.float32)).all() and (W(b + 'attn_k_norm.weight') == 1).all()
    got = dict(zip(NAMES, inner.map(lambda g: W(f'{b}{g}.weight'), NAMES.values())))
    for name in got:
        if name.endswith('layernorm'): got[name] = got[name].reshape(-1) - 1   # the official norm adds 1
    got['self_attn.q_proj'], got['self_attn.k_proj'] = turned(got['self_attn.q_proj'], heads), turned(got['self_attn.k_proj'], few)
    with torch.device('meta'): block = M.MuseGlimmerTextDecoderLayer(config, n)
    block.load_state_dict({f'{name}.weight': w for name, w in got.items()}, strict=True, assign=True); return block.eval()

prompts = json.load(open(prompts_path)); os.makedirs(out, exist_ok=True); ids = [p['ids'] for p in prompts]; ends = np.cumsum([len(i) for i in ids]); total = int(ends[-1])
d, q = raw('token_embd.weight'); norm = M.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
x = [norm(torch.from_numpy(np.array(dequantize(np.array(d[np.array(i)]), q), np.float32)))[None] for i in ids]
rotary = M.MuseGlimmerTextRotaryEmbedding(config); places = [torch.arange(len(i))[None] for i in ids]; turns = [rotary(s, p) for s, p in zip(x, places)]
masks = {'full_attention': create_causal_mask, 'sliding_attention': create_sliding_window_causal_mask}
save = lambda name, xs: torch.cat([s[0] for s in xs]).numpy().astype('<f4').tofile(os.path.join(out, name))
ahead = ThreadPoolExecutor(1); coming = ahead.submit(layer, 0)
for n in range(LAYERS):
    start = time.time(); block = coming.result(); coming = ahead.submit(layer, n + 1) if n + 1 < LAYERS else None; kind = config.layer_types[n]
    for i, s in enumerate(x):
        mask = masks[kind](config=config, inputs_embeds=s, attention_mask=None, cache=None, position_ids=places[i])
        assert mask is not None or s.shape[1] == 1
        x[i] = block(s, attention_mask=mask, position_embeddings=turns[i] if config.layer_rope_theta[n] else None, position_ids=places[i])
    del block; assert all(bool(s.isfinite().all()) for s in x), n
    save(f'hidden_{n:02d}.bin', x); np.savez(os.path.join(out, f'parts_{n:02d}.npz'))
    if os.environ.get('LAST_ONLY') and n: os.remove(os.path.join(out, f'hidden_{n - 1:02d}.bin'))
    print(f'layer {n:2d} {kind} {time.time() - start:6.1f}s  sum {float(x[0].double().sum()):.6f}', flush=True)
with torch.device('meta'): last_norm = M.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
last_norm.load_state_dict({'weight': W('output_norm.weight').reshape(-1)}, assign=True); final = [last_norm(s) for s in x]; save('final.bin', final)
h = torch.cat([s[0] for s in final]); best_v, best_i = torch.full((total, 5), -torch.inf), torch.zeros(total, 5, dtype=torch.long)
logsum, taken = torch.full((total,), -torch.inf, dtype=torch.double), torch.full((total,), torch.nan, dtype=torch.double); last = []
following = torch.tensor([t for i in ids for t in i[1:] + [-1]]); cap = config.final_logit_softcapping
for a in range(0, config.vocab_size, 16384):
    part = torch.tanh(h @ W('output.weight', a, min(a + 16384, config.vocab_size)).T * config.output_multiplier / cap) * cap   # as in the official forward
    v, i = torch.cat([best_v, part], 1).topk(5); best_i = torch.cat([best_i, torch.arange(a, a + part.shape[1]).expand(total, -1)], 1).gather(1, i); best_v = v
    logsum = torch.logaddexp(logsum, part.double().logsumexp(1)); here_ = (following >= a) & (following < a + part.shape[1])
    taken[here_] = part[here_, following[here_] - a].double(); last.append(part[ends - 1].numpy().copy())
np.savez(os.path.join(out, 'top.npz'), values=best_v.numpy(), tokens=best_i.numpy(), logprob=(taken - logsum).numpy())
np.savez(os.path.join(out, 'last.npz'), logits=np.concatenate(last, 1))
print('best five at the last position of the first prompt', best_i[ends[0] - 1].tolist(), best_v[ends[0] - 1].tolist())

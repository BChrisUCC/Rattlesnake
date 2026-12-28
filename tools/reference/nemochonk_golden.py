#!/usr/bin/env python3
# A port of math from vLLM (Apache-2.0, the vLLM project's contributors), see THIRD_PARTY_NOTICES.md.
"""An FP32 port of NemoChonk's official math (vllm/models/mistral/mistral_large5/nvidia at 16916ca8, whose kernels can't run on
this machine), layer by layer on the dequantized GGUF weights. Test-only reference, never linked into the engine. Where a step is
taken from, with the official names: streams `WideResidualConnection.write` and `.read_normed`, GDP `_expand_householder_updates`,
`compute_log_decay` and FLA's recurrent kernel, MoE `sigmoid_bias_routing` and `clamped_relu2`, indexer `MistralLarge5Indexer`.
The GGUF stores the stream weights, the decay and the order of the updates already transformed (conversion/nemochonk.py).

Usage: nemochonk_golden.py SHARD1 SHARD2 PROMPTS_JSON OUT_FOLDER [LAYERS]
Writes the same files as qwen4_golden.py: hidden_NN.bin (tokens x 9216), final.bin (tokens x 3072), top.npz, last.npz, and
parts_NN.npz for the prompts in DETAIL. experts.npz has the chosen experts of each MoE layer."""
import json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'probe'))
from gguf_inventory import read as read_header

shard1, shard2, prompts_path, out = sys.argv[1:5]
DETAIL = os.environ.get('DETAIL', 'capitals,chat turns').split(',')
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get('THREADS', 4)))
T, KV = {}, {}
for p in (shard1, shard2):
    _, kv, ts, base, _, size = read_header(p); KV.update(kv); mm = np.memmap(p, np.uint8, 'r')
    for name, ne, kind, at in ts:
        while len(ne) > 1 and ne[-1] == 1: ne.pop()   # this file writes all four dimensions
        T[name] = (mm, base + at, tuple(ne), Q(kind))
def raw(name):
    mm, off, ne, q = T[name]; bs, ts = GGML_QUANT_SIZES[q]; n = int(np.prod(ne)) // bs * ts
    return mm[off:off + n].reshape(*ne[:0:-1], ne[0] // bs * ts), q
def W(name, lo=None, hi=None):
    d, q = raw(name); return torch.from_numpy(np.array(dequantize(np.array(d[lo:hi]), q), dtype=np.float32))
def rounded(x, name): # with LIKE_LLAMA=1, inputs of quantized weights are rounded to Q8_0 as llama.cpp does, to compare with it
    if not os.environ.get('LIKE_LLAMA') or T[name][3] == Q.F32: return x
    y = x.reshape(-1, 32); d = y.abs().amax(1, keepdim=True) / 127; inverse = torch.where(d > 1e-30, 1 / d, 0)
    return (torch.round(y * inverse) * d.half().float()).reshape(x.shape)
def times(x, name, at=None): # x through a weight matrix, or through one expert's
    return rounded(x, name) @ (W(name) if at is None else W(name, at, at + 1)[0]).T
key = lambda name: KV['nemochonk.' + name]
LAYERS, D, HEADS, SIZE = key('block_count'), key('embedding_length'), key('attention.head_count'), key('attention.key_length')
EPS, NORM_EPS = key('attention.layer_norm_rms_epsilon'), key('attention.layer_norm_epsilon')
USED, SCALE = key('expert_used_count'), key('expert_weights_scale')
IHEADS, ISIZE, TOP = (key('attention.indexer.' + x) for x in ('head_count', 'key_length', 'top_k'))
G, K, V, R = key('ssm.group_count'), key('ssm.state_size'), key('ssm.inner_size') // key('ssm.group_count'), 3
assert key('router_bias_space') == 'score' and key('expert_weights_norm') and 'nemochonk.ssm.decay_min' not in KV
n_layers = int(sys.argv[5]) if len(sys.argv) > 5 else LAYERS

rms = lambda x, w: x / torch.sqrt(x.square().mean(-1, keepdim=True) + EPS) * w
layer_norm = lambda x, n: F.layer_norm(x, x.shape[-1:], W(n + '.weight'), W(n + '.bias'), NORM_EPS)
relu2 = lambda x: torch.relu(16 * torch.tanh(x / 16)).square()
unit = lambda x: x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)
def read(b, part, norm): # streams -> one input
    w, n = W(b + f'hc_{part}_read.weight'), W(b + norm + '.weight'); return lambda s: rms(torch.einsum('s,tsd->td', w, s), n)
def write(b, part):
    mix, w = W(b + f'hc_{part}_mix.weight'), W(b + f'hc_{part}_write.weight')
    return lambda s, u: torch.einsum('os,tsd->tod', mix, s) + w[None, :, None] * u[:, None]

def gdp(b):
    conv, a, dt, norm = W(b + 'ssm_conv1d.weight'), W(b + 'ssm_a.weight'), W(b + 'ssm_dt.bias'), W(b + 'ssm_norm.weight')
    def run(x):
        n = len(x); y = F.pad(torch.cat([times(x, b + f'attn_{c}.weight') for c in 'qkv'], 1).T, (conv.shape[1] - 1, 0))
        y = F.silu(F.conv1d(y[None], conv[:, None], groups=len(conv))[0].T)
        qs, ks, vs = y.split([G * K, R * G * K, R * G * V], 1)
        qs, ks, vs = unit(qs.reshape(n, G, K)) * K ** -0.5, unit(ks.reshape(n, R, G, K)), vs.reshape(n, R, G, V)
        fade = torch.exp(a * F.softplus(times(x, b + 'ssm_alpha.weight') + dt)); beta = torch.sigmoid(times(x, b + 'ssm_beta.weight')).reshape(n, R, G)
        s = torch.zeros(G, V, K); out = torch.empty(n, G, V)
        for t in range(n):
            s = s * fade[t, :, None, None]
            for r in range(R):
                kk = ks[t, r]; u = (vs[t, r] - torch.bmm(s, kk[:, :, None])[:, :, 0]) * beta[t, r, :, None]
                s = s + u[:, :, None] * kk[:, None]
            out[t] = torch.bmm(s, qs[t, :, :, None])[:, :, 0]
        out = out * F.silu(times(x, b + 'attn_gate.weight')).reshape(n, G, V)
        return times(rms(out, 1.0).reshape(n, -1) * norm, b + 'attn_output.weight')
    return run

def attention(b):
    def run(x):
        n = len(x); qs, ks, vs = times(x, b + 'attn_q.weight').reshape(n, HEADS, SIZE), times(x, b + 'attn_k.weight'), times(x, b + 'attn_v.weight'); out = torch.empty(n, HEADS * SIZE)
        if n > TOP:
            a = times(layer_norm(x, b + 'indexer.q_norm'), b + 'indexer.attn_q_b.weight').reshape(n, IHEADS, ISIZE); kk = layer_norm(times(x, b + 'indexer.attn_k.weight'), b + 'indexer.k_norm')
            weight = times(x, b + 'indexer.proj.weight') * (ISIZE * IHEADS) ** -0.5
        for t in range(n):
            at = slice(0, t + 1)
            if t + 1 > TOP: at = (weight[t] @ torch.relu(a[t] @ kk[:t + 1].T)).topk(TOP).indices.sort().values
            p = torch.softmax(qs[t] @ ks[at].T / SIZE ** 0.5, -1); out[t] = (p @ vs[at]).reshape(-1)
        return times(out, b + 'attn_output.weight')
    return run

def moe(b, routed, x): # all prompts at once, since each expert is unpacked when it is used
    score = torch.sigmoid(times(routed, b + 'ffn_gate_inp.weight')); ids = (score + W(b + 'exp_probs_b.bias')).topk(USED).indices
    w = score.gather(1, ids); w = w / w.sum(-1, keepdim=True) * SCALE
    inner = times(routed, b + 'ffn_latent_down.weight'); total = torch.zeros_like(inner)
    for e in ids.unique().tolist():
        t, at = (ids == e).nonzero(as_tuple=True)
        total.index_add_(0, t, times(relu2(times(inner[t], b + 'ffn_up_exps.weight', e)), b + 'ffn_down_exps.weight', e) * w[t, at, None])
    return times(rms(total, W(b + 'ffn_routed_norm.weight')), b + 'ffn_latent_up.weight') + ffn(b, '_shexp', x), ids
def ffn(b, kind, x): return times(relu2(times(x, b + f'ffn_up{kind}.weight')), b + f'ffn_down{kind}.weight')

prompts = json.load(open(prompts_path)); os.makedirs(out, exist_ok=True); ids = [p['ids'] for p in prompts]
lengths = [len(i) for i in ids]; ends = np.cumsum(lengths); d, q = raw('token_embd.weight')
streams = [torch.from_numpy(np.array(dequantize(np.array(d[np.array(i)]), q), np.float32))[:, None].repeat(1, 3, 1) for i in ids]
chosen = {}
save = lambda name, x: torch.cat([y.reshape(len(y), -1) for y in x]).numpy().astype('<f4').tofile(os.path.join(out, name))
for n in range(n_layers):
    start = time.time(); b = f'blk.{n}.'; parts = {}
    def keep(part, values):
        for p, y in zip(prompts, values):
            if p['name'] in DETAIL: parts[f'{p["name"]}/{part}'] = y.numpy().copy()
    is_gdp, is_moe, has_ffn = b + 'ssm_a.weight' in T, b + 'ffn_up_exps.weight' in T, b + 'ffn_norm.weight' in T
    enter, leave, mixer = read(b, 'attn', 'attn_norm'), write(b, 'attn'), (gdp if is_gdp else attention)(b)
    if is_moe: shortcut = read(b, 'moe', 'ffn_pre_exp_norm'); routed = [shortcut(s) for s in streams]; keep('routed', routed)
    x = [enter(s) for s in streams]; keep('mixer/in', x); y = [mixer(v) for v in x]; keep('mixer/out', y)
    streams = [leave(s, u) for s, u in zip(streams, y)]
    if has_ffn:
        enter, leave = read(b, 'ffn', 'ffn_norm'), write(b, 'ffn'); x = [enter(s) for s in streams]; keep('ffn/in', x)
        if is_moe: y, chosen[f'{n}'] = moe(b, torch.cat(routed), torch.cat(x))
        else: y = ffn(b, '', torch.cat(x))
        y = y.split(lengths); keep('ffn/out', y); streams = [leave(s, u) for s, u in zip(streams, y)]
    assert all(bool(s.isfinite().all()) for s in streams), n
    save(f'hidden_{n:02d}.bin', streams); np.savez(os.path.join(out, f'parts_{n:02d}.npz'), **parts)
    if os.environ.get('LAST_ONLY') and n: os.remove(os.path.join(out, f'hidden_{n - 1:02d}.bin'))
    print(f'layer {n:2d} {"GDP" if is_gdp else "attention"} {"MoE" if is_moe else "FFN" if has_ffn else "-"} {time.time() - start:6.1f}s  sum {float(streams[0].double().sum()):.6f}', flush=True)
np.savez(os.path.join(out, 'experts.npz'), **{k: v.numpy().astype(np.uint16) for k, v in chosen.items()})
if n_layers == LAYERS:
    final = [rms(torch.einsum('s,tsd->td', W('hc_head_read.weight'), s), W('output_norm.weight')) for s in streams]; save('final.bin', final)
    h = torch.cat(final); total = len(h); vocabulary = T['output.weight'][2][1]
    best_v, best_i = torch.full((total, 5), -torch.inf), torch.zeros(total, 5, dtype=torch.long)
    logsum, taken = torch.full((total,), -torch.inf), torch.full((total,), torch.nan); last = []
    following = torch.tensor([t for i in ids for t in i[1:] + [-1]])
    for a in range(0, vocabulary, 16384):
        part = rounded(h, 'output.weight') @ W('output.weight', a, min(a + 16384, vocabulary)).T
        v, i = torch.cat([best_v, part], 1).topk(5); best_i = torch.cat([best_i, torch.arange(a, a + part.shape[1]).expand(total, -1)], 1).gather(1, i); best_v = v
        logsum = torch.logaddexp(logsum, part.logsumexp(1)); here = (following >= a) & (following < a + part.shape[1])
        taken[here] = part[here, following[here] - a]; last.append(part[ends - 1].numpy().copy())
    np.savez(os.path.join(out, 'top.npz'), values=best_v.numpy(), tokens=best_i.numpy(), logprob=(taken - logsum).numpy())
    np.savez(os.path.join(out, 'last.npz'), logits=np.concatenate(last, 1))
    print('best five at the last position of the first prompt', best_i[ends[0] - 1].tolist(), best_v[ends[0] - 1].tolist())

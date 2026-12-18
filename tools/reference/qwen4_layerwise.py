#!/usr/bin/env python3
"""Run the OFFICIAL transformers Qwen4-MoE forward pass layer by layer on the dequantized GGUF weights (FP32, CPU).

Test-only reference, never linked into the engine. The model code is transformers' own; only weight loading is ours.
Usage: qwen4_layerwise.py SHARD1 SHARD2 CONFIG_JSON TOKENIZER_JSON OUT.npz PROMPT [N_LAYERS]
"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'probe'))
from gguf_inventory import read
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from tokenizers import Tokenizer

_, shard1, shard2, cfg_path, tok_path, out, prompt = sys.argv[:7]
n_layers = int(sys.argv[7]) if len(sys.argv) > 7 else 40
torch.set_grad_enabled(False); torch.set_num_threads(8)

T, KV = {}, {}
for p in (shard1, shard2):
    _, kv, ts, base, _, size = read(p); KV.update(kv)
    mm = np.memmap(p, np.uint8, 'r'); order = sorted(ts, key=lambda t: t[3])
    for a, b in zip(order, order[1:] + [[0, 0, 0, size - base]]):
        T[a[0]] = (mm, base + a[3], b[3] - a[3], tuple(a[1]), Q(a[2]))
from gguf import GGML_QUANT_SIZES
def raw(name):
    mm, off, _, ne, q = T[name]; bs, ts = GGML_QUANT_SIZES[q]; n = int(np.prod(ne)) // bs * ts
    return mm[off:off+n].reshape(*ne[:0:-1], ne[0] // bs * ts), q
def W(name, lo=None, hi=None):
    d, q = raw(name)
    return torch.from_numpy(np.array(dequantize(d[lo:hi], q), dtype=np.float32))

NK, NV, DH = 16, 32, 128
def untile(t, dim, d):            # inverse of llama.cpp's grouped -> tiled reorder of value heads
    s = list(t.shape); r = t.reshape(*s[:dim], NV // NK, NK, d, *s[dim+1:]).transpose(dim, dim + 1)
    return r.contiguous().reshape(s)

def layer_state(i):
    b = f'blk.{i}.'; s = {}
    for hf, g in (('attn', 'attn'), ('mlp', 'ffn')):
        di = W(b + f'hc_{g}_down_inject.weight')
        h = f'{hf}_hyper_connection.'
        s[h+'input_mix_weight_down.weight'], s[h+'block_inject_weight.weight'] = di[:256].clone(), di[256:].clone()
        s[h+'input_mix_weight_up.weight'] = W(b + f'hc_{g}_up.weight')
        s[h+'hc_norm.weight'] = W(b + f'hc_{g}_norm.weight') - 1
    s['mlp.gate.weight'] = W(b+'ffn_gate_inp.weight')
    s['mlp.shared_expert_gate.weight'] = W(b+'ffn_gate_inp_shexp.weight').reshape(1, -1)
    for p in ('gate', 'up', 'down'): s[f'mlp.shared_expert.{p}_proj.weight'] = W(b + f'ffn_{p}_shexp.weight')
    gu = torch.empty(256, 1024, 2048); dn = torch.empty(256, 2048, 512)
    for e in range(0, 256, 32):
        gu[e:e+32, :512] = W(b+'ffn_gate_exps.weight', e, e+32); gu[e:e+32, 512:] = W(b+'ffn_up_exps.weight', e, e+32)
        dn[e:e+32] = W(b+'ffn_down_exps.weight', e, e+32)
    s['mlp.experts.gate_up_proj'], s['mlp.experts.down_proj'] = gu, dn
    if b+'ssm_a' in T:
        a = 'linear_attn.'; qk = 2 * NK * DH; v = NV * DH
        qg = W(b+'attn_qkv_gate.weight')
        s[a+'in_proj_qkv.weight'] = torch.cat([qg[:qk], untile(qg[qk:qk+v], 0, DH)])
        s[a+'in_proj_z.weight'] = untile(qg[qk+v:], 0, DH)
        ba = W(b+'ssm_beta_alpha.weight')
        s[a+'in_proj_b.weight'], s[a+'in_proj_a.weight'] = untile(ba[:NV], 0, 1), untile(ba[NV:], 0, 1)
        c = W(b+'ssm_conv1d.weight'); s[a+'conv1d.weight'] = torch.cat([c[:qk], untile(c[qk:], 0, DH)]).unsqueeze(1)
        s[a+'dt_bias'] = untile(W(b+'ssm_dt.bias'), 0, 1); s[a+'A_log'] = untile(torch.log(-W(b+'ssm_a')), 0, 1)
        s[a+'norm.weight'] = W(b+'ssm_norm.weight'); s[a+'out_proj.weight'] = untile(W(b+'ssm_out.weight'), 1, DH)
    else:
        a = 'self_attn.'
        for hf, g in (('q_proj', 'attn_q'), ('k_proj', 'attn_k'), ('v_proj', 'attn_v'), ('o_proj', 'attn_output')):
            s[a+hf+'.weight'] = W(b+g+'.weight')
        s[a+'q_norm.weight'], s[a+'k_norm.weight'] = W(b+'attn_q_norm.weight') - 1, W(b+'attn_k_norm.weight') - 1
        s[a+'indexer.index_qk_proj.weight'] = torch.cat([W(b+'indexer.q_proj.weight'), W(b+'indexer.k_proj.weight')])
        for x in 'qk': s[a+f'indexer.{x}_layernorm.weight'] = W(b+f'indexer.{x}_norm.weight') - 1
    if b+'ple_key.weight' in T:
        a = 'ple.'
        s[a+'key_proj.weight'], s[a+'value_proj.weight'] = W(b+'ple_key.weight'), W(b+'ple_value.weight')
        for x in ('key', 'query', 'conv'): s[a+f'norm_{x}.weight'] = W(b+f'ple_norm_{x}.weight') - 1
        s[a+'conv1d.weight'] = W(b+'ple_conv1d.weight').unsqueeze(1)
    return s

class Table(torch.nn.Module):     # the n-gram table, rows dequantized on demand
    def __init__(self): super().__init__(); self.weight = torch.zeros(1)
    def forward(self, ids):
        d, q = raw('per_layer_token_embd.weight'); i = ids.reshape(-1).numpy()
        return torch.from_numpy(np.array(dequantize(np.array(d[i]), q), np.float32)).reshape(*ids.shape, -1)

cfg = Qwen4MoeTextConfig(**json.load(open(cfg_path))['text_config']); cfg._attn_implementation = 'eager'
hidden = []
def build(cls, state, *a):
    with torch.device('meta'): m = cls(*a)
    if getattr(m, 'ple', None) is not None:
        ng = m.ple.ple_embedding
        # the hash constants: compute them with the official code, off meta, and check them against the GGUF's
        mult = M._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed)
        assert mult.tolist() == KV['qwen4exp.ple.layer_multipliers'], 'ple multipliers differ'
        assert ng.head_vocab_sizes == KV['qwen4exp.ple.head_vocab_sizes'] and ng.head_offsets == KV['qwen4exp.ple.head_offsets']
        ng.layer_multipliers = mult
        ng.ngram_heads_vocab_sizes = torch.tensor(ng.head_vocab_sizes); ng.ngram_heads_offsets = torch.tensor(ng.head_offsets)
        ng.ngram_embedding = Table()
    want = {k for k, v in m.named_parameters()}
    assert want == set(state), (want ^ set(state))
    r = m.load_state_dict(state, strict=False, assign=True); assert not r.unexpected_keys, r
    left = [k for k, v in list(m.named_parameters()) + list(m.named_buffers()) if v.device.type == 'meta']; assert not left, left
    return m.eval()
class Lazy(torch.nn.Module):
    def __init__(self, i): super().__init__(); self.i = i
    def forward(self, h, **kw):
        t = time.time(); m = build(M.Qwen4MoeTextDecoderLayer, layer_state(self.i), cfg, self.i); t1 = time.time()
        h = m(h, **kw); hidden.append(h[0].numpy().copy())
        print(f'layer {self.i:2d} {m.layer_type:17s} load {t1-t:5.1f}s run {time.time()-t1:5.1f}s  |h| {h.norm():.4f} finite={bool(h.isfinite().all())}', flush=True)
        return h
with torch.device('meta'): model = M.Qwen4MoeTextModel(cfg)
model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(cfg)
model.layers = torch.nn.ModuleList(Lazy(i) for i in range(n_layers))
model.hyper_connection_mixer = build(M.Qwen4MoeTextGatedResidual, {'input_mix_weight_down.weight': W('output_hc_down.weight'),
    'input_mix_weight_up.weight': W('output_hc_up.weight'), 'hc_norm.weight': W('output_hc_norm.weight') - 1}, cfg, False)
ids = torch.tensor([Tokenizer.from_file(tok_path).encode(prompt, add_special_tokens=False).ids]); print('ids', ids.tolist())
d, q = raw('token_embd.weight'); emb = torch.from_numpy(np.array(dequantize(np.array(d[ids[0].numpy()]), q), np.float32))[None]
h = model(inputs_embeds=emb, ple_input_ids=ids, use_cache=False).last_hidden_state
res = dict(ids=ids.numpy(), hidden=np.stack(hidden))
if n_layers == 40:
    logits = h[0] @ W('output.weight').T; res.update(final=h[0].numpy(), logits=logits.numpy())
    tk = Tokenizer.from_file(tok_path)
    for pos in range(ids.shape[1]):
        v, i = logits[pos].topk(5); print(pos, repr(tk.decode([int(ids[0, pos])])), '->', [(repr(tk.decode([int(x)])), round(float(y), 3)) for x, y in zip(i, v)])
np.savez(out, **res)

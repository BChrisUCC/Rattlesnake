#!/usr/bin/env python3
"""Runs the OFFICIAL transformers Qwen4-MoE forward pass over many prompts, layer by layer, on the dequantized GGUF weights
(FP32, CPU). Test-only reference, never linked into the engine. The model code is transformers' own, only weight loading
is ours. All prompts share each layer's weights, and experts are unpacked when they are used, so it needs about 3 GB.

Usage: qwen4_golden.py SHARD1 SHARD2 CONFIG_JSON PROMPTS_JSON OUT_FOLDER [LAYERS]
Writes, for all prompts one after another, in FP32: hidden_NN.bin (tokens x 8192, after layer NN), final.bin (tokens x 2048),
top.npz (the five best logits of each position, and the log-probability of the token that follows), last.npz (all logits
of each prompt's last position), and parts_NN.npz (the input and output of each sublayer, for the prompts in DETAIL).
With LAST_ONLY=1 only the newest hidden_NN.bin stays.
With ROUTER=1, in a folder that has all hidden_NN.bin, it writes only what the official routers say: router_NN.bin (all scores of
each token) and chosen_NN.bin (the experts, 16 bits each). Each layer starts from the saved state before it, and no expert runs.
It goes on after the last layer that has a parts_NN.npz, and starts itself anew when it holds too much memory.
"""
import json, os, sys, threading, time
import numpy as np, torch
sys.path.insert(0, os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'probe'))
from gguf_inventory import read
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

shard1, shard2, cfg_path, prompts_path, out = sys.argv[1:6]
n_layers = int(sys.argv[6]) if len(sys.argv) > 6 else 40
DETAIL = ('capitals', 'chat turns', 'two texts')
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get('THREADS', 4)))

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

class Experts:                    # looks like a tensor of all experts, and unpacks the one that is asked for
    def __init__(self, *names): self.names = names
    def __getitem__(self, e): return torch.cat([W(n, int(e), int(e) + 1)[0] for n in self.names])

cfg = Qwen4MoeTextConfig(**json.load(open(cfg_path))['text_config']); cfg._attn_implementation = 'eager'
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
    if hasattr(m, 'mlp'):
        x = m.mlp.experts; b = f'blk.{a[1]}.ffn_'; del x._parameters['gate_up_proj'], x._parameters['down_proj']
        x.gate_up_proj, x.down_proj = Experts(b+'gate_exps.weight', b+'up_exps.weight'), Experts(b+'down_exps.weight')
    want = {k for k, v in m.named_parameters()}
    assert want == set(state), (want ^ set(state))
    r = m.load_state_dict(state, strict=False, assign=True); assert not r.unexpected_keys, r
    left = [k for k, v in list(m.named_parameters()) + list(m.named_buffers()) if v.device.type == 'meta']; assert not left, left
    return m.eval()

class Together(torch.nn.Module):  # runs the official MoE block once for all prompts, which each call it from a thread of their own
    def __init__(self, mlp, count):
        super().__init__(); self.mlp, self.inputs, self.barrier = mlp, {}, threading.Barrier(count, self.run)
    def run(self):
        with torch.no_grad(): y = self.mlp(torch.cat([self.inputs[k] for k in sorted(self.inputs)], 1))
        self.outputs = dict(zip(sorted(self.inputs), y.split([self.inputs[k].shape[1] for k in sorted(self.inputs)], 1)))
    def forward(self, x):
        k = threading.current_thread().number; self.inputs[k] = x; turn.release(); self.barrier.wait(); turn.acquire(); return self.outputs[k]
turn = threading.Semaphore(int(os.environ.get('AT_ONCE', 4)))   # how many prompts compute at a time, which bounds the memory

prompts = json.load(open(prompts_path)); os.makedirs(out, exist_ok=True)
ids = [torch.tensor([p['ids']]) for p in prompts]
d, q = raw('token_embd.weight')
hidden = [torch.from_numpy(np.array(dequantize(np.array(d[i[0].numpy()]), q), np.float32))[None] for i in ids]
rotary = M.Qwen4MoeTextRotaryEmbedding(cfg)
where = [rotary(h, torch.arange(h.shape[1]).view(1, 1, -1).expand(3, 1, -1)) for h in hidden]
masks = [create_compression_mask(config=cfg, inputs_embeds=h, attention_mask=None) for h in hidden]
hidden = [h.repeat(1, 1, cfg.hc_count) for h in hidden]
def save(name, parts):
    with open(os.path.join(out, name), 'wb') as f:
        for p in parts: f.write(p[0].numpy().astype('<f4').tobytes())
if os.environ.get('ROUTER'):
    class Gate(torch.nn.Module):  # only the router of the official block. What it gives on isn't used.
        def __init__(self, gate): super().__init__(); self.gate = gate
        def forward(self, x): self.logits, _, self.chosen = self.gate(x.view(-1, x.shape[-1])); return torch.zeros_like(x)
    ends = np.cumsum([i.shape[1] for i in ids])
    for n in range(n_layers):
        m = build(M.Qwen4MoeTextDecoderLayer, layer_state(n), cfg, n); m.mlp = Gate(m.mlp.gate); scores, picks = [], []
        if n:
            saved = np.memmap(os.path.join(out, f'hidden_{n - 1:02d}.bin'), '<f4', 'r').reshape(-1, cfg.hc_count * cfg.hidden_size)
            assert len(saved) == ends[-1], 'the folder has the outputs of other prompts'
            hidden = [torch.from_numpy(np.array(saved[e - i.shape[1]:e]))[None] for i, e in zip(ids, ends)]
        for k, h in enumerate(hidden):
            m(h, position_embeddings=where[k], attention_mask=masks[k], conv_mask=None, cache=None, ple_input_ids=ids[k])
            scores.append(m.mlp.logits[None]); picks.append(m.mlp.chosen.numpy().astype('<u2').tobytes())
        save(f'router_{n:02d}.bin', scores)
        with open(os.path.join(out, f'chosen_{n:02d}.bin'), 'wb') as f: f.write(b''.join(picks))
        print(f'router {n:2d}', flush=True)
    sys.exit()
done = 0
while os.path.exists(os.path.join(out, f'parts_{done:02d}.npz')): done += 1
if done:
    saved = np.memmap(os.path.join(out, f'hidden_{done - 1:02d}.bin'), '<f4', 'r').reshape(-1, cfg.hc_count * cfg.hidden_size)
    ends = np.cumsum([i.shape[1] for i in ids]); assert len(saved) == ends[-1], 'the folder has the outputs of other prompts'
    hidden = [torch.from_numpy(np.array(saved[e - i.shape[1]:e]))[None] for i, e in zip(ids, ends)]
def held(): return int(next(l for l in open('/proc/self/status') if l.startswith('RssAnon')).split()[1]) >> 10
for n in range(done, n_layers):
    t = time.time(); m = build(M.Qwen4MoeTextDecoderLayer, layer_state(n), cfg, n); parts = {}
    def keep(part):
        def hook(_, a, kw, r):
            name = prompts[threading.current_thread().number]['name']
            if name in DETAIL:
                x = a[0] if a else kw['hidden_states']; parts[f'{name}/{part}/in'] = x[0].numpy().copy()
                r = r if isinstance(r, tuple) else (r,)
                parts[f'{name}/{part}/out'] = r[0][0].numpy().copy()
                if part.startswith('hc'): parts[f'{name}/{part}/inject'] = r[2][0].numpy().copy()
        return hook
    ple = getattr(m, 'ple', None)
    for part, sub in (('hc_attn', m.attn_hyper_connection), ('hc_ffn', m.mlp_hyper_connection), ('ple', ple),
                      ('mixer', getattr(m, 'linear_attn', None) or getattr(m, 'self_attn', None))):
        if sub is not None: sub.register_forward_hook(keep(part), with_kwargs=True)
    m.mlp = Together(m.mlp, len(prompts)); m.mlp.register_forward_hook(keep('ffn'), with_kwargs=True); failed = []
    def work(k):
        try:
            with turn, torch.no_grad():
                hidden[k] = m(hidden[k], position_embeddings=where[k], attention_mask=masks[k], conv_mask=None, cache=None, ple_input_ids=ids[k])
            assert bool(hidden[k].isfinite().all()), (n, k)
        except BaseException as e: failed.append(e); m.mlp.barrier.abort()
    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(prompts))]
    for k, x in enumerate(threads): x.number = k; x.start()
    for x in threads: x.join()
    if failed: raise failed[0]
    save(f'hidden_{n:02d}.bin', hidden)
    np.savez(os.path.join(out, 'unfinished.npz'), **parts); os.replace(os.path.join(out, 'unfinished.npz'), os.path.join(out, f'parts_{n:02d}.npz'))
    if os.environ.get('LAST_ONLY') and n: os.remove(os.path.join(out, f'hidden_{n - 1:02d}.bin'))
    print(f'layer {n:2d} {m.layer_type:17s} {time.time()-t:6.1f}s  |h| {hidden[0].norm():.4f}  {held()} MB', flush=True)
    if held() > int(os.environ.get('RESTART_AT', 1500)): os.execv(sys.executable, [sys.executable, '-u', *sys.argv])
if n_layers == 40:
    mixer = build(M.Qwen4MoeTextGatedResidual, {'input_mix_weight_down.weight': W('output_hc_down.weight'),
        'input_mix_weight_up.weight': W('output_hc_up.weight'), 'hc_norm.weight': W('output_hc_norm.weight') - 1}, cfg, False)
    final = [mixer(h) for h in hidden]; save('final.bin', final)
    h = torch.cat([f[0] for f in final]); total = len(h)
    best_v, best_i = torch.full((total, 5), -torch.inf), torch.zeros(total, 5, dtype=torch.long)
    logsum, chosen = torch.full((total,), -torch.inf), torch.full((total,), torch.nan)
    following = torch.cat([torch.cat([i[0, 1:], torch.tensor([-1])]) for i in ids])
    ends = np.cumsum([i.shape[1] for i in ids]) - 1; last = []
    for a in range(0, cfg.vocab_size, 16384):
        part = h @ W('output.weight', a, min(a + 16384, cfg.vocab_size)).T
        v, i = torch.cat([best_v, part], 1).topk(5); best_i = torch.cat([best_i, torch.arange(a, a + part.shape[1]).expand(total, -1)], 1).gather(1, i); best_v = v
        logsum = torch.logaddexp(logsum, part.logsumexp(1)); here = (following >= a) & (following < a + part.shape[1])
        chosen[here] = part[here, following[here] - a]; last.append(part[ends].numpy().copy())
    np.savez(os.path.join(out, 'top.npz'), values=best_v.numpy(), tokens=best_i.numpy(), logprob=(chosen - logsum).numpy())
    np.savez(os.path.join(out, 'last.npz'), logits=np.concatenate(last, 1))

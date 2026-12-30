#!/usr/bin/env python3
"""tools/convert_lora.py FOLDER_OR_SAFETENSORS OUT.gguf: turns a LoRA adapter in PEFT's form for Qwen4, NemoChonk or Muse Glimmer into the GGUF file that `--lora` takes, and llama.cpp.
It needs only numpy, neither the model nor its config. What it can't turn is refused by name, so nothing is left out in silence.
PEFT keeps an adapter for Qwen4's joined experts as two matrices: A has the rows expert * rank + r, but B the columns r * experts + expert.
nokeepai's `q4lora` files work too, but they change nokeepai's own model, not Qwen's."""
import json, math, os, re, struct, sys
import numpy as np

BLOCKS = r'(?:language_model\.model|model\.language_model|language_model|model)\.layers\.(\d+)\.'
# The names in the model of each kind of adapter, by the name in Hugging Face's or vLLM's model.
NAMES = {
    'qwen4exp': {'linear_attn.out_proj': 'ssm_out', 'linear_attn.in_proj_qkv': 'attn_qkv', 'linear_attn.in_proj_z': 'attn_gate', 'linear_attn.in_proj_b': 'ssm_beta', 'linear_attn.in_proj_a': 'ssm_alpha',
                 'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output', 'mlp.experts': 'ffn_down_exps',
                 'mlp.shared_expert.gate_proj': 'ffn_gate_shexp', 'mlp.shared_expert.up_proj': 'ffn_up_shexp', 'mlp.shared_expert.down_proj': 'ffn_down_shexp'},
    'nemochonk': {'self_attn.o_proj': 'attn_output', 'mlp.routed_expert_up_proj': 'ffn_latent_up', 'mlp.shared_experts.w2': 'ffn_down_shexp'},
    # Queries and keys are in another order there, so they would need more than a name.
    'muse-glimmer': {'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output', 'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down'},
}
TYPES = {'F32': '<f4', 'F16': '<f2', 'F64': '<f8'}

# Qwen4's recurrent layers have 16 key heads of 128 numbers, and for each of them the same number of value heads. Hugging Face's model has those of a key head
# next to each other, but in the model's file the value heads take turns with the key heads.
KEY_HEADS, HEAD = 16, 128

def turned(module, count, size):
    """Where each number comes from, of `count` that value heads with `size` of them have."""
    if count % (KEY_HEADS * size): stop(f'{module} has {count} numbers for its value heads, which this program does not know')
    return np.arange(count).reshape(KEY_HEADS, -1, size).swapaxes(0, 1).ravel()

def stop(why): sys.exit(f'convert_lora.py: {why}')

def tensors_of(path):
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        if length > min(size - 8, 100 << 20): stop(f'{path} is no sound safetensors file')
        head = json.loads(f.read(length)); more = head.pop('__metadata__', {}); out = {}
        for name, own in head.items():
            begin, end = own['data_offsets']; f.seek(8 + length + begin); data = f.read(end - begin)
            if own['dtype'] == 'BF16': values = (np.frombuffer(data, '<u2').astype('<u4') << 16).view('<f4')
            elif own['dtype'] in TYPES: values = np.frombuffer(data, TYPES[own['dtype']]).astype('<f4')
            else: stop(f'{name} is in the format {own["dtype"]}')
            out[name] = values.reshape(own['shape'])
            if not np.isfinite(out[name]).all(): stop(f'{name} has a number that is not finite')
    return out, more

def kind_of(base, names):
    low = base.lower()
    for word, kind in (('qwen4', 'qwen4exp'), ('nemochonk', 'nemochonk'), ('muse-glimmer', 'muse-glimmer')):
        if word in low: return kind
    stop(f'the adapter is for {base or "an unnamed model"}, and this program knows Qwen4, NemoChonk and Muse Glimmer')

def factor_of(config, module, rank):
    """PEFT's rule: alpha / r, or alpha / sqrt(r), where a pattern can give a module its own r and alpha."""
    def own(patterns, usual):
        for pattern, value in (patterns or {}).items():
            if re.fullmatch(rf'(.*\.)?({pattern})', module): return value
        return usual
    r, alpha = own(config.get('rank_pattern'), config['r']), own(config.get('alpha_pattern'), config['lora_alpha'])
    if r != rank: stop(f'{module} has the rank {rank}, but the config says {r}')
    return alpha / math.sqrt(r) if config.get('use_rslora') else alpha / r

def main(source, out):
    path = os.path.join(source, 'adapter_model.safetensors') if os.path.isdir(source) else source
    tensors, more = tensors_of(path); config = {}
    if 'q4lora' in more:
        own = json.loads(more['q4lora']); kind = 'qwen4exp'; targets = {tuple(v) for v in own['target_ranks'].values()}
        factors = {alpha / r for r, alpha in targets}
        if len(factors) != 1: stop('its parts have different factors, which this program does not know for this form')
        q4 = factors.pop(); print(f'note: it changes {own["base"]}, not the normal model')
    else:
        config = json.load(open(os.path.join(os.path.dirname(path), 'adapter_config.json'))); kind = kind_of(config.get('base_model_name_or_path') or '', tensors)
        if config.get('peft_type') != 'LORA': stop(f'it is of the kind {config.get("peft_type")}, not LoRA')
        for key in ('use_dora', 'fan_in_fan_out', 'lora_bias', 'modules_to_save', 'layer_replication', 'alora_invocation_tokens', 'trainable_token_indices'):
            if config.get(key): stop(f'it uses {key}, which this program does not know')
        if config.get('bias', 'none') != 'none': stop('it changes biases, which this program does not know')
    halves = {}
    for name, values in tensors.items():
        m = re.fullmatch(r'(.*)\.lora_([AB])(?:\.default)?(?:\.weight)?', name)
        if not m: stop(f'{name} is no part of a LoRA pair')
        halves.setdefault(m[1], {})[m[2]] = values
    made = {}
    for module, own in sorted(halves.items()):
        if set(own) != {'A', 'B'}: stop(f'{module} has only one half')
        a, b = own['A'], own['B']; m = re.fullmatch(r'(?:base_model\.model\.)?' + BLOCKS + r'(.+)', module); what = m and NAMES[kind].get(m[2])
        if not what: stop(f'{module} is a part that this program does not know')
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]: stop(f'{module} has the shapes {a.shape} and {b.shape}')
        rank = a.shape[0]
        if what.endswith('_exps'):
            parameters = config.get('target_parameters') or []
            if not parameters or not all(own.endswith('experts.down_proj') for own in parameters): stop(f'{module} changes other matrices of the experts than down_proj: {parameters[:3]}')
            rank = config['r']; experts, rest = divmod(a.shape[0], rank)
            if rest or experts < 2: stop(f'{module} has {a.shape[0]} rows, which is no whole number of experts at the rank {rank}')
            a, b = a.reshape(experts, rank, -1), b.reshape(-1, rank, experts).transpose(2, 0, 1)
        if kind == 'qwen4exp' and '.linear_attn.' in module:
            if what == 'ssm_out': a = a[:, turned(module, a.shape[1], HEAD)]
            elif what == 'attn_gate': b = b[turned(module, len(b), HEAD)]
            elif what in ('ssm_alpha', 'ssm_beta'): b = b[turned(module, len(b), 1)]
            else: keys = 2 * KEY_HEADS * HEAD; b = np.concatenate([b[:keys], b[keys:][turned(module, len(b) - keys, HEAD)]])
        factor = q4 if 'q4lora' in more else factor_of(config, module, rank)
        name = f'blk.{int(m[1])}.{what}.weight'
        if name in made: stop(f'two parts of it change {name}')
        made[name] = (a, (b * np.float32(factor)).astype('<f4'))
    # The model's file has some matrices joined, one's rows after the other's, and so has to be what is added to them. llama.cpp doesn't take the parts.
    for whole, first, second, sizes in (('attn_qkv_gate', 'attn_qkv', 'attn_gate', (2, 1)), ('ssm_beta_alpha', 'ssm_beta', 'ssm_alpha', (1, 1))) if kind == 'qwen4exp' else ():
        for layer in sorted({name.split('.')[1] for name in made if name.split('.')[2] in (first, second)}, key=int):
            own = [made.pop(f'blk.{layer}.{part}.weight', None) for part in (first, second)]
            unit = next(pair[1].shape[0] // size for pair, size in zip(own, sizes) if pair)
            if any(pair and pair[1].shape[0] != unit * size for pair, size in zip(own, sizes)): stop(f'layer {layer} has parts of {whole} that do not fit together')
            columns = next(pair[0].shape[1] for pair in own if pair); ranks = [pair[0].shape[0] if pair else 0 for pair in own]
            b = np.zeros((unit * sum(sizes), sum(ranks)), '<f4')
            if own[0]: b[:unit * sizes[0], :ranks[0]] = own[0][1]
            if own[1]: b[unit * sizes[0]:, ranks[0]:] = own[1][1]
            made[f'blk.{layer}.{whole}.weight'] = (np.concatenate([pair[0] if pair else np.zeros((0, columns), '<f4') for pair in own]), b)
    # The factors are already in B, so there is no alpha.
    text = lambda x: struct.pack('<Q', len(x.encode())) + x.encode(); pairs = [('general.type', 'adapter'), ('general.architecture', kind), ('adapter.type', 'lora')]
    all_ = [(f'{name}.lora_{half}', values) for name, own in made.items() for half, values in zip('ab', own)]
    head = b'GGUF' + struct.pack('<IQQ', 3, len(all_), len(pairs) + 1) + b''.join(text(k) + struct.pack('<I', 8) + text(v) for k, v in pairs) + text('adapter.lora.alpha') + struct.pack('<If', 6, 0.0)
    place = 0
    for name, values in all_:
        head += text(name) + struct.pack(f'<I{values.ndim}QIQ', values.ndim, *values.shape[::-1], 0, place); place += -(-values.nbytes // 32) * 32
    with open(out, 'xb') as f:
        f.write(head + bytes(-len(head) % 32))
        for _, values in all_: data = np.ascontiguousarray(values, '<f4').tobytes(); f.write(data + bytes(-len(data) % 32))
    ranks = sorted({own[1].shape[-1] for own in made.values()})
    print(f'{out}: {len(made)} matrices of {kind}, rank {ranks[0]}{f" to {ranks[-1]}" if len(ranks) > 1 else ""}, {os.path.getsize(out) / 1e6:.1f} MB')

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

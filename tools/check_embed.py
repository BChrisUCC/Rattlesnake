#!/usr/bin/env python3
"""Compares engine/embed with the official code of Qwen3 (transformers), with the same weights, unpacked from the GGUF file.
Usage: ref/.venv/bin/python tools/check_embed.py PROGRAM MODEL TOKENIZER.json [CARD...]
PROGRAM is bazel-bin/tests/embed/vectors. TOKENIZER.json is the official tokenizer's file. Without cards, it checks the processor."""
import os, subprocess, sys, tempfile
import numpy as np, torch
sys.path.insert(0, '/mnt/Stuff/llama.cpp/gguf-py')
import gguf
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3Model

NAMES = {'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj', 'attn_q_norm': 'self_attn.q_norm',
    'attn_k_norm': 'self_attn.k_norm', 'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'}
ASK = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    '<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {}\n<Document>: {}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
TEXTS = ['What is the capital of China?', 'The capital of China is Beijing.', 'Gravity pulls masses together, and it keeps the planets on their orbits.', 'x', "It's 12,345 o'clock — don't\n\n  panic!\tOK...",
    'Größe, naïve café, हिन्दी में लिखा, 日本語のテキスト, العربية, x\u0301 \U0001f600👍🏽', 'def f(x):\n    return x ** 2  # square\n' * 20, 'The sea was calm. ' * 300]

def main():
    program, path, words, *cards = sys.argv[1:]
    reader = gguf.GGUFReader(path); tensors = {t.name: t for t in reader.tensors}
    get = lambda key: reader.fields['qwen3.' + key].contents()
    config = Qwen3Config(vocab_size=int(tensors['token_embd.weight'].shape[1]), hidden_size=get('embedding_length'), intermediate_size=get('feed_forward_length'), num_hidden_layers=get('block_count'),
        num_attention_heads=get('attention.head_count'), num_key_value_heads=get('attention.head_count_kv'), head_dim=get('attention.key_length'), max_position_embeddings=get('context_length'),
        rms_norm_eps=get('attention.layer_norm_rms_epsilon'), rope_parameters={'rope_type': 'default', 'rope_theta': get('rope.freq_base')}, attn_implementation='eager')
    def weights(name): own = tensors[name]; return torch.from_numpy(np.array(gguf.quants.dequantize(own.data, own.tensor_type), np.float32))
    state = {'embed_tokens.weight': weights('token_embd.weight'), 'norm.weight': weights('output_norm.weight')}
    for name in tensors:
        if name.startswith('blk.'): _, block, part, _ = name.split('.'); state[f'layers.{block}.{NAMES[part]}.weight'] = weights(name)
    with torch.device('meta'): model = Qwen3Model(config)
    model = model.to_empty(device='cpu').float()
    model.rotary_emb.__init__(config=config)
    model.load_state_dict(state); model.eval()
    ranks = 'cls.output.weight' in tensors; tokenizer = Tokenizer.from_file(words); failed = 0
    ids = [tokenizer.encode(ASK.format(TEXTS[0], text), add_special_tokens=False).ids for text in TEXTS[1:]] if ranks else [tokenizer.encode(text, add_special_tokens=False).ids + [151643] for text in TEXTS]
    wanted = []
    with torch.no_grad():
        for own in ids:
            last = model(torch.tensor([own])).last_hidden_state[0, -1]
            wanted.append((torch.softmax(weights('cls.output.weight') @ last, 0)[:1] if ranks else last / last.norm()).numpy())
    with tempfile.TemporaryDirectory() as tmp:
        texts, out = os.path.join(tmp, 'texts'), os.path.join(tmp, 'out')
        open(texts, 'w').write('\0'.join(TEXTS))
        for card in cards or [None]:
            print('card', card, subprocess.run([program, path, texts, out, *([card] if card else [])], capture_output=True, text=True, check=True).stdout.strip())
            for text, own, ours, right in zip(TEXTS[ranks:], ids, open(out).read().splitlines(), wanted):
                tokens, values = (part.split() for part in ours.split('\t'))
                same = [int(token) for token in tokens] == own; values = np.array(values, np.float32); off = float(np.abs(values - right).max())
                good = same and off < 2e-5; failed += not good
                print('ok: ' if good else 'BAD:', repr(text[:30]), len(own), 'tokens', '' if same else 'OTHER TOKENS', f'largest difference {off:.1e}', f'score {right[0]:.4f}' if ranks else f'cosine {float(values @ right):.8f}')
    sys.exit(1 if failed else 0)
main()

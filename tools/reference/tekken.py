# The pattern is copied from llama.cpp (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.
"""NemoChonk's tokenizer in tiktoken, which mistral_common's Tekkenizer is built on. The vocabulary comes from the GGUF, and the
pattern from llama.cpp's notes on `tekken-num3`, since the official tekken.json isn't on this machine."""
import os, sys
import tiktoken
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'probe'))
from gguf_inventory import read
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
           r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
CONTROLS = ['<unk>', '<s>', '</s>', '[INST]', '[/INST]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]', '[TOOL_CALLS]', '[IMG]', '<pad>',
            '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]', '[ARGS]', '[THINK]', '[/THINK]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]', '<SPECIAL_20>']
def load(shard):
    _, kv, *_ = read(shard); texts, kinds = kv['tokenizer.ggml.tokens'], kv['tokenizer.ggml.token_type']
    assert kv['tokenizer.ggml.pre'] == 'tekken-num3'
    chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); byte_of = {chr(b): b for b in chars}
    byte_of.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in chars)})
    ranks = {bytes(byte_of[c] for c in t): i for i, (t, k) in enumerate(zip(texts, kinds)) if k == 1}
    special = {t: i for i, (t, k) in enumerate(zip(texts, kinds)) if k == 3}
    encoding = tiktoken.Encoding('tekken', pat_str=PATTERN, mergeable_ranks=ranks, special_tokens=special); encoding.template = kv['tokenizer.chat_template']
    return encoding

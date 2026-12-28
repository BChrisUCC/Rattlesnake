# GPT-4o's splitting pattern is from tiktoken (MIT, OpenAI and Shantanu Jain), see THIRD_PARTY_NOTICES.md.
"""The reference tokenizer for Muse Glimmer, from the vocabulary and the merges in its GGUF: an independent BPE with GPT-4o's splitting
pattern. inkling2 has ignore_merges, so a piece that is a whole token stays one. Used by check_tokenizer.py and the golden prompts."""
import os, sys
import regex as re_mod
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'probe')); import gguf_inventory

def load(model):
    kv = gguf_inventory.read(model)[1]; toks, ttypes = kv['tokenizer.ggml.tokens'], kv['tokenizer.ggml.token_type']
    chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    byte_of = {chr(b): b for b in chars}
    byte_of.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in chars)})
    # Build tiktoken mergeable_ranks from GGUF merges (and base bytes). Note: inkling2 has ignore_merges=True,
    # meaning exact piece matches in vocab take precedence, and BPE merges follow merge rank order.
    raw_bytes = {}
    specials = {}
    for idx, (tok, tt) in enumerate(zip(toks, ttypes)):
        if tt == 1:
            raw_bytes[tok] = bytes(byte_of[c] for c in tok)
        elif tt == 3:
            specials[tok] = idx
    # For tiktoken, mergeable_ranks maps bytes -> rank. In inkling2, merge order is the GGUF merges list,
    # NOT token ID! So we build a reference BPE encoder matching llama.cpp / GGUF merges directly.
    GPT4O_PAT = re_mod.compile(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    vocab_id = {b: idx for idx, (tok, tt) in enumerate(zip(toks, ttypes)) if tt == 1 for b in (raw_bytes[tok],)}
    merge_rank = {}
    for r, m in enumerate(kv['tokenizer.ggml.merges']):
        a, b = m.split(' ')
        merge_rank[(raw_bytes[a], raw_bytes[b])] = r
    ctrl_pat = re_mod.compile('|'.join(re_mod.escape(k) for k in sorted(specials, key=len, reverse=True)))
    class Inkling2Ref:
        def _bpe(self, piece_bytes):
            if piece_bytes in vocab_id:
                return [vocab_id[piece_bytes]]
            parts = [bytes([b]) for b in piece_bytes]
            while len(parts) > 1:
                best_i, best_r = -1, 1 << 30
                for i in range(len(parts) - 1):
                    r = merge_rank.get((parts[i], parts[i + 1]))
                    if r is not None and r < best_r:
                        best_r, best_i = r, i
                if best_i < 0:
                    break
                parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
            return [vocab_id[p] for p in parts]
        def encode_ordinary(self, text):
            out = []
            for m in GPT4O_PAT.finditer(text):
                out.extend(self._bpe(m.group(0).encode('utf-8')))
            return out
        def encode(self, text, allowed_special='all'):
            out = []
            pos = 0
            for m in ctrl_pat.finditer(text):
                if m.start() > pos:
                    out.extend(self.encode_ordinary(text[pos:m.start()]))
                out.append(specials[m.group(0)])
                pos = m.end()
            if pos < len(text):
                out.extend(self.encode_ordinary(text[pos:]))
            return out
    official = Inkling2Ref(); official.template = kv['tokenizer.chat_template']; official.specials = specials
    official.text = lambda ids: b''.join(raw_bytes.get(toks[i], toks[i].encode()) for i in ids).decode(errors='replace')
    return official

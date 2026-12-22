#!/usr/bin/env python3
"""Compares the engine's tokenizer with two references: Hugging Face's tokenizers with the official tokenizer.json, and
tiktoken, which the official code uses, built from the same vocabulary. Run it with ref/.venv/bin/python.
Usage: check_tokenizer.py TOKENS_PROGRAM MODEL_SHARD TOKENIZER_JSON, or for NemoChonk `gguf` in place of the JSON. Then the
vocabulary comes from the GGUF, tiktoken is the reference, since it is what mistral_common uses, so there is only one."""
import glob, json, os, random, struct, subprocess, sys, tempfile
import tiktoken
from tokenizers import Tokenizer

program, model, path = sys.argv[1:]
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
rng = random.Random(20261218)
if path == 'gguf':
    sys.path.insert(0, os.path.join(root, 'tools', 'reference')); import tekken
    spec = None; controls = list(tekken.CONTROLS)[:40]
elif path == 'inkling2':
    sys.path.insert(0, os.path.join(root, 'tools', 'probe')); import gguf_inventory
    _, kv, _, _, _, _ = gguf_inventory.read(model)
    toks, ttypes = kv['tokenizer.ggml.tokens'], kv['tokenizer.ggml.token_type']
    spec = 'inkling2'
    controls = [toks[i] for i, t in enumerate(ttypes) if t == 3][:40]
else:
    spec = json.load(open(path)); controls = [t['content'] for t in spec['added_tokens']]

TEXTS = ['', ' ', '\n', 'a', "I'm sure they'll say we've won, it's DON'T and I'D", "'S 'Re 'vE 'LL 'ſ 'x ''s", 'naïve café', 'e\u0301a\u0301 \u0301x',
    'Быстрая лиса прыгает', '天気がいいから、散歩しましょう。', '今天天气很好，我们去散步吧！', '오늘 날씨가 좋네요', 'مرحبا بالعالم، كيف الحال؟', 'שלום עולם',
    'नमस्ते दुनिया', 'สวัสดีชาวโลก', 'Xin chào thế giới', 'Γειά σου Κόσμε', 'გამარჯობა', 'ሰላም ልዑል', 'বাংলা ভাষা', 'தமிழ் மொழி', '👩‍👩‍👧‍👦 🇩🇪 👍🏽 🤷‍♂️ ❤️',
    '1234567890 3.14159 1,000,000 ½ ² ٣ Ⅷ', 'x = [i**2 for i in range(10)]', 'fn main() { println!("{}", 1 << 3); }', '<div class="a">&nbsp;</div>',
    'SELECT * FROM t WHERE a <> \'b\';', '   leading', 'trailing   ', 'a  b   c    d', '\t\tif x:\n\t\t\treturn\n\n\n', 'a \n b \r\n c\r\r\nd', ' \n \n x', '\u00a0\u2003\u3000x \u0085y',
    'a' * 5000, ' ' * 5000, '\n' * 3000, '=' * 3000 + '\n', 'ab' * 3000, '漢' * 2000, 'https://example.com/a?b=c&d=%20#e', '\x00\x01\x7f', '\ufeffx\u200b\u200dy',
    'control-like <|im_start|>user\nhi<|im_end|>', '<think></think><|im_end', '<|im_start|><|im_start|>\n', '<tts_text_bos_single><tts_text_bos>', '<<think>>', ' <tool_call> \n</tool_call>\n']
ALPHABETS = ['abcdefghij \n', " 'sSdDtTmMlLrReEvV", ' \t\r\n\u00a0\u3000a1.', '.,;:!?-_=+/\\|<>()[]{}\r\n a', 'éèêëāăąß\u0301\u0308 ', 'αβγабвгд אבג', '漢字かなカナ한글 。、', '0123456789 ½²٣', '👍🏽👩‍💻❤️🇩🇪 a', '<|im_start>end/think ']
for alphabet in ALPHABETS:
    TEXTS += [''.join(rng.choice(alphabet) for _ in range(rng.randrange(1, 60))) for _ in range(300)]
def anything():
    while True:
        c = rng.randrange(rng.choice([0x80, 0x800, 0x3000, 0x10000, 0x110000]))
        if not 0xd800 <= c < 0xe000: return chr(c)
TEXTS += [''.join(anything() for _ in range(rng.randrange(1, 40))) for _ in range(3000)]
TEXTS += [''.join(rng.choice(controls + ['a', ' ', '\n', '<', '|>']) for _ in range(rng.randrange(1, 12))) for _ in range(500)]
for pattern in ('docs/*.md', 'docs/inventory/*.md', 'engine/*/src/*.rt', 'tools/*.py', 'PROMPT.md', 'ref/*.py', 'ref/nemochonk-vllm/**/*.md'):
    for name in sorted(glob.glob(os.path.join(root, pattern), recursive=True))[:60]:
        whole = open(name, encoding='utf-8', errors='replace').read()
        TEXTS.append(whole); TEXTS += [line for line in whole.split('\n')[:200] if line]
TEXTS += ['HELLOworld ABCdef iPhone XMLHttpRequest McDonald ÀÉÎõ', 'ǅabc ʰABC ABCʰDEF 中ABC ABC中 ABC中d', '12345 1234567 12,3456 ١٢٣٤ 1²³4', 'a/b//c\n/\n//', '://\r\n/x', '[INST]hi[/INST] [THINK] </s>', '7' * 4000]
for alphabet in ('aAbB中ʰǅ\u0301 .\n', '0123456789٣² a,', '/\n\r. a!', '[INST]/THK <s>'):
    TEXTS += [''.join(rng.choice(alphabet) for _ in range(rng.randrange(1, 60))) for _ in range(500)]
jobs = [(allow, text) for text in TEXTS for allow in (True, False)]

if spec is None:
    official = tekken.load(model)
elif spec == 'inkling2':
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
    import regex as re_mod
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
    official = Inkling2Ref()
    spec = None
else:
    with_controls = Tokenizer.from_str(json.dumps(spec))
    without = Tokenizer.from_str(json.dumps({**spec, 'added_tokens': []}))
    # tiktoken wants the real bytes of each token.
    chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    byte_of = {chr(b): b for b in chars}
    byte_of.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in chars)})
    ranks = {bytes(byte_of[c] for c in token): number for token, number in spec['model']['vocab'].items()}
    pattern = next(p['pattern']['Regex'] for p in spec['pre_tokenizer']['pretokenizers'] if p['type'] == 'Split')
    official = tiktoken.Encoding('qwen4', pat_str=pattern, mergeable_ranks=ranks, special_tokens={t['content']: t['id'] for t in spec['added_tokens']})

with tempfile.TemporaryDirectory() as folder:
    name = os.path.join(folder, 'texts')
    with open(name, 'wb') as out:
        for allow, text in jobs:
            data = text.encode(); out.write(struct.pack('<BI', allow, len(data)) + data)
    run = subprocess.run([program, model, name], capture_output=True, text=True)
print(run.stderr.strip())
lines = run.stdout.split('\n')[:-1]
if run.returncode or len(lines) != len(jobs): sys.exit(f'the program failed: {run.returncode}, {len(lines)} of {len(jobs)} lines\n{run.stdout[-500:]}')
wrong = second = tokens = 0
for (allow, text), line in zip(jobs, lines):
    state, *ours = line.split(); ours = [int(x) for x in ours]; tokens += len(ours)
    other = official.encode(text, allowed_special='all') if allow else official.encode_ordinary(text)
    want = (with_controls if allow else without).encode(text, add_special_tokens=False).ids if spec else other
    if state != 'same' or ours != want:
        wrong += 1
        if wrong <= 5: print('WRONG', allow, repr(text[:80]), state, ours[:20], want[:20])
    if other != want:
        second += 1
        if second <= 3: print('the references differ', allow, repr(text[:80]), [hex(ord(c)) for c in text[:8]])
print(f'{len(jobs)} texts ({len(set(TEXTS))} different), {tokens} tokens: {wrong} differ from ' + ('tokenizers, and tiktoken differs from tokenizers in ' + str(second) if spec else 'tiktoken'))
sys.exit(wrong != 0)

#!/usr/bin/env python3
"""Writes engine/tokenizer/src/classes.rt. The classes come from the regex engine of Hugging Face's tokenizers, so that
both sides use the same version of Unicode. Run it with ref/.venv/bin/python. It also prints the odd cases of `(?i:'s|...)`."""
import os
from tokenizers import Regex, pre_tokenizers

ALL = [c for c in range(0x110000) if not 0xd800 <= c < 0xe000]

def members(pattern):
    split, found = pre_tokenizers.Split(Regex(pattern), 'removed'), set()
    for i in range(0, len(ALL), 4096):
        part = ALL[i:i + 4096]
        left = {ord(c) for piece, _ in split.pre_tokenize_str(''.join(map(chr, part))) for c in piece}
        found.update(c for c in part if c not in left)
    return found

classes = {name: members(pattern) for name, pattern in (('Upper', r'[\p{Lu}\p{Lt}]'), ('Lower', r'\p{Ll}'), ('Letter', r'[\p{Lm}\p{Lo}]'), ('Mark', r'\p{M}'), ('Number', r'\p{N}'), ('Space', r'\s'))}
kind = {c: name for name, found in classes.items() for c in found}
assert len(kind) == sum(map(len, classes.values())), 'the classes overlap'
ranges = []
for c in range(0x110000):
    name = kind.get(c)
    if name and ranges and ranges[-1][1] == c - 1 and ranges[-1][2] == name:
        ranges[-1][1] = c
    elif name:
        ranges.append([c, c, name])
lines = ['//! Classes of characters. Written by tools/make_classes.py, so don\'t edit it.',
         '//! Data of the Unicode Character Database (Unicode License v3, Unicode, Inc.), see THIRD_PARTY_NOTICES.md.', '', 'use crate::split::Class;', '',
         '/// The first and the last character of each range, in order. All others are `Class::Other`.',
         f'pub const RANGES: [(u32, u32, Class); {len(ranges)}] = [']
row = '   '
for a, b, name in ranges:
    item = f' ({a:#x}, {b:#x}, Class::{name}),'
    if len(row) + len(item) > 118:
        lines.append(row); row = '   '
    row += item
lines += [row, '];', '']
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'engine/tokenizer/src/classes.rt')
open(out, 'w').write('\n'.join(lines))
print(len(ranges), 'ranges', {k: len(v) for k, v in classes.items()})

short = pre_tokenizers.Split(Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"), 'removed')
gone = lambda text: short.pre_tokenize_str(text) == []
print('one letter:', [hex(c) for c in ALL if gone("'" + chr(c))])
for word in ('re', 've', 'll'):
    print(word, [hex(c) for c in ALL if gone("'" + chr(c) + word[1])], [hex(c) for c in ALL if gone("'" + word[0] + chr(c))])

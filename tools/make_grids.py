#!/usr/bin/env python3
"""Writes the tables of the IQ formats, engine/kernels/src/grids.rt and engine/gpu/shim/grids.h, from the packed ones in gguf-py.
Usage: ref/.venv/bin/python tools/make_grids.py [GGUF_PY_FOLDER]"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '/mnt/Stuff/llama.cpp/gguf-py')
from gguf import quants
NOTE = '// Written by tools/make_grids.py. Each entry has the sizes of 8 (or 4) neighbouring weights as bytes, the first one lowest.\n'
NOTE += '// Tables from llama.cpp\'s gguf-py (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.\n'
rust, card = '//! The tables of the IQ formats.\n' + NOTE, NOTE + '#pragma once\n#include <stdint.h>\n'
for name, one in (('IQ1', quants.IQ1_S), ('IQ2_XXS', quants.IQ2_XXS), ('IQ2_XS', quants.IQ2_XS), ('IQ2_S', quants.IQ2_S), ('IQ3_XXS', quants.IQ3_XXS), ('IQ3_S', quants.IQ3_S)):
    one.init_grid(); grid = one.grid.reshape(one.grid_shape).astype(np.int8); wide = grid.shape[1]; bits = 8 * wide
    values = np.ascontiguousarray(grid).view(f'<u{wide}').reshape(-1)
    lines = lambda end: ''.join('    ' + ' '.join(f'0x{int(v):0{2 * wide}x}{end},' for v in values[i:i + 48 // wide]) + '\n' for i in range(0, len(values), 48 // wide))
    rust += f'\npub const {name}: [u{bits}; {len(values)}] = [\n{lines("")}];\n'
    card += f'\nstatic const __device__ uint{bits}_t {name}_GRID[{len(values)}] = {{\n{lines("ull" if wide == 8 else "u")}}};\n'
open('engine/kernels/src/grids.rt', 'w').write(rust); open('engine/gpu/shim/grids.h', 'w').write(card)

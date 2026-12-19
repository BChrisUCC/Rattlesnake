"""How close a token's choice of experts was. Usage: router_margin.py SHARD1 FOLDER BLOCK SEQUENCE
FOLDER has the parts that `pass check` writes. Looks at the sequence's last token."""
import os, sys; import numpy as np
sys.path.insert(0, '/mnt/Stuff/llama.cpp/gguf-py'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf_inventory import read
shard, folder, block, sequence = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
_, _, ts, base, _, _ = read(shard); _, ne, q, off = [t for t in ts if t[0] == f'blk.{block}.ffn_gate_inp.weight'][0][:4]; q = Q(q); b, s = GGML_QUANT_SIZES[q]
m = np.memmap(shard, np.uint8, 'r', base + off, (ne[1], ne[0] // b * s)); x = np.fromfile(f'{folder}/part_{block:02d}_{sequence}_hc_ffn_out.bin', '<f4').reshape(-1, ne[0])
z = x.astype('f8') @ dequantize(np.array(m), q).astype('f8').T; z -= z.max(1, keepdims=True); order = np.sort(z, 1)[:, ::-1]; margin = order[:, 7] - order[:, 8]
p = np.exp(order); p /= p.sum(1, keepdims=True)
print(f'block {block}, last token: experts 8 and 9 have logits {order[-1, 7]:.7f} and {order[-1, 8]:.7f}, {margin[-1]:.1e} apart, probability {p[-1, 7]:.4f}; median gap of all tokens {np.median(margin):.1e}, smallest {margin.min():.1e}')

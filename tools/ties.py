"""Finds proven ties between experts, for tools/check_qwen4.py. A tie is proven at a token and block if all of this holds:
the engine and the reference choose other experts there; in the reference, the last expert chosen and the first one left out are
closer than twice the largest difference between the engine's scores and the reference's for that token; and that difference is
itself only rounding, at most ROUNDING of the spread (standard deviation) of the token's scores. A wrong result before or in the
router moves the scores by more than that, so it doesn't count as a tie."""
import os, sys
import numpy as np
ROUNDING = 1e-3

def choice(scores, used):
    return np.sort(np.argsort(-scores, axis=1, kind='stable')[:, :used], axis=1)

class Ties:
    def __init__(self, golden, work, shards, total):
        self.golden, self.work, self.total = golden, work, total
        self.qwen4 = os.path.exists(f'{golden}/router_00.bin')
        self.weights = {}
        if not self.qwen4:
            sys.path.insert(0, os.environ.get('GGUF_PY', '/mnt/Stuff/llama.cpp/gguf-py'))
            from gguf import GGUFReader
            self.weights = {t.name: t for path in shards for t in GGUFReader(path).tensors if '.ffn_gate_inp.' in t.name
                            or t.name.endswith(('.exp_probs_b.bias', '.hc_moe_read.weight', '.ffn_pre_exp_norm.weight'))}

    def scores(self, block):
        """The engine's and the reference's scores for all experts, and the reference's choice. None if there is nothing to compare."""
        read = lambda folder, name, kind='<f4': np.fromfile(f'{folder}/{name}_{block:02d}.bin', kind).reshape(self.total, -1)
        if self.qwen4:
            if not os.path.exists(f'{self.work}/router_{block:02d}.bin'): return None
            chosen = np.sort(read(self.golden, 'chosen', '<u2').astype(np.int64), axis=1)
            return read(self.work, 'router').astype(np.float64), read(self.golden, 'router').astype(np.float64), chosen
        # NemoChonk's router reads the state before the block, which both folders have.
        k = f'blk.{block}.'
        if k + 'exp_probs_b.bias' not in self.weights: return None
        weight = lambda name: np.array(self.weights[k + name].data, dtype=np.float64)
        router, bias = weight('ffn_gate_inp.weight'), weight('exp_probs_b.bias').reshape(-1)
        both = []
        for folder in (self.work, self.golden):
            s = np.fromfile(f'{folder}/hidden_{block - 1:02d}.bin', '<f4').reshape(self.total, 3, -1).astype(np.float64)
            v = np.einsum('s,tsd->td', weight('hc_moe_read.weight').reshape(-1), s)
            v = v / np.sqrt((v ** 2).mean(1, keepdims=True) + 1e-5) * weight('ffn_pre_exp_norm.weight').reshape(-1)
            both.append(1 / (1 + np.exp(-v @ router.reshape(len(bias), -1).T)) + bias)
        return *both, choice(both[1], 10)

    def find(self, block):
        """The proven ties of a block: the token, the gap, how far rounding moved the token's scores, and their spread."""
        found = self.scores(block)
        if found is None: return []
        ours, theirs, chosen = found; used = chosen.shape[1]
        differ = (choice(ours, used) != chosen).any(1)
        best = np.sort(theirs, axis=1)[:, ::-1]; gap = best[:, used - 1] - best[:, used]
        moved, spread = np.abs(ours - theirs).max(1), theirs.std(1)
        return [(int(t), gap[t], moved[t], spread[t]) for t in np.flatnonzero(differ & (gap <= 2 * moved) & (moved <= ROUNDING * spread))]

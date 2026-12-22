#!/usr/bin/env python3
"""Streaming layer-by-layer FP32 PyTorch reference for Muse Glimmer 1.5 (30B)
directly on dequantized GGUF weights. Test-only reference, never linked into rattlenode.

Architecture (verified against Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf and llama.cpp muse-glimmer.cpp):
  - Token embedding lookup followed by unweighted RMSNorm (eps = 1e-5).
  - 52 transformer blocks:
    * Pre-attention RMSNorm (eps = 1e-5, weight already has +1 folded in GGUF).
    * Q/K/V projections (32 Q heads, 2 KV heads, head_dim = 128).
    * Per-head QK RMSNorm (eps = 1e-5; attn_q_norm = 3.87, attn_k_norm = 1.0).
    * RoPE (LLAMA_ROPE_TYPE_NORM: adjacent pairs (2k, 2k+1), freq_base = 500000.0)
      applied ONLY on sliding-window layers (sliding_window_pattern[il] == True, il % 4 != 3).
      Global layers (il % 4 == 3) are NoPE.
    * GQA 16:1 SDPA (scale = 1/sqrt(128)) with causal mask (window = 2048 on SWA layers,
      full causal on global layers).
    * Output gate: gate = sigmoid(attn_inp @ attn_gate.weight.T), where attn_inp is the
      pre-attention normed hidden state; gated = sdpa_out * gate; o = gated @ attn_output.weight.T.
    * Post-attention RMSNorm (eps = 1e-8!) + residual add.
    * Pre-FFN RMSNorm (eps = 1e-5) -> SwiGLU dense FFN (down(silu(gate(x)) * up(x))).
    * Post-FFN RMSNorm (eps = 1e-8!) + residual add.
  - Final RMSNorm (eps = 1e-5, output_norm.weight) -> lm_head (output.weight)
    -> multiply by logit_scale (0.1961161345243454)
    -> softcap: 20.0 * tanh(logits / 20.0).

Usage:
  # Golden dump mode (same format as qwen4_golden.py / nemochonk_golden.py):
  ref/.venv/bin/python tools/reference/muse_glimmer_ref.py MODEL.gguf PROMPTS_JSON OUT_DIR [N_LAYERS]

  # Smoke test mode (single prompt token IDs, prints top-10 next tokens & timing):
  ref/.venv/bin/python tools/reference/muse_glimmer_ref.py --smoke MODEL.gguf [TOKEN_IDS_CSV]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("GGUF_PY", "/mnt/Stuff/llama.cpp/gguf-py"))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe"))
from gguf_inventory import read as read_header


POST_NORM_EPS = 1e-8


class MuseGlimmerRef:
    def __init__(self, model_path: str):
        self.model_path = model_path
        _, self.kv, ts, base, _, _ = read_header(model_path)
        self.mm = np.memmap(model_path, np.uint8, "r")
        self.T: dict[str, tuple[int, tuple[int, ...], Q]] = {}
        for name, ne, kind, at in ts:
            ne = list(ne)
            while len(ne) > 1 and ne[-1] == 1:
                ne.pop()
            self.T[name] = (base + at, tuple(ne), Q(kind))

        k = lambda name: self.kv["muse-glimmer." + name]
        self.n_layers: int = int(k("block_count"))
        self.d_model: int = int(k("embedding_length"))
        self.d_ff: int = int(k("feed_forward_length"))
        self.n_head: int = int(k("attention.head_count"))
        self.n_head_kv: int = int(k("attention.head_count_kv"))
        self.head_dim: int = int(k("attention.key_length"))
        self.eps: float = float(k("attention.layer_norm_rms_epsilon"))
        self.rope_base: float = float(k("rope.freq_base"))
        self.swa_window: int = int(k("attention.sliding_window"))
        self.swa_pattern: list[bool] = [bool(x) for x in k("attention.sliding_window_pattern")]
        self.logit_scale: float = float(k("logit_scale"))
        self.softcap: float = float(k("final_logit_softcapping"))
        self.like_llama: bool = bool(os.environ.get("LIKE_LLAMA"))

        assert self.n_head % self.n_head_kv == 0
        assert len(self.swa_pattern) == self.n_layers

    def raw(self, name: str):
        off, ne, q = self.T[name]
        bs, ts = GGML_QUANT_SIZES[q]
        nbytes = int(np.prod(ne)) // bs * ts
        arr = self.mm[off : off + nbytes]
        if len(ne) == 1:
            return arr.reshape(ne[0] // bs * ts), q
        return arr.reshape(*ne[:0:-1], ne[0] // bs * ts), q

    def W(self, name: str, rows: np.ndarray | None = None) -> torch.Tensor:
        d, q = self.raw(name)
        sub = np.array(d if rows is None else d[rows])
        if q == Q.F32:
            return torch.from_numpy(np.frombuffer(sub.tobytes(), dtype=np.float32).copy())
        return torch.from_numpy(np.array(dequantize(sub, q), dtype=np.float32))

    def rounded(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if not self.like_llama or self.T[name][2] == Q.F32:
            return x
        y = x.reshape(-1, 32)
        d = y.abs().amax(1, keepdim=True) / 127.0
        inv = torch.where(d > 1e-30, 1.0 / d, torch.zeros_like(d))
        return (torch.round(y * inv) * d.half().float()).reshape(x.shape)

    def linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.W(name)
        out = self.rounded(x, name) @ w.T
        del w
        return out

    def rms_norm(self, x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        return y if w is None else y * w

    def rope_norm(self, x: torch.Tensor) -> torch.Tensor:
        """LLAMA_ROPE_TYPE_NORM: rotate adjacent pairs (2k, 2k+1)."""
        seq, heads, dim = x.shape
        pos = torch.arange(seq, dtype=torch.float32)[:, None]
        idx = torch.arange(0, dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (self.rope_base ** (idx / dim))
        angles = pos * inv_freq[None, :]
        cos = torch.cos(angles)[:, None, :]
        sin = torch.sin(angles)[:, None, :]
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out

    def embed(self, token_ids: list[int]) -> torch.Tensor:
        x = self.W("token_embd.weight", np.array(token_ids, dtype=np.int64))
        return self.rms_norm(x, None, self.eps)

    def run_block(
        self,
        il: int,
        xs: list[torch.Tensor],
        capture_names: set[str] | None = None,
        prompt_names: list[str] | None = None,
    ) -> tuple[list[torch.Tensor], dict[str, np.ndarray]]:
        b = f"blk.{il}."
        is_swa = self.swa_pattern[il]
        gqa = self.n_head // self.n_head_kv
        scale = 1.0 / math.sqrt(self.head_dim)
        parts: dict[str, np.ndarray] = {}

        def keep(part: str, vals: list[torch.Tensor]):
            if capture_names and prompt_names:
                for pname, v in zip(prompt_names, vals):
                    if pname in capture_names:
                        parts[f"{pname}/{part}"] = v.numpy().copy()

        # Pre-attention norm
        w_an = self.W(b + "attn_norm.weight")
        normed = [self.rms_norm(x, w_an, self.eps) for x in xs]
        del w_an
        keep("attn/in", normed)

        # Q, K, V projections (batched across prompts to dequantize each matrix once!)
        lengths = [len(x) for x in normed]
        cat_in = torch.cat(normed, dim=0)
        q_all = self.linear(cat_in, b + "attn_q.weight").reshape(-1, self.n_head, self.head_dim)
        k_all = self.linear(cat_in, b + "attn_k.weight").reshape(-1, self.n_head_kv, self.head_dim)
        v_all = self.linear(cat_in, b + "attn_v.weight").reshape(-1, self.n_head_kv, self.head_dim)

        # Per-head QK RMSNorm
        w_qn = self.W(b + "attn_q_norm.weight")
        w_kn = self.W(b + "attn_k_norm.weight")
        q_all = self.rms_norm(q_all, w_qn, self.eps)
        k_all = self.rms_norm(k_all, w_kn, self.eps)
        del w_qn, w_kn

        qs = q_all.split(lengths, dim=0)
        ks = k_all.split(lengths, dim=0)
        vs = v_all.split(lengths, dim=0)

        # RoPE (SWA layers only) + SDPA per prompt
        attn_outs: list[torch.Tensor] = []
        for q, k, v in zip(qs, ks, vs):
            if is_swa:
                q = self.rope_norm(q)
                k = self.rope_norm(k)
            seq = q.shape[0]
            # Expand KV heads for GQA 16:1
            k_exp = k.repeat_interleave(gqa, dim=1)  # [seq, n_head, head_dim]
            v_exp = v.repeat_interleave(gqa, dim=1)
            # Compute scores: [n_head, seq, seq]
            qh = q.transpose(0, 1)
            kh = k_exp.transpose(0, 1)
            vh = v_exp.transpose(0, 1)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
            # Causal + optional sliding window mask
            row_idx = torch.arange(seq)[:, None]
            col_idx = torch.arange(seq)[None, :]
            mask = col_idx <= row_idx
            if is_swa:
                mask = mask & ((row_idx - col_idx) < self.swa_window)
            scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, vh).transpose(0, 1).reshape(seq, self.n_head * self.head_dim)
            attn_outs.append(ctx)

        # Gated attention output: sigmoid(attn_inp @ attn_gate.T) * sdpa_out -> o_proj
        gate_all = torch.sigmoid(self.linear(cat_in, b + "attn_gate.weight"))
        gated_all = torch.cat(attn_outs, dim=0) * gate_all
        del gate_all, attn_outs, cat_in
        o_all = self.linear(gated_all, b + "attn_output.weight")
        del gated_all

        # Post-attention RMSNorm (eps = 1e-8!) + residual
        w_pan = self.W(b + "post_attention_norm.weight")
        o_all = self.rms_norm(o_all, w_pan, POST_NORM_EPS)
        del w_pan
        o_list = list(o_all.split(lengths, dim=0))
        keep("attn/out", o_list)
        ffn_inps = [x + o for x, o in zip(xs, o_list)]
        del o_list, o_all

        # Pre-FFN RMSNorm (eps = 1e-5) + SwiGLU FFN
        w_fn = self.W(b + "ffn_norm.weight")
        ffn_normed = [self.rms_norm(x, w_fn, self.eps) for x in ffn_inps]
        del w_fn
        keep("ffn/in", ffn_normed)
        cat_ffn = torch.cat(ffn_normed, dim=0)
        gate_ffn = F.silu(self.linear(cat_ffn, b + "ffn_gate.weight"))
        up_ffn = self.linear(cat_ffn, b + "ffn_up.weight")
        del cat_ffn
        ffn_mid = gate_ffn * up_ffn
        del gate_ffn, up_ffn
        ffn_out = self.linear(ffn_mid, b + "ffn_down.weight")
        del ffn_mid

        # Post-FFN RMSNorm (eps = 1e-8!) + residual
        w_pfn = self.W(b + "post_ffw_norm.weight")
        ffn_out = self.rms_norm(ffn_out, w_pfn, POST_NORM_EPS)
        del w_pfn
        ffn_list = list(ffn_out.split(lengths, dim=0))
        keep("ffn/out", ffn_list)
        outs = [x + f for x, f in zip(ffn_inps, ffn_list)]
        return outs, parts

    def lm_head(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        w_on = self.W("output_norm.weight")
        normed = [self.rms_norm(x, w_on, self.eps) for x in xs]
        del w_on
        lengths = [len(x) for x in normed]
        cat_x = torch.cat(normed, dim=0)
        logits = self.linear(cat_x, "output.weight") * self.logit_scale
        if self.softcap > 0.0:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return list(logits.split(lengths, dim=0))


def run_smoke(model_path: str, ids: list[int]):
    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    t0 = time.time()
    ref = MuseGlimmerRef(model_path)
    toks = ref.kv["tokenizer.ggml.tokens"]
    print(f"Loaded header ({ref.n_layers} layers, d={ref.d_model}, like_llama={ref.like_llama}) in {time.time()-t0:.2f}s")
    print(f"Input ids ({len(ids)}): {ids}")
    xs = [ref.embed(ids)]
    for il in range(ref.n_layers):
        ts = time.time()
        xs, _ = ref.run_block(il, xs)
        if il in (0, 1, 2, 3, 25, 51):
            v = xs[0][-1]
            print(f"  blk.{il:02d} ({'SWA' if ref.swa_pattern[il] else 'GLB'}): finite={torch.isfinite(v).all().item()} norm={v.norm().item():.4f} ({time.time()-ts:.2f}s)", flush=True)
    logits = ref.lm_head(xs)[0][-1]
    topv, topi = logits.topk(10)
    print(f"Total time: {time.time()-t0:.1f}s")
    print("Top-10 next tokens:")
    for rank, (tid, val) in enumerate(zip(topi.tolist(), topv.tolist()), 1):
        print(f"  {rank:2d}. id={tid:6d} logit={val:9.5f} tok={toks[tid]!r}")


def run_golden(model_path: str, prompts_path: str, out_dir: str, n_layers_opt: int | None):
    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    ref = MuseGlimmerRef(model_path)
    prompts = json.load(open(prompts_path))
    os.makedirs(out_dir, exist_ok=True)
    detail = set(os.environ.get("DETAIL", "capitals,chat turns").split(","))
    names = [p["name"] for p in prompts]
    ids = [p["ids"] for p in prompts]
    n_layers = n_layers_opt if n_layers_opt is not None else ref.n_layers

    xs = [ref.embed(seq) for seq in ids]
    save = lambda fn, tensors: torch.cat([y.reshape(len(y), -1) for y in tensors]).numpy().astype("<f4").tofile(os.path.join(out_dir, fn))

    for il in range(n_layers):
        t0 = time.time()
        xs, parts = ref.run_block(il, xs, capture_names=detail, prompt_names=names)
        save(f"hidden_{il:02d}.bin", xs)
        if parts:
            np.savez(os.path.join(out_dir, f"parts_{il:02d}.npz"), **parts)
        print(f"blk.{il:02d}/{n_layers} ({'SWA' if ref.swa_pattern[il] else 'GLB'}) done in {time.time()-t0:.2f}s", flush=True)

    if n_layers == ref.n_layers:
        w_on = ref.W("output_norm.weight")
        final_xs = [ref.rms_norm(x, w_on, ref.eps) for x in xs]
        del w_on
        save("final.bin", final_xs)
        logits_list = ref.lm_head(xs)
        all_logits = torch.cat(logits_list, dim=0)
        top5v, top5i = all_logits.topk(5, dim=-1)
        np.savez(
            os.path.join(out_dir, "top.npz"),
            ids=top5i.numpy().astype(np.int32),
            values=top5v.numpy().astype(np.float32),
        )
        last_logits = torch.stack([l[-1] for l in logits_list], dim=0).numpy().astype(np.float32)
        np.savez(os.path.join(out_dir, "last.npz"), logits=last_logits)
        print(f"Saved final.bin, top.npz, last.npz to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--smoke":
        model_p = sys.argv[2]
        if len(sys.argv) >= 4:
            tok_ids = [int(x) for x in sys.argv[3].split(",") if x.strip()]
        else:
            # Default: BOS + "The capital of Italy is" (verified via llama-tokenize)
            tok_ids = [200000, 791, 6864, 315, 15704, 374]
        run_smoke(model_p, tok_ids)
    elif len(sys.argv) >= 4:
        model_p, prompts_p, out_d = sys.argv[1:4]
        nl = int(sys.argv[4]) if len(sys.argv) >= 5 else None
        run_golden(model_p, prompts_p, out_d, nl)
    else:
        print(__doc__)
        sys.exit(2)

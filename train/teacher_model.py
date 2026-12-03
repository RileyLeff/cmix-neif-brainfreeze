#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mega-Teacher: Unconstrained BF16 Hybrid KDA-64 + Full-Window Softmax Transformer.

Self-contained, unconstrained BF16 dense hybrid transformer (no quantization).
Trains on the enwik9 packet stream (208-token vocab + 8 sentinels + X=2
predecessors + match byte/len channel + causal PPMd priors) with exact document-boundary
resets (`cu_seqlens`).

Default geometry (`100m`): L=24, D=512, d_mlp=3072 (ReLU^2), 8 Softmax (w=2048, GQA 8q/2kv,
                           half-truncated RoPE + PKO) + 16 full-width KDA-64 (8x64) -> ~100.37M params.
Baseline geometry (`75m`): L=24, D=512, d_mlp=2048 -> ~75.20M params.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

# Packet bit-packing constants matching zctx/zpaket.py (X=2, X0ROW=1, V=208, N_SENTINEL=8)
TOKEN_BITS = 8
TOKEN_MASK = (1 << TOKEN_BITS) - 1
MATCH_BITS = 9
MATCH_MASK = (1 << MATCH_BITS) - 1
LEN_BITS = 4
LEN_MASK = (1 << LEN_BITS) - 1
N_MATCH_ROWS = 209  # 208 token indices + no-match mark 208
N_LEN_CLASSES = 16
SHIFT_LAST = TOKEN_BITS  # 8
SHIFT_MATCH = TOKEN_BITS + 2 * TOKEN_BITS  # 24
SHIFT_LEN = SHIFT_MATCH + MATCH_BITS  # 33

SOFTPLUS_INV_ONE = 0.5413248546129181
ATTNRES_EPS = 1e-6


# ---------------------------------------------------------------------------
# Optional CUDA kernel lazy imports (fla + flash_attn)
# ---------------------------------------------------------------------------
_FLA_MODS: dict[str, Any] | None = None
_FLASH_ATTN: Any = None
_FLEX_ATTN: Any = None


def _get_fla() -> dict[str, Any]:
    global _FLA_MODS
    if _FLA_MODS is None:
        from fla.modules import FusedRMSNormGated
        from fla.modules.conv.causal_conv1d import causal_conv1d
        from fla.ops.attnres import fused_attnres
        from fla.ops.kda import chunk_kda

        _FLA_MODS = {
            "chunk_kda": chunk_kda,
            "causal_conv1d": causal_conv1d,
            "FusedRMSNormGated": FusedRMSNormGated,
            "fused_attnres": fused_attnres,
        }
    return _FLA_MODS


def _get_flash_attn() -> Any:
    global _FLASH_ATTN
    if _FLASH_ATTN is None:
        import flash_attn  # type: ignore

        _FLASH_ATTN = flash_attn
    return _FLASH_ATTN


def _get_flex_attn() -> Any:
    global _FLEX_ATTN
    if _FLEX_ATTN is None:
        from torch.nn.attention.flex_attention import BlockMask, flex_attention

        _FLEX_ATTN = (torch.compile(flex_attention), BlockMask)
    return _FLEX_ATTN


# ---------------------------------------------------------------------------
# Config & presets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TeacherConfig:
    vocabulary_size: int = 208
    n_sentinel: int = 8
    x0row: bool = True
    n_prev: int = 2
    d_slot: int = 16

    n_layers: int = 24
    d_model: int = 512
    d_mlp: int = 2048

    # Softmax attention (8 layers by default: 2, 5, 8, 11, 14, 17, 20, 23)
    softmax_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23)
    n_q_heads: int = 8
    n_kv_heads: int = 2
    d_head: int = 64
    window_size: int = 2048
    rope_base: int = 10_000
    half_truncate_rope: bool = True
    pko: bool = True

    # Full-width KDA-64 (16 layers by default)
    kda_n_heads: int = 8
    kda_d_head: int = 64
    kda_conv_size: int = 4
    kda_disable_recompute: bool = True

    # Residuals & head
    use_attnres: bool = True
    attnres_block: int = 2
    logit_softcap: float = 15.0
    prior_logprob_cap: float = -12.0

    # Execution
    attention_impl: Literal["flash_attention_2", "flex_attention", "sdpa"] = "flash_attention_2"
    grad_ckpt: Literal["none", "mlp", "all"] = "mlp"
    activation_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    compile_submodules: bool = True

    def __post_init__(self) -> None:
        assert self.n_q_heads * self.d_head == self.d_model, (
            f"n_q_heads*d_head ({self.n_q_heads}*{self.d_head}) != d_model ({self.d_model})"
        )
        assert self.n_q_heads % self.n_kv_heads == 0
        assert self.kda_n_heads * self.kda_d_head == self.d_model
        assert self.d_head % 4 == 0
        assert self.n_prev == 2, "enwik9 packet carrier has X=2 predecessor slots"
        assert len(set(self.softmax_layers)) == len(self.softmax_layers)
        assert all(0 <= i < self.n_layers for i in self.softmax_layers)
        assert self.grad_ckpt in ("none", "mlp", "all")
        assert self.attention_impl in ("flash_attention_2", "flex_attention", "sdpa")

    @property
    def act_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.activation_dtype == "bfloat16" else torch.float32

    @property
    def n_softmax_layers(self) -> int:
        return len(self.softmax_layers)

    @property
    def n_kda_layers(self) -> int:
        return self.n_layers - len(self.softmax_layers)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["softmax_layers"] = list(self.softmax_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TeacherConfig":
        kw = dict(d)
        if "softmax_layers" in kw:
            kw["softmax_layers"] = tuple(int(i) for i in kw["softmax_layers"])
        return cls(**kw)


PRESETS: dict[str, dict[str, Any]] = {
    # 75M baseline dims: L=24, D=512, d_mlp=2048, 8 Softmax + 16 KDA-64 (~75.20M)
    "75m": dict(
        n_layers=24,
        d_model=512,
        d_mlp=2048,
        n_q_heads=8,
        n_kv_heads=2,
        d_head=64,
        kda_n_heads=8,
        kda_d_head=64,
        softmax_layers=(2, 5, 8, 11, 14, 17, 20, 23),
    ),
    # 100M target via wider ReLU^2 MLP (d_mlp=3072 = 6*d_model): L=24, D=512 (~100.37M)
    "100m": dict(
        n_layers=24,
        d_model=512,
        d_mlp=3072,
        n_q_heads=8,
        n_kv_heads=2,
        d_head=64,
        kda_n_heads=8,
        kda_d_head=64,
        softmax_layers=(2, 5, 8, 11, 14, 17, 20, 23),
    ),
    # Tiny config for fast CPU/GPU unit & parity tests (~0.66M)
    "tiny": dict(
        n_layers=4,
        d_model=128,
        d_mlp=256,
        n_q_heads=2,
        n_kv_heads=1,
        d_head=64,
        kda_n_heads=2,
        kda_d_head=64,
        softmax_layers=(1, 3),
        window_size=64,
        grad_ckpt="none",
        compile_submodules=False,
    ),
}


def make_config(preset: str = "100m", **overrides: Any) -> TeacherConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[preset])
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return TeacherConfig(**kw)


# ---------------------------------------------------------------------------
# Functional ops (pure tensor helpers so torch.compile keeps clean state_dict keys)
# ---------------------------------------------------------------------------
def _rms_norm_impl(x: Tensor) -> Tensor:
    return F.rms_norm(x, normalized_shape=(x.size(-1),))


def _mlp_impl(x: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor:
    h = F.linear(x, w_up.type_as(x))
    h = h.relu().square()
    return F.linear(h, w_down.type_as(h))


def _head_impl(
    last_activation: Tensor,
    priors: Tensor,
    w_unemb: Tensor,
    w_mix: Tensor,
    softcap: float,
    prior_logprob_cap: float,
) -> Tensor:
    logits = F.linear(last_activation, w_unemb.type_as(last_activation))
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits.float()

    head_out = F.linear(last_activation, w_mix.type_as(last_activation)).float()
    prior_weight = F.softplus(head_out + SOFTPLUS_INV_ONE)

    prior_lp = priors.float().log().clamp(min=prior_logprob_cap)
    prior_lp = prior_lp - prior_lp.mean(dim=-1, keepdim=True)
    return logits + prior_weight * prior_lp


def _apply_rope_impl(x: Tensor, sines: Tensor, cosines: Tensor) -> Tensor:
    # x: [B, T, H, D], sines/cosines: [T, D//2]
    s = sines[None, :, None, :]
    c = cosines[None, :, None, :]
    x0 = x[..., ::2]
    x1 = x[..., 1::2]
    y0 = x0 * c + x1 * s
    y1 = x0 * (-s) + x1 * c
    return torch.stack((y0, y1), dim=-1).flatten(start_dim=-2)


_COMPILED_OPS: dict[str, Any] = {}


def _get_compiled_op(name: str, fn: Any, enabled: bool) -> Any:
    if not enabled:
        return fn
    op = _COMPILED_OPS.get(name)
    if op is None:
        op = torch.compile(fn)
        _COMPILED_OPS[name] = op
    return op


def make_rope_tables(
    seq_len: int,
    d_head: int,
    rope_base: int,
    half_truncate: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (
        rope_base
        ** torch.linspace(
            0.0,
            2.0 if half_truncate else 1.0,
            steps=d_head // 2,
            dtype=torch.float32,
            device=device,
        )
    )
    if half_truncate:
        inv_freq[d_head // 4 :] = 0.0
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return freqs.sin().to(dtype), freqs.cos().to(dtype)


def make_doc_reset_mask(seq_len: int, cu_1d: Tensor | None, device: torch.device) -> Tensor:
    reset = torch.zeros(seq_len, dtype=torch.bool, device=device)
    reset[0] = True
    if cu_1d is not None and cu_1d.numel() > 1:
        starts = cu_1d[:-1].long()
        # Guard against any trailing empty boundary equal to seq_len
        valid = starts < seq_len
        if valid.all():
            reset[starts] = True
        else:
            reset[starts[valid]] = True
    return reset


def apply_pko(k: Tensor, doc_reset: Tensor) -> Tensor:
    """Partial Key Offset: non-rotating second half of key comes from t-1, zeroed at doc starts."""
    half = k.shape[-1] // 2
    u = k[..., half:]
    prev = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
    prev = prev.masked_fill(doc_reset.view(1, -1, 1, 1), 0)
    return torch.cat((k[..., :half], prev), dim=-1)


# ---------------------------------------------------------------------------
# Building blocks (FP32 master weights, BF16/FP32 activations)
# ---------------------------------------------------------------------------
class CastedLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, init: Literal["kaiming_uniform", "normal", "zero"] = "kaiming_uniform"):
        super().__init__()
        w = torch.empty((d_out, d_in), dtype=torch.float32)
        if init == "kaiming_uniform":
            nn.init.kaiming_uniform_(w)
        elif init == "normal":
            nn.init.normal_(w)
        elif init == "zero":
            nn.init.zeros_(w)
        else:
            raise ValueError(f"unknown init {init!r}")
        self.weight = nn.Parameter(w)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.type_as(x))


class LowRankLinear(nn.Module):
    def __init__(self, d_in: int, rank: int, d_out: int):
        super().__init__()
        self.up = CastedLinear(d_in, rank, init="kaiming_uniform")
        self.down = CastedLinear(rank, d_out, init="kaiming_uniform")

    def forward(self, x: Tensor) -> Tensor:
        return self.down(self.up(x))


class PaketEmbedding(nn.Module):
    """Exact match to zctx/zpmodel.ZPaketEmbedding (tok + sentinels + X=2 prev + match channel)."""

    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.cfg = cfg
        self.v_plus = cfg.vocabulary_size + cfg.n_sentinel  # 216
        self.v_last = cfg.vocabulary_size + cfg.n_sentinel + (1 if cfg.x0row else 0)  # 217
        self.d_slot = cfg.d_slot

        self.weight = nn.Parameter(torch.empty((self.v_plus, cfg.d_model), dtype=torch.float32))
        nn.init.normal_(self.weight)

        self.last_table = nn.Parameter(torch.empty((2 * self.v_last, self.d_slot), dtype=torch.float32))
        nn.init.normal_(self.last_table)
        self.last_projection = CastedLinear(2 * self.d_slot, cfg.d_model, init="zero")

        self.match_table = nn.Parameter(
            torch.empty((N_MATCH_ROWS + N_LEN_CLASSES, self.d_slot), dtype=torch.float32)
        )
        nn.init.normal_(self.match_table)
        self.match_projection = CastedLinear(2 * self.d_slot, cfg.d_model, init="zero")

    def forward(self, x_packed: Tensor, act_dtype: torch.dtype) -> Tensor:
        tok = x_packed & TOKEN_MASK
        out = F.embedding(tok, self.weight.to(act_dtype))

        p1 = (x_packed >> SHIFT_LAST) & TOKEN_MASK
        p2 = ((x_packed >> (SHIFT_LAST + TOKEN_BITS)) & TOKEN_MASK) + self.v_last
        last_ids = torch.stack((p1, p2), dim=-1)
        last_feat = F.embedding(last_ids, self.last_table.to(act_dtype)).flatten(start_dim=-2)
        out = out + self.last_projection(last_feat)

        mb = (x_packed >> SHIFT_MATCH) & MATCH_MASK
        mc = ((x_packed >> SHIFT_LEN) & LEN_MASK) + N_MATCH_ROWS
        match_ids = torch.stack((mb, mc), dim=-1)
        match_feat = F.embedding(match_ids, self.match_table.to(act_dtype)).flatten(start_dim=-2)
        out = out + self.match_projection(match_feat)
        return out


class ValueEmbedding(nn.Module):
    """Token-indexed value embedding with ve_sentinel='clamp' (clamps sentinels >= 208 to 207)."""

    def __init__(self, vocabulary_size: int, d_out: int):
        super().__init__()
        self.vocabulary_size = vocabulary_size
        self.weight = nn.Parameter(torch.empty((vocabulary_size, d_out), dtype=torch.float32))
        nn.init.normal_(self.weight)

    def forward(self, x_packed: Tensor, act_dtype: torch.dtype) -> Tensor:
        tok = (x_packed & TOKEN_MASK).clamp(max=self.vocabulary_size - 1)
        return F.embedding(tok, self.weight.to(act_dtype))


class DepthQuery(nn.Module):
    """Single AttnRes depth query (1D fp32 parameter, zero-init -> uniform initial weights)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))


_ATTNRES_ONES: dict[tuple[torch.device, int], Tensor] = {}


def attnres_mix(sources: list[Tensor], q: DepthQuery) -> Tensor:
    v0 = sources[0]
    if v0.is_cuda and v0.dtype == torch.bfloat16:
        fla = _get_fla()
        key = (v0.device, v0.shape[-1])
        ones = _ATTNRES_ONES.get(key)
        if ones is None:
            with torch.inference_mode(False):
                ones = torch.ones(v0.shape[-1], device=v0.device, dtype=torch.float32)
            _ATTNRES_ONES[key] = ones
        return fla["fused_attnres"](q.w, [s.contiguous() for s in sources], ones, rms_eps=ATTNRES_EPS)

    # Exact pure-PyTorch reference (CPU or FP32)
    d = v0.shape[-1]
    logits = []
    w_cast = q.w.to(v0.dtype)
    for v in sources:
        inv_rms = torch.rsqrt(v.float().square().mean(dim=-1) + ATTNRES_EPS)
        logits.append((v @ w_cast).float() * inv_rms)
    probs = torch.stack(logits, dim=0).softmax(dim=0).to(v0.dtype)
    out = probs[0].unsqueeze(-1) * sources[0]
    for i in range(1, len(sources)):
        out = out + probs[i].unsqueeze(-1) * sources[i]
    return out


# ---------------------------------------------------------------------------
# Softmax Attention (GQA + QK-RMSNorm + Half-Truncated RoPE + PKO + Value Emb)
# ---------------------------------------------------------------------------
def _sdpa_varlen(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_1d: Tensor | None,
    window_size: int | None,
) -> Tensor:
    """Reference SDPA with exact causal + sliding-window + document-isolation mask (for small/CPU tests)."""
    _, seq_len, _, _ = q.shape
    dev = q.device
    pos = torch.arange(seq_len, dtype=torch.int32, device=dev)
    mask = pos[:, None] >= pos[None, :]
    if window_size is not None:
        mask = mask & ((pos[:, None] - pos[None, :]) < window_size)
    if cu_1d is not None:
        # doc_id[i] = number of boundaries <= i
        doc_ids = (pos[:, None] >= cu_1d[None, :]).sum(dim=-1)
        mask = mask & (doc_ids[:, None] == doc_ids[None, :])
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        enable_gqa=(q.size(2) != k.size(2)),
    ).transpose(1, 2)


def make_flex_block_mask(cu_1d: Tensor, seq_len: int, window_size: int | None, device: torch.device) -> Any:
    _, BlockMask = _get_flex_attn()
    block_size = 128
    assert seq_len % block_size == 0, f"flex_attention requires seq_len divisible by {block_size}, got {seq_len}"
    pos = torch.arange(seq_len, dtype=torch.int32, device=device)
    doc_ids = (pos[:, None] >= cu_1d[None, :]).sum(dim=-1)

    n_blocks = seq_len // block_size
    bp = torch.arange(n_blocks, dtype=torch.int32, device=device)
    diff = bp[:, None] - bp[None, :]
    min_d = doc_ids.view(n_blocks, block_size).amin(-1)
    max_d = doc_ids.view(n_blocks, block_size).amax(-1)

    # Nonzero blocks
    nz = bp[None, :] <= bp[:, None]
    if window_size is not None:
        nz = nz & ((diff - 1) * block_size + 1 < window_size)
    nz = nz & (min_d[:, None] <= max_d[None, :]) & (min_d[None, :] <= max_d[:, None])

    # Full blocks
    full = bp[None, :] < bp[:, None]
    if window_size is not None:
        full = full & ((diff + 1) * block_size - 1 < window_size)
    full = (
        full
        & (min_d[:, None] == max_d[:, None])
        & (min_d[None, :] == max_d[None, :])
        & (min_d[:, None] == min_d[None, :])
    )

    def _to_ordered(m: Tensor) -> tuple[Tensor, Tensor]:
        cnt = m.sum(dim=-1, dtype=torch.int32)
        idx = m.argsort(dim=-1, descending=True, stable=True).to(torch.int32)
        return cnt[None, None].contiguous(), idx[None, None].contiguous()

    kv_num, kv_idx = _to_ordered(nz & ~full)
    full_num, full_idx = _to_ordered(full)

    def mask_mod(b, h, q_idx, kv_idx_):
        m = (q_idx >= kv_idx_) & (doc_ids[q_idx] == doc_ids[kv_idx_])
        if window_size is not None:
            m = m & ((q_idx - kv_idx_) < window_size)
        return m

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        full_kv_num_blocks=full_num,
        full_kv_indices=full_idx,
        BLOCK_SIZE=block_size,
        mask_mod=mask_mod,
    )


class SoftmaxAttention(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.cfg = cfg
        self.query_projection = CastedLinear(cfg.d_model, cfg.n_q_heads * cfg.d_head, init="kaiming_uniform")
        self.key_projection = CastedLinear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, init="kaiming_uniform")
        self.value_projection = CastedLinear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, init="kaiming_uniform")
        self.output_projection = CastedLinear(cfg.n_q_heads * cfg.d_head, cfg.d_model, init="kaiming_uniform")
        self.value_embedding_coefficients = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))

    def forward(
        self,
        x: Tensor,
        value_embedding: Tensor,
        rope_sines: Tensor,
        rope_cosines: Tensor,
        cu_1d: Tensor | None,
        max_seqlen: int,
        doc_reset: Tensor,
        flex_mask: Any,
        use_compile: bool,
    ) -> Tensor:
        B, T, _ = x.shape
        cfg = self.cfg
        q = self.query_projection(x).view(B, T, cfg.n_q_heads, cfg.d_head)
        k = self.key_projection(x).view(B, T, cfg.n_kv_heads, cfg.d_head)
        v = self.value_projection(x).view(B, T, cfg.n_kv_heads, cfg.d_head)

        coef = self.value_embedding_coefficients.type_as(v)
        v = coef[0] * v + coef[1] * value_embedding

        norm_fn = _get_compiled_op("rms_norm", _rms_norm_impl, use_compile)
        q = norm_fn(q)
        k = norm_fn(k)

        rope_fn = _get_compiled_op("rope", _apply_rope_impl, use_compile)
        q = rope_fn(q, rope_sines, rope_cosines)
        k = rope_fn(k, rope_sines, rope_cosines)

        if cfg.pko:
            k = apply_pko(k, doc_reset)

        impl = cfg.attention_impl
        if not x.is_cuda or x.dtype == torch.float32:
            impl = "sdpa"

        if impl == "flash_attention_2":
            fa = _get_flash_attn()
            w = (cfg.window_size - 1, 0) if cfg.window_size is not None else (-1, -1)
            if cu_1d is not None:
                assert B == 1
                y = fa.flash_attn_varlen_func(
                    q=q.squeeze(0),
                    k=k.squeeze(0),
                    v=v.squeeze(0),
                    cu_seqlens_q=cu_1d,
                    cu_seqlens_k=cu_1d,
                    max_seqlen_q=max_seqlen,
                    max_seqlen_k=max_seqlen,
                    dropout_p=0.0,
                    window_size=w,
                    causal=True,
                ).unsqueeze(0)
            else:
                y = fa.flash_attn_func(
                    q=q, k=k, v=v, dropout_p=0.0, window_size=w, causal=True
                )
        elif impl == "flex_attention":
            flex_fn, _ = _get_flex_attn()
            y = (
                flex_fn(
                    query=q.transpose(1, 2),
                    key=k.transpose(1, 2),
                    value=v.transpose(1, 2),
                    block_mask=flex_mask,
                    enable_gqa=(cfg.n_q_heads != cfg.n_kv_heads),
                )
                .transpose(1, 2)
                .contiguous()
            )
        else:
            y = _sdpa_varlen(q, k, v, cu_1d, cfg.window_size)

        return self.output_projection(y.contiguous().view(B, T, cfg.n_q_heads * cfg.d_head))


# ---------------------------------------------------------------------------
# Full-width KDA-64 (8 heads x 64, fla chunk_kda + causal_conv1d + FusedRMSNormGated)
# ---------------------------------------------------------------------------
def _cpu_causal_conv1d_silu(x: Tensor, weight: Tensor, cu_1d: Tensor | None) -> Tensor:
    """Exact CPU fallback for causal depthwise conv1d + SiLU with doc resets."""
    # x: [1, T, D], weight: [D, K]
    B, T, D = x.shape
    K = weight.shape[1]
    assert B == 1
    out = torch.empty_like(x)
    w = weight.type_as(x).unsqueeze(1)  # [D, 1, K]
    bounds = [0, T] if cu_1d is None else cu_1d.tolist()
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e <= s:
            continue
        seg = x[:, s:e, :].transpose(1, 2)  # [1, D, L]
        seg_pad = F.pad(seg, (K - 1, 0))
        conv = F.conv1d(seg_pad, w, groups=D)
        out[:, s:e, :] = F.silu(conv).transpose(1, 2)
    return out


def _cpu_kda_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    cu_1d: Tensor | None,
) -> Tensor:
    """Exact token-by-token KDA delta-rule recurrence on CPU (for CPU unit tests only)."""
    B, T, H, D = q.shape
    assert B == 1
    qf = F.normalize(q[0].float(), p=2, dim=-1) * (D ** -0.5)
    kf = F.normalize(k[0].float(), p=2, dim=-1)
    vf = v[0].float()
    # Gate: -exp(A_log) * softplus(g + dt_bias)
    gf = g[0].float() + dt_bias.float().view(1, H, D)
    decay = torch.exp(-torch.exp(A_log.float()).view(1, H, 1) * F.softplus(gf))  # [T, H, D]
    bf = beta[0].float()  # [T, H]

    out = torch.empty((T, H, D), dtype=torch.float32, device=q.device)
    bounds = [0, T] if cu_1d is None else cu_1d.tolist()
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e <= s:
            continue
        S = torch.zeros((H, D, D), dtype=torch.float32, device=q.device)
        for t in range(s, e):
            S = S * decay[t].unsqueeze(-1)  # per-key-channel decay
            kt = kf[t]  # [H, D]
            vt = vf[t]  # [H, D]
            bt = bf[t].view(H, 1)  # [H, 1]
            pred = torch.einsum("hdk,hd->hk", S, kt)
            delta = bt * (vt - pred)
            S = S + torch.einsum("hd,hk->hdk", kt, delta)
            out[t] = torch.einsum("hdk,hd->hk", S, qf[t])
    return out.unsqueeze(0).to(q.dtype)


class KimiDeltaAttention(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.cfg = cfg
        kdim = cfg.kda_n_heads * cfg.kda_d_head

        self.query_projection = CastedLinear(cfg.d_model, kdim, init="kaiming_uniform")
        self.key_projection = CastedLinear(cfg.d_model, kdim, init="kaiming_uniform")
        self.value_projection = CastedLinear(cfg.d_model, kdim, init="kaiming_uniform")

        # 1D depthwise causal conv weights (NOTE: routed to AdamW wd=0.0, NOT Muon!)
        self.query_convolution = nn.Parameter(
            nn.init.kaiming_uniform_(torch.empty((kdim, cfg.kda_conv_size), dtype=torch.float32))
        )
        self.key_convolution = nn.Parameter(
            nn.init.kaiming_uniform_(torch.empty((kdim, cfg.kda_conv_size), dtype=torch.float32))
        )
        self.value_convolution = nn.Parameter(
            nn.init.kaiming_uniform_(torch.empty((kdim, cfg.kda_conv_size), dtype=torch.float32))
        )

        self.forget_gate_projection = LowRankLinear(cfg.d_model, cfg.kda_d_head, kdim)
        # beta_projection (NOTE: routed to AdamW wd=0.0, NOT Muon!)
        self.beta_projection = CastedLinear(cfg.d_model, cfg.kda_n_heads, init="kaiming_uniform")
        self.output_gate_projection = LowRankLinear(cfg.d_model, cfg.kda_d_head, kdim)

        # FP32 decay controls (never cast to bf16; AdamW wd=0.0)
        self.log_baseline_decay_rate = nn.Parameter(
            torch.empty(cfg.kda_n_heads, dtype=torch.float32).uniform_(1.0, 16.0).log()
        )
        dt = torch.rand(kdim, dtype=torch.float32)
        dt = (dt * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).exp().clamp(min=1e-4)
        inv_dt = dt + (-(-dt).expm1()).log()
        self.dt_bias = nn.Parameter(inv_dt)

        # Output gated RMSNorm: fla FusedRMSNormGated on CUDA, weight-compatible on CPU
        try:
            FusedRMSNormGated = _get_fla()["FusedRMSNormGated"]
            self.output_fused_norm_gate: nn.Module = FusedRMSNormGated(
                hidden_size=cfg.kda_d_head, activation="sigmoid"
            )
            self._has_fused_norm_gate = True
        except Exception:
            # CPU-only environment without fla installed
            self.output_fused_norm_gate = _FallbackRMSNormGated(cfg.kda_d_head)
            self._has_fused_norm_gate = False

        self.output_projection = CastedLinear(kdim, cfg.d_model, init="kaiming_uniform")

    def forward(
        self,
        x: Tensor,
        cu_1d: Tensor | None,
        cu_cpu: Tensor | None,
    ) -> Tensor:
        B, T, _ = x.shape
        cfg = self.cfg
        H, D = cfg.kda_n_heads, cfg.kda_d_head

        q = self.query_projection(x)
        k = self.key_projection(x)
        v = self.value_projection(x)

        if x.is_cuda:
            fla = _get_fla()
            conv_kw: dict[str, Any] = {"activation": "silu", "cu_seqlens": cu_1d}
            if cu_cpu is not None:
                conv_kw["cu_seqlens_cpu"] = cu_cpu
            q, _ = fla["causal_conv1d"](x=q, weight=self.query_convolution.type_as(q), **conv_kw)
            k, _ = fla["causal_conv1d"](x=k, weight=self.key_convolution.type_as(k), **conv_kw)
            v, _ = fla["causal_conv1d"](x=v, weight=self.value_convolution.type_as(v), **conv_kw)
        else:
            q = _cpu_causal_conv1d_silu(q, self.query_convolution, cu_1d)
            k = _cpu_causal_conv1d_silu(k, self.key_convolution, cu_1d)
            v = _cpu_causal_conv1d_silu(v, self.value_convolution, cu_1d)

        g = self.forget_gate_projection(x)
        beta = self.beta_projection(x).sigmoid()
        og = self.output_gate_projection(x)

        head_shape = (B, T, H, D)
        q = q.view(head_shape)
        k = k.view(head_shape)
        v = v.view(head_shape)
        g = g.view(head_shape)
        og = og.view(head_shape)

        if x.is_cuda:
            fla = _get_fla()
            kda_kw: dict[str, Any] = dict(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.log_baseline_decay_rate,
                dt_bias=self.dt_bias,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                cu_seqlens=cu_1d,
            )
            if cu_cpu is not None:
                kda_kw["cu_seqlens_cpu"] = cu_cpu
            if cfg.kda_disable_recompute and torch.is_grad_enabled():
                kda_kw["disable_recompute"] = True
            y, _ = fla["chunk_kda"](**kda_kw)
            y = self.output_fused_norm_gate(y, og)
        else:
            y = _cpu_kda_reference(q, k, v, g, beta, self.log_baseline_decay_rate, self.dt_bias, cu_1d)
            w = self.output_fused_norm_gate.weight.type_as(y)
            y = F.rms_norm(y, (D,), weight=w) * torch.sigmoid(og)

        return self.output_projection(y.view(B, T, H * D))


class _FallbackRMSNormGated(nn.Module):
    """Parameter-compatible fallback for FusedRMSNormGated when fla is absent on CPU."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        return F.rms_norm(x, (self.hidden_size,), weight=self.weight.type_as(x), eps=self.eps) * torch.sigmoid(g)


class ReLUSquaredMLP(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.up = CastedLinear(cfg.d_model, cfg.d_mlp, init="kaiming_uniform")
        self.down = CastedLinear(cfg.d_mlp, cfg.d_model, init="kaiming_uniform")

    def forward(self, x: Tensor, use_compile: bool) -> Tensor:
        fn = _get_compiled_op("relu2_mlp", _mlp_impl, use_compile)
        return fn(x, self.up.weight, self.down.weight)


class Block(nn.Module):
    def __init__(self, cfg: TeacherConfig, layer: int, is_softmax: bool):
        super().__init__()
        self.layer = layer
        self.is_softmax = is_softmax
        self.attention: nn.Module = SoftmaxAttention(cfg) if is_softmax else KimiDeltaAttention(cfg)
        self.mlp = ReLUSquaredMLP(cfg)
        if cfg.use_attnres:
            self.q_mix = DepthQuery(cfg.d_model)
            self.q_mlp = DepthQuery(cfg.d_model)


# ---------------------------------------------------------------------------
# Full Mega-Teacher Model
# ---------------------------------------------------------------------------
class MegaTeacher(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.cfg = cfg
        softmax_set = set(cfg.softmax_layers)
        self._softmax_ve_index: list[int | None] = []
        ve_count = 0
        for layer in range(cfg.n_layers):
            if layer in softmax_set:
                self._softmax_ve_index.append(ve_count)
                ve_count += 1
            else:
                self._softmax_ve_index.append(None)

        self.embedding = PaketEmbedding(cfg)
        self.prior_embedding = CastedLinear(cfg.vocabulary_size, cfg.d_model, init="normal")
        self.value_embeddings = nn.ModuleList(
            [ValueEmbedding(cfg.vocabulary_size, cfg.n_kv_heads * cfg.d_head) for _ in range(ve_count)]
        )

        self.blocks = nn.ModuleList(
            [Block(cfg, layer=i, is_softmax=(i in softmax_set)) for i in range(cfg.n_layers)]
        )

        if cfg.use_attnres:
            self.q_final = DepthQuery(cfg.d_model)
        else:
            self.skip_connection_weights = nn.Parameter(torch.ones(cfg.n_layers // 2, dtype=torch.float32))

        self.unembedding = CastedLinear(cfg.d_model, cfg.vocabulary_size, init="kaiming_uniform")
        self.logit_mixing_head = CastedLinear(cfg.d_model, 1, init="zero")

    def _use_compile(self, device: torch.device) -> bool:
        return bool(self.cfg.compile_submodules and device.type == "cuda")

    def compute_last_activation(
        self,
        input_tokens: Tensor,
        priors: Tensor,
        cumulative_sequence_lengths: Tensor | None,
        cu_seqlens_cpu: Tensor | None = None,
    ) -> Tensor:
        assert input_tokens.ndim == 2
        B, T = input_tokens.shape
        cfg = self.cfg
        dev = input_tokens.device
        act_dtype = cfg.act_dtype
        use_compile = self._use_compile(dev)
        norm_fn = _get_compiled_op("rms_norm", _rms_norm_impl, use_compile)

        cu_1d: Tensor | None = None
        max_seqlen = T
        if cumulative_sequence_lengths is not None:
            assert cumulative_sequence_lengths.ndim == 2 and cumulative_sequence_lengths.size(0) == 1 and B == 1
            cu_1d = cumulative_sequence_lengths.squeeze(0).to(torch.int32)
            if cu_seqlens_cpu is not None and cu_seqlens_cpu.numel() > 1:
                max_seqlen = int((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item())
            else:
                max_seqlen = T

        # Embeddings (exact match to enwik9 packet stream: rms_norm(tok_emb) + rms_norm(prior_emb))
        tok_emb = norm_fn(self.embedding(input_tokens, act_dtype))
        prior_emb = norm_fn(self.prior_embedding(priors.to(act_dtype)))
        x = tok_emb + prior_emb

        # Precompute value embeddings, RoPE tables, doc reset mask, and optional Flex block mask
        ve_shape = (B, T, cfg.n_kv_heads, cfg.d_head)
        ves = [ve(input_tokens, act_dtype).view(ve_shape) for ve in self.value_embeddings]
        rope_sines, rope_cosines = make_rope_tables(
            T, cfg.d_head, cfg.rope_base, cfg.half_truncate_rope, act_dtype, dev
        )
        doc_reset = make_doc_reset_mask(T, cu_1d, dev)
        flex_mask = (
            make_flex_block_mask(cu_1d, T, cfg.window_size, dev)
            if (cfg.attention_impl == "flex_attention" and dev.type == "cuda" and cu_1d is not None)
            else None
        )

        ckpt_attn = self.training and torch.is_grad_enabled() and cfg.grad_ckpt == "all"
        ckpt_mlp = self.training and torch.is_grad_enabled() and cfg.grad_ckpt in ("mlp", "all")

        if cfg.use_attnres:
            done_blocks: list[Tensor] = [x]
            partial: Tensor | None = None
            blk_span = cfg.attnres_block
            for layer, block in enumerate(self.blocks):
                if blk_span > 0 and layer > 0 and layer % blk_span == 0 and partial is not None:
                    done_blocks.append(partial)
                    partial = None

                srcs = done_blocks if partial is None else done_blocks + [partial]
                h = attnres_mix(srcs, block.q_mix)
                out_attn = self._run_attention(
                    block, h, ves, rope_sines, rope_cosines, cu_1d, cu_seqlens_cpu,
                    max_seqlen, doc_reset, flex_mask, use_compile, ckpt_attn,
                )
                partial = out_attn if partial is None else partial + out_attn

                h = attnres_mix(done_blocks + [partial], block.q_mlp)
                out_mlp = self._run_mlp(block, h, use_compile, ckpt_mlp)
                partial = partial + out_mlp

            final_srcs = done_blocks if partial is None else done_blocks + [partial]
            return norm_fn(attnres_mix(final_srcs, self.q_final))

        # Standard residual + U-Net skips fallback
        skips: list[Tensor] = []
        n_half = cfg.n_layers // 2
        skip_dst_start = (cfg.n_layers + 1) // 2
        skw = self.skip_connection_weights.to(act_dtype)
        for layer, block in enumerate(self.blocks):
            if layer >= skip_dst_start:
                x = x + skw[layer - skip_dst_start] * skips.pop()
            x = x + self._run_attention(
                block, x, ves, rope_sines, rope_cosines, cu_1d, cu_seqlens_cpu,
                max_seqlen, doc_reset, flex_mask, use_compile, ckpt_attn,
            )
            x = x + self._run_mlp(block, x, use_compile, ckpt_mlp)
            if layer < n_half:
                skips.append(x)
        return norm_fn(x)

    def _run_attention(
        self,
        block: Block,
        h: Tensor,
        ves: list[Tensor],
        rope_sines: Tensor,
        rope_cosines: Tensor,
        cu_1d: Tensor | None,
        cu_cpu: Tensor | None,
        max_seqlen: int,
        doc_reset: Tensor,
        flex_mask: Any,
        use_compile: bool,
        use_ckpt: bool,
    ) -> Tensor:
        norm_fn = _get_compiled_op("rms_norm", _rms_norm_impl, use_compile)
        if block.is_softmax:
            ve_idx = self._softmax_ve_index[block.layer]
            assert ve_idx is not None
            ve = ves[ve_idx]

            def _fn(inp: Tensor, ve_t: Tensor) -> Tensor:
                return block.attention(
                    norm_fn(inp),
                    value_embedding=ve_t,
                    rope_sines=rope_sines,
                    rope_cosines=rope_cosines,
                    cu_1d=cu_1d,
                    max_seqlen=max_seqlen,
                    doc_reset=doc_reset,
                    flex_mask=flex_mask,
                    use_compile=use_compile,
                )

            if use_ckpt:
                return grad_checkpoint(_fn, h, ve, use_reentrant=False)  # type: ignore[return-value]
            return _fn(h, ve)

        def _kda_fn(inp: Tensor) -> Tensor:
            return block.attention(norm_fn(inp), cu_1d=cu_1d, cu_cpu=cu_cpu)

        if use_ckpt:
            return grad_checkpoint(_kda_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _kda_fn(h)

    def _run_mlp(self, block: Block, h: Tensor, use_compile: bool, use_ckpt: bool) -> Tensor:
        norm_fn = _get_compiled_op("rms_norm", _rms_norm_impl, use_compile)

        def _fn(inp: Tensor) -> Tensor:
            return block.mlp(norm_fn(inp), use_compile=use_compile)

        if use_ckpt:
            return grad_checkpoint(_fn, h, use_reentrant=False)  # type: ignore[return-value]
        return _fn(h)

    def last_activation_to_logits(self, last_activation: Tensor, priors: Tensor) -> Tensor:
        fn = _get_compiled_op("output_head", _head_impl, self._use_compile(last_activation.device))
        return fn(
            last_activation,
            priors,
            self.unembedding.weight,
            self.logit_mixing_head.weight,
            self.cfg.logit_softcap,
            self.cfg.prior_logprob_cap,
        )

    def compute_logits(
        self,
        input_tokens: Tensor,
        priors: Tensor,
        cumulative_sequence_lengths: Tensor | None,
        cu_seqlens_cpu: Tensor | None = None,
    ) -> Tensor:
        act = self.compute_last_activation(
            input_tokens=input_tokens,
            priors=priors,
            cumulative_sequence_lengths=cumulative_sequence_lengths,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        return self.last_activation_to_logits(act, priors)

    def forward(
        self,
        input_tokens: Tensor,
        priors: Tensor,
        loss_mask: Tensor,
        output_tokens: Tensor,
        cumulative_sequence_lengths: Tensor | None,
        cu_seqlens_cpu: Tensor | None = None,
        return_metrics: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        logits = self.compute_logits(
            input_tokens=input_tokens,
            priors=priors,
            cumulative_sequence_lengths=cumulative_sequence_lengths,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        V = logits.size(-1)
        flat_logits = logits.view(-1, V)
        flat_targets = output_tokens.flatten()
        flat_mask = loss_mask.flatten()

        ce = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        loss_sum = torch.where(flat_mask, ce, torch.zeros_like(ce)).sum()

        if not return_metrics:
            return loss_sum

        with torch.no_grad():
            scored_logits = flat_logits[flat_mask]
            n_scored = torch.tensor(scored_logits.size(0), dtype=torch.float64, device=logits.device)
            if scored_logits.size(0) > 0:
                lp = F.log_softmax(scored_logits, dim=-1)
                p = lp.exp()
                ent_sum = -(p * lp).sum(dim=-1).double().sum()
                top1_sum = p.amax(dim=-1).double().sum()
            else:
                ent_sum = torch.zeros((), dtype=torch.float64, device=logits.device)
                top1_sum = torch.zeros((), dtype=torch.float64, device=logits.device)
            metrics = {
                "ce_nats_sum": loss_sum.detach().double(),
                "entropy_nats_sum": ent_sum,
                "top1_prob_sum": top1_sum,
                "n_scored": n_scored,
            }
        return loss_sum, metrics


# ---------------------------------------------------------------------------
# Parameter count & VRAM estimator
# ---------------------------------------------------------------------------
def parameter_breakdown(model: MegaTeacher) -> dict[str, int]:
    buckets: dict[str, int] = {
        "embeddings": 0,
        "value_embeddings": 0,
        "softmax_attn": 0,
        "kda_attn": 0,
        "mlp": 0,
        "attnres_or_skips": 0,
        "output_head": 0,
    }
    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith(("embedding.", "prior_embedding.")):
            buckets["embeddings"] += n
        elif name.startswith("value_embeddings."):
            buckets["value_embeddings"] += n
        elif name.startswith(("unembedding.", "logit_mixing_head.")):
            buckets["output_head"] += n
        elif ".q_mix." in name or ".q_mlp." in name or name.startswith(("q_final.", "skip_connection_weights")):
            buckets["attnres_or_skips"] += n
        elif ".mlp." in name:
            buckets["mlp"] += n
        elif ".attention." in name:
            layer_idx = int(name.split(".")[1])
            if model.blocks[layer_idx].is_softmax:
                buckets["softmax_attn"] += n
            else:
                buckets["kda_attn"] += n
        else:
            raise AssertionError(f"Unclassified parameter: {name}")
    buckets["total"] = sum(buckets.values())
    return buckets


def estimate_vram_gb(
    cfg: TeacherConfig,
    n_params: int,
    micro_batch_tokens: int = 131072,
    grad_ckpt: str | None = None,
) -> dict[str, float]:
    """Analytic peak VRAM estimate (GB) for FP32 master weights + BF16 activations + FastMuon/AdamW."""
    ckpt = grad_ckpt if grad_ckpt is not None else cfg.grad_ckpt
    GiB = float(1 << 30)
    T = micro_batch_tokens
    D = cfg.d_model
    M = cfg.d_mlp
    L = cfg.n_layers
    L_kda = cfg.n_kda_layers
    L_sm = cfg.n_softmax_layers

    # Static: FP32 weights (4B) + FP32 grads (4B) + FastMuon 1x FP32 momentum (4B) + DDP bucket overhead (~0.4 GB)
    static_gb = (n_params * 12.0) / GiB + 0.4

    # Inputs + FP32 logits/CE backward workspace ([T, 208] * 4 tensors * 4B + priors)
    io_logits_gb = (T * (cfg.vocabulary_size * 18 + 32)) / GiB

    # AttnRes saved block summaries: (L // attnres_block + 1) tensors of [T, D] bf16
    n_summaries = (L // cfg.attnres_block + 1) if (cfg.use_attnres and cfg.attnres_block > 0) else (L // 2)
    resid_gb = (n_summaries * T * D * 2) / GiB

    # Per-layer saved activations (bf16 = 2B)
    # MLP saves input (D) + up-pre-act (M) + post-act (M) -> ~(D + 2*M) * 2B
    mlp_per_layer_gb = (T * (D + 2 * M) * 2) / GiB
    # KDA with disable_recompute=True saves q,k,v,g,og,conv-in/out + chunk intermediates (~14 * D * 2B)
    kda_per_layer_gb = (T * 14 * D * 2) / GiB
    # Softmax saves q,k,v,out,lse (~5 * D * 2B)
    sm_per_layer_gb = (T * 5 * D * 2) / GiB

    if ckpt == "all":
        # Only layer inputs + 1 active layer workspace
        act_gb = resid_gb + (L * T * D * 2) / GiB + max(kda_per_layer_gb, mlp_per_layer_gb)
    elif ckpt == "mlp":
        # KDA + Softmax kept; MLP recomputed (1 active MLP workspace)
        act_gb = resid_gb + L_kda * kda_per_layer_gb + L_sm * sm_per_layer_gb + mlp_per_layer_gb
    else:
        act_gb = resid_gb + L * mlp_per_layer_gb + L_kda * kda_per_layer_gb + L_sm * sm_per_layer_gb

    total_gb = static_gb + io_logits_gb + act_gb
    return {
        "static_weights_grads_opt_gb": round(static_gb, 2),
        "io_and_logits_gb": round(io_logits_gb, 2),
        "activations_gb": round(act_gb, 2),
        "estimated_peak_gb": round(total_gb, 2),
    }


def print_model_report(model: MegaTeacher, micro_batch_tokens: int = 131072) -> dict[str, Any]:
    bd = parameter_breakdown(model)
    vram_131k = {mode: estimate_vram_gb(model.cfg, bd["total"], 131072, mode) for mode in ("none", "mlp", "all")}
    vram_65k = {mode: estimate_vram_gb(model.cfg, bd["total"], 65536, mode) for mode in ("none", "mlp", "all")}
    report = {
        "config": model.cfg.to_dict(),
        "parameters": bd,
        "parameters_M": round(bd["total"] / 1e6, 3),
        "vram_estimate_gb": {"131072": vram_131k, "65536": vram_65k},
    }
    print(
        f"MegaTeacher: {bd['total']:,} params ({bd['total']/1e6:.3f}M) | "
        f"L={model.cfg.n_layers} ({model.cfg.n_kda_layers} KDA-64 + {model.cfg.n_softmax_layers} Softmax w={model.cfg.window_size}) "
        f"D={model.cfg.d_model} M={model.cfg.d_mlp} | grad_ckpt={model.cfg.grad_ckpt}",
        flush=True,
    )
    for k, v in bd.items():
        if k != "total":
            print(f"  {k:<20s}: {v:>12,} ({100.0 * v / bd['total']:5.2f}%)", flush=True)
    for mb_tok, table in ((131072, vram_131k), (65536, vram_65k)):
        line = " | ".join(f"{m}={table[m]['estimated_peak_gb']:.1f}GB" for m in ("none", "mlp", "all"))
        print(f"  Est VRAM @ {mb_tok:>6d} tok: {line}", flush=True)
    return report


# ---------------------------------------------------------------------------
# CLI self-test & sizing report
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Mega-Teacher architecture report & smoke test")
    p.add_argument("--preset", default="100m", choices=sorted(PRESETS))
    p.add_argument("--d-mlp", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--grad-ckpt", default="mlp", choices=("none", "mlp", "all"))
    p.add_argument("--smoke", action="store_true", help="Run a tiny forward+backward smoke test")
    p.add_argument("--json", action="store_true", help="Print JSON summary")
    args = p.parse_args()

    cfg = make_config(
        args.preset,
        d_mlp=args.d_mlp,
        n_layers=args.n_layers,
        d_model=args.d_model,
        grad_ckpt=args.grad_ckpt,
        compile_submodules=False,
    )
    model = MegaTeacher(cfg)
    rep = print_model_report(model)
    if args.json:
        print(json.dumps(rep, indent=2))

    if args.smoke:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scfg = make_config(
            "tiny",
            activation_dtype="bfloat16" if dev.type == "cuda" else "float32",
            attention_impl="flash_attention_2" if dev.type == "cuda" else "sdpa",
            compile_submodules=False,
        )
        sm = MegaTeacher(scfg).to(dev)
        T = 128
        # Build valid packed input tokens with 2 documents [0, 50, 128]
        tok = torch.randint(0, 216, (1, T), device=dev)
        p1 = torch.randint(0, 217, (1, T), device=dev)
        p2 = torch.randint(0, 217, (1, T), device=dev)
        mb = torch.randint(0, 209, (1, T), device=dev)
        mc = torch.randint(0, 16, (1, T), device=dev)
        packed = tok | (p1 << SHIFT_LAST) | (p2 << (SHIFT_LAST + TOKEN_BITS)) | (mb << SHIFT_MATCH) | (mc << SHIFT_LEN)
        priors = F.softmax(torch.randn(1, T, 208, device=dev), dim=-1).half()
        targets = torch.randint(0, 208, (1, T), device=dev)
        mask = torch.ones((1, T), dtype=torch.bool, device=dev)
        mask[0, 120:] = False
        cu = torch.tensor([[0, 50, T]], dtype=torch.int32, device=dev)
        cu_cpu = torch.tensor([0, 50, T], dtype=torch.int64)

        loss, metrics = sm(packed, priors, mask, targets, cu, cu_seqlens_cpu=cu_cpu, return_metrics=True)
        assert torch.isfinite(loss), f"non-finite loss: {loss}"
        loss.backward()
        n_grad = sum(1 for param in sm.parameters() if param.grad is not None and torch.isfinite(param.grad).all())
        assert n_grad == sum(1 for _ in sm.parameters()), "missing or non-finite gradients"

        # Verify document boundary isolation: mutating doc 1 (rows 50..127) must NOT change doc 0 logits (rows 0..49)!
        sm.eval()
        with torch.no_grad():
            l1 = sm.compute_logits(packed, priors, cu, cu_seqlens_cpu=cu_cpu)
            packed2 = packed.clone()
            packed2[0, 50:] = 0
            priors2 = priors.clone()
            priors2[0, 50:] = 1.0 / 208.0
            l2 = sm.compute_logits(packed2, priors2, cu, cu_seqlens_cpu=cu_cpu)
            doc0_diff = (l1[0, :50] - l2[0, :50]).abs().max().item()
            assert doc0_diff < 1e-5, f"Document leakage detected! max diff = {doc0_diff}"
        print(
            f"SMOKE PASS on {dev}: loss={loss.item():.4f} bpt={metrics['ce_nats_sum'].item()/(120*math.log(2)):.4f} "
            f"doc_isolation_diff={doc0_diff:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()

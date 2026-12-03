#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fixed Optimizer Grouping + Batched FastMuon for Mega-Teacher.

Key fix over stock pysrc/optimizer.py:
  - FastMuon ONLY optimizes true 2D hidden linear matrices inside transformer blocks
    (query/key/value/output projections, forget/output gate low-rank projections, MLP up/down),
    with smooth cosine weight-decay taper (0.1 -> 0.03).
  - AdamW (wd=0.01) optimizes 2D embedding & unembedding matrices.
  - AdamW (wd=0.0) optimizes:
      * KDA 1D depthwise conv weights (shape [D, 4], NOT hidden linear matrices!)
      * KDA beta_projection.weight (shape [H, D], extreme aspect-ratio control gate)
      * logit_mixing_head.weight (shape [1, D], scalar prior mixing control)
      * ALL 1D parameters: decay rates (log_baseline_decay_rate, dt_bias), norm weights
        (output_fused_norm_gate.weight), value_embedding_coefficients, AttnRes DepthQuery
        vectors (q_mix.w, q_mlp.w, q_final.w), skip_connection_weights, and any biases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

import torch
from torch import Tensor
from torch.nn import Parameter
from torch.optim import AdamW, Optimizer

if TYPE_CHECKING:
    from teacher_model import MegaTeacher

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _adjust_muon_lr(lr: float, adjust_lr_fn: str, shape: tuple[int, ...]) -> float:
    a, b = shape[0], shape[1]
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(a, b))
    if adjust_lr_fn == "original":
        return lr * math.sqrt(max(1.0, a / b))
    raise ValueError(f"Unknown adjust_lr_fn: {adjust_lr_fn!r}")


class FastMuon(Optimizer):
    """Shape-batched Newton-Schulz Muon (same algorithm as torch.optim.Muon / fastmuon.py).

    Batches all 2D matrices of identical shape into a single [N, R, C] tensor for momentum,
    5-step BF16 Newton-Schulz orthogonalization (bmm/baddbmm), and foreach weight updates.
    State layout uses per-parameter `state[p]['momentum_buffer']` views into the stacked
    buffer, so checkpoints serialize/deserialize cleanly with zero shape-cache entanglement.
    """

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 2e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = NS_COEFFS,
        ns_steps: int = 5,
        eps: float = 1e-7,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            ns_steps=ns_steps,
            eps=eps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"FastMuon only accepts 2D matrices, got shape {tuple(p.shape)}")

    def _shape_groups(self, group: dict[str, Any]) -> list[tuple[list[Parameter], bool, Tensor]]:
        params = [p for p in group["params"] if p.grad is not None]
        key = tuple(id(p) for p in params)
        cache = group.get("_shape_cache")
        if cache is not None and cache[0] == key and all(
            "momentum_buffer" in self.state[p] and self.state[p]["momentum_buffer"].data_ptr() == ptr
            for p, ptr in cache[2]
        ):
            return cache[1]

        by_shape: dict[tuple[int, int], list[Parameter]] = {}
        for p in params:
            by_shape.setdefault((p.shape[0], p.shape[1]), []).append(p)

        out: list[tuple[list[Parameter], bool, Tensor]] = []
        ptrs: list[tuple[Parameter, int]] = []
        for shape, ps in by_shape.items():
            stack = torch.zeros((len(ps),) + shape, dtype=ps[0].dtype, device=ps[0].device)
            for i, p in enumerate(ps):
                st = self.state[p]
                if "momentum_buffer" in st:
                    stack[i].copy_(st["momentum_buffer"])
                st["momentum_buffer"] = stack[i]
                ptrs.append((p, stack[i].data_ptr()))
            out.append((ps, shape[0] > shape[1], stack))

        group["_shape_cache"] = (key, out, ptrs)
        return out

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        for g in sd["param_groups"]:
            g.pop("_shape_cache", None)
        return sd

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            wd: float = group["weight_decay"]
            mom: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            a, b, c = group["ns_coefficients"]
            ns_steps: int = group["ns_steps"]
            eps: float = group["eps"]
            adj_fn: str = group["adjust_lr_fn"]

            for ps, transposed, buf in self._shape_groups(group):
                grads = torch.stack([p.grad for p in ps])
                buf.lerp_(grads, 1.0 - mom)
                upd = grads.lerp(buf, mom) if nesterov else buf
                x = upd.bfloat16()
                if transposed:
                    x = x.transpose(1, 2)
                nrm = torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp(min=eps)
                x = x / nrm
                for _ in range(ns_steps):
                    gm = torch.bmm(x, x.transpose(1, 2))
                    gu = torch.baddbmm(gm, gm, gm, beta=b, alpha=c)
                    x = torch.baddbmm(x, gu, x, beta=a)
                if transposed:
                    x = x.transpose(1, 2)
                adj = _adjust_muon_lr(lr, adj_fn, ps[0].shape)
                if wd > 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, list(x.unbind(0)), alpha=-adj)
        return loss


# ---------------------------------------------------------------------------
# Strict parameter grouping + LR / WD schedules
# ---------------------------------------------------------------------------
_NO_DECAY_SUBSTRINGS = (
    "query_convolution",
    "key_convolution",
    "value_convolution",
    "beta_projection",
    "logit_mixing_head",
    "log_baseline_decay_rate",
    "dt_bias",
    "output_fused_norm_gate",
    "value_embedding_coefficients",
    "q_mix",
    "q_mlp",
    "q_final",
    "skip_connection_weights",
)

_EMB_HEAD_PREFIXES = (
    "embedding.",
    "prior_embedding.",
    "value_embeddings.",
    "unembedding.",
)


@dataclass(frozen=True)
class OptimScheduleConfig:
    muon_lr: float = 2.0e-3
    adamw_lr: float = 1.5e-3
    warmup_epochs: float = 1.0
    total_epochs: float = 24.0
    warmup_start_mult: float = 0.05
    min_lr_mult: float = 0.05
    muon_wd_start: float = 0.10
    muon_wd_end: float = 0.03
    muon_momentum: float = 0.95
    adamw_wd: float = 0.01
    adamw_betas: tuple[float, float] = (0.95, 0.99)


def cosine_lr_multiplier(
    epoch_pos: float,
    warmup_epochs: float,
    total_epochs: float,
    warmup_start_mult: float = 0.05,
    min_lr_mult: float = 0.05,
) -> float:
    """Linear warmup over `warmup_epochs`, then cosine decay to `min_lr_mult` at `total_epochs`."""
    if warmup_epochs > 0.0 and epoch_pos < warmup_epochs:
        t = max(0.0, min(1.0, epoch_pos / warmup_epochs))
        return warmup_start_mult + (1.0 - warmup_start_mult) * t
    span = max(total_epochs - warmup_epochs, 1e-9)
    t = max(0.0, min(1.0, (epoch_pos - warmup_epochs) / span))
    return min_lr_mult + 0.5 * (1.0 - min_lr_mult) * (1.0 + math.cos(math.pi * t))


def cosine_wd_taper(epoch_pos: float, total_epochs: float, wd_start: float = 0.10, wd_end: float = 0.03) -> float:
    """Smooth cosine taper from wd_start (0.10) down to wd_end (0.03)."""
    t = max(0.0, min(1.0, epoch_pos / max(total_epochs, 1e-9)))
    return wd_end + 0.5 * (wd_start - wd_end) * (1.0 + math.cos(math.pi * t))


class TeacherOptimizers:
    def __init__(
        self,
        muon: FastMuon,
        adamw: AdamW,
        cfg: OptimScheduleConfig,
        group_report: dict[str, Any],
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.cfg = cfg
        self.group_report = group_report

    def update_schedule(self, epoch_pos: float) -> dict[str, float]:
        mult = cosine_lr_multiplier(
            epoch_pos=epoch_pos,
            warmup_epochs=self.cfg.warmup_epochs,
            total_epochs=self.cfg.total_epochs,
            warmup_start_mult=self.cfg.warmup_start_mult,
            min_lr_mult=self.cfg.min_lr_mult,
        )
        wd_muon = cosine_wd_taper(
            epoch_pos=epoch_pos,
            total_epochs=self.cfg.total_epochs,
            wd_start=self.cfg.muon_wd_start,
            wd_end=self.cfg.muon_wd_end,
        )
        lr_muon = self.cfg.muon_lr * mult
        lr_adamw = self.cfg.adamw_lr * mult

        for g in self.muon.param_groups:
            g["lr"] = lr_muon
            g["weight_decay"] = wd_muon
        self.adamw.param_groups[0]["lr"] = lr_adamw
        self.adamw.param_groups[0]["weight_decay"] = self.cfg.adamw_wd
        self.adamw.param_groups[1]["lr"] = lr_adamw
        self.adamw.param_groups[1]["weight_decay"] = 0.0
        return {
            "lr_mult": mult,
            "lr_muon": lr_muon,
            "lr_adamw": lr_adamw,
            "wd_muon": wd_muon,
        }

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])


def build_teacher_optimizers(model: MegaTeacher, cfg: OptimScheduleConfig, verbose: bool = True) -> TeacherOptimizers:
    muon_params: list[Parameter] = []
    muon_names: list[str] = []
    adamw_decay_params: list[Parameter] = []
    adamw_decay_names: list[str] = []
    adamw_nodecay_params: list[Parameter] = []
    adamw_nodecay_names: list[str] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay_named = any(tok in name for tok in _NO_DECAY_SUBSTRINGS)
        if p.ndim <= 1 or is_nodecay_named:
            adamw_nodecay_params.append(p)
            adamw_nodecay_names.append(name)
        elif name.startswith(_EMB_HEAD_PREFIXES):
            adamw_decay_params.append(p)
            adamw_decay_names.append(name)
        elif name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
            muon_names.append(name)
        else:
            raise AssertionError(f"Unexpected parameter not classified into an optimizer group: {name} {tuple(p.shape)}")

    # Strict invariants: zero conv, zero beta_projection, zero 1D in Muon!
    for n, p in zip(muon_names, muon_params):
        assert p.ndim == 2, f"Non-2D in Muon: {n}"
        assert "conv" not in n and "beta_projection" not in n, f"Forbidden param in Muon: {n}"

    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    m_ids = {id(p) for p in muon_params}
    ad_ids = {id(p) for p in adamw_decay_params}
    an_ids = {id(p) for p in adamw_nodecay_params}
    assert m_ids.isdisjoint(ad_ids) and m_ids.isdisjoint(an_ids) and ad_ids.isdisjoint(an_ids)
    assert (m_ids | ad_ids | an_ids) == all_ids

    use_fused = any(p.is_cuda for p in adamw_decay_params + adamw_nodecay_params)
    muon = FastMuon(
        muon_params,
        lr=cfg.muon_lr,
        weight_decay=cfg.muon_wd_start,
        momentum=cfg.muon_momentum,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = AdamW(
        [
            {"params": adamw_decay_params, "weight_decay": cfg.adamw_wd},
            {"params": adamw_nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.adamw_lr,
        betas=cfg.adamw_betas,
        fused=use_fused,
    )

    report = {
        "muon_2d_hidden": {
            "tensors": len(muon_params),
            "params": sum(p.numel() for p in muon_params),
            "wd": f"{cfg.muon_wd_start}->{cfg.muon_wd_end}",
            "sample": muon_names[:4],
        },
        "adamw_emb_head": {
            "tensors": len(adamw_decay_params),
            "params": sum(p.numel() for p in adamw_decay_params),
            "wd": cfg.adamw_wd,
            "sample": adamw_decay_names[:4],
        },
        "adamw_no_decay": {
            "tensors": len(adamw_nodecay_params),
            "params": sum(p.numel() for p in adamw_nodecay_params),
            "wd": 0.0,
            "sample": adamw_nodecay_names[:8],
        },
    }
    if verbose:
        print("Optimizer groups (fixed grouping verified):", flush=True)
        for k, v in report.items():
            print(f"  {k:<18s}: {v['tensors']:>4d} tensors | {v['params']:>12,} params | wd={v['wd']}", flush=True)
    return TeacherOptimizers(muon=muon, adamw=adamw, cfg=cfg, group_report=report)

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Static 16-layer Transformer (d=192, d_mlp=1024) Rate-Distortion QAT Trainer + FX2TFWP5 Exporter.

Trains the 16-layer hybrid transformer on the preprocessed enwik9 packet stream with:
  1. Uniform 4-bit per-row weight quantization ([-7..+7]) + signed BF16 scales.
  2. Optional FX2_ACT_U8 (--u8-mlp-down 1): unsigned [0..254] ReLU^2 activation quantization
     on all 16 mlp.down layers (exact native LSQ buckets=509 with qmax=254).
  3. Pooled soft-histogram C1 rate-distortion penalty with exact step-rate gradient
     (--step-rate 1, --lam 5.8e-9, --tau 0.25, zero weight decay on quantizer scales).
  4. Optional Mega-Teacher Top-32 knowledge distillation (--teacher-cache) with strictly
     proper causal PPMd-confidence gating alpha(x), annealed to 0 before pure-CE cooling.
  5. Exact FX2TFWP5 (.np2.c5) container export with dead-neuron pruning, bounded Lehmer
     bits-back permutation coding, bit-identical round-trip check, and 64-bit FNV-1a stamp.

Paths default to the in-repo upstream training tree (training/tf/3_train/) and can be
overridden via --train-tree / TFT_TREE.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import types
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent


def resolve_paths(train_tree_override: Optional[str] = None, *, validate: bool = False) -> Dict[str, Path]:
    entry_root = _REPO_ROOT / "training/tf/3_train"
    entry_tree = entry_root / "tree"
    entry_export = entry_root / "export"

    tft_env = train_tree_override or os.environ.get("TFT_TREE", "")
    if tft_env and Path(tft_env).is_dir():
        tft_tree = Path(tft_env).resolve()
    else:
        tft_tree = _REPO_ROOT / "training/tf/tree_upstream"

    if validate:
        missing = [d for d in ("pysrc", "tft", "zctx") if not (tft_tree / d).is_dir()]
        if missing:
            raise RuntimeError(
                f"Invalid TFT_TREE ({tft_tree}): missing required subdirectories {missing}. "
                "Assemble TFT_TREE from training/tf/tree_upstream + training/tf/tree_overlay + "
                "patch_paket11.py as documented in TRAINING.md (Prerequisites), then pass "
                "--train-tree or set TFT_TREE."
            )

    for p in (str(_HERE), str(entry_tree), str(tft_tree)):
        if p and Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    return dict(
        repo=_REPO_ROOT,
        train_dir=_HERE,
        tft_tree=tft_tree,
        entry_root=entry_root,
        entry_tree=entry_tree,
        entry_export=entry_export,
        np2_writer=_HERE / "export_np2.py",
    )


PATHS = resolve_paths()

from kd_utils import (  # noqa: E402
    FastMuon,
    TopKTeacherCache,
    causal_kd_alpha,
    resolve_batch_config,
    safe_prefetch,
)

LN2 = math.log(2.0)
TOTAL_ENWIK9_TOKENS = 487_298_491
SCALE_FLOOR = 2.0 ** -80
UNIFORM_W4_CENTERS = tuple(range(-7, 8))

# Canonical 16-layer d=192 d_mlp=1024 AttnRes-B2 static transformer spec
STATIC_TF_MODEL_CFG: Dict[str, Any] = {
    "overrides": {
        "n_key_value_heads": 1,
        "value_embedding_pattern": [
            None, None, None, 0,
            None, None, None, 1,
            None, None, None, 2,
            None, None, None, 3,
        ],
        "d_mlp": 1024,
        "skip_connections": False,
        "token_embedding_connections": False,
        "prior_logit_mixing": True,
        "window_size": 2048,
    },
    "arch": {
        "attnres": {
            "mode": "replace",
            "block": 2,
            "impl": "fused",
        }
    },
    "ve_sentinel": "clamp",
}


# --------------------------------------------------------------------------- utilities
def atomic_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_fnv1a64(path: Path) -> str:
    """Exact 64-bit FNV-1a fingerprint matching src/tf1/weights_io_compressed.cpp."""
    data = Path(path).read_bytes()
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"0x{h:016x}"


def clean_state_dict(raw: nn.Module) -> Dict[str, torch.Tensor]:
    """Return state_dict stripped of transient .qrow buffers."""
    return {
        k: v.detach().cpu()
        for k, v in raw.state_dict().items()
        if not k.endswith(".qrow")
    }


def export_qrow_dict(raw: nn.Module) -> Dict[str, np.ndarray]:
    """Extract current per-row qmax map in qrow.npz format."""
    out: Dict[str, np.ndarray] = {}
    for name, mod in raw.named_modules():
        if name.endswith(".quantize_weight") and hasattr(mod, "qrow"):
            out[name] = mod.qrow.detach().cpu().to(torch.float32).numpy()
    return out


# --------------------------------------------------------------------------- precision control
_ORIG_HOOKS: Dict[str, Any] = {}


def set_precision_mode(mode: str, device: torch.device) -> Dict[str, Any]:
    """Reversibly configure fast BF16 CUDA training mode vs strict IEEE FP32 eval mode."""
    import pysrc.model as pm
    from tft import config as tc
    import speedpatch

    if not _ORIG_HOOKS:
        _ORIG_HOOKS["make_config"] = tc.make_config
        _ORIG_HOOKS["chunk_linear"] = pm.chunk_kda
        _ORIG_HOOKS["causal_conv1d"] = pm.causal_conv1d
        _ORIG_HOOKS["lookup"] = speedpatch._lookup
        speedpatch.install_pkd(verbose=False)

    tc.make_config = _ORIG_HOOKS["make_config"]
    pm.chunk_kda = _ORIG_HOOKS["chunk_linear"]
    pm.causal_conv1d = _ORIG_HOOKS["causal_conv1d"]
    speedpatch._lookup = _ORIG_HOOKS["lookup"]

    info: Dict[str, Any] = dict(mode=mode, device=str(device))
    if mode == "bf16":
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            speedpatch.install(disable_recompute=True, verbose=False)
    elif mode == "fp32":
        os.environ["TRITON_F32_DEFAULT"] = "ieee"
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            speedpatch.install(disable_recompute=False, verbose=False)
            speedpatch._lookup = lambda ptr: None
        fla_patched = False
        _ieee_val: Any = "ieee"
        try:
            import triton.language as _tl
            _ieee_val = _tl.constexpr("ieee")
        except Exception:
            pass
        try:
            import fla.ops.kda.chunk_intra as _chunk_intra
            _chunk_intra.SOLVE_TRIL_DOT_PRECISION = _ieee_val
            fla_patched = True
        except Exception:
            pass
        try:
            import fla.ops.common.chunk_scaled_dot_kkt as _kkt
            if hasattr(_kkt, "DOT_PRECISION"):
                _kkt.DOT_PRECISION = _ieee_val
        except Exception:
            pass
        info["fla_solve_tril_ieee"] = fla_patched
    else:
        raise ValueError(f"Unknown precision mode: {mode!r}")
    return info


# --------------------------------------------------------------------------- model & quantizers
def install_fx2_act_u8_(raw: nn.Module, halve_init_scale: bool = True, is_main: bool = True) -> int:
    """Enable FX2_ACT_U8: native Quantize buckets=509 (qmax=+254, exact LSQ backward) on all 16 mlp.down layers.

    Because ReLU^2 activations are non-negative, symmetric [-254, +254] uses only [0..254],
    matching the unsigned 8-bit activation kernel in src/tf1/opt/qmat_dense.cpp and qmat_sparse.cpp.
    """
    from pysrc.quantization import Quantize

    n = 0
    for name, mod in raw.named_modules():
        if not name.endswith(".mlp.down.quantize_activation"):
            continue
        mod.quant = dc_replace(mod.quant, buckets=509)
        mod.forward = types.MethodType(Quantize.forward, mod)
        if halve_init_scale:
            with torch.no_grad():
                mod.scale.data.mul_(0.5)
        n += 1
    if is_main:
        print(
            f"[FX2_ACT_U8] Installed buckets=509 (qmax=254) on {n} mlp.down layers "
            f"(halve_init_scale={int(halve_init_scale)})",
            flush=True,
        )
    return n


def build_static_model(
    *,
    source_model: Path,
    qrow_path: Path,
    phase: str,
    device: torch.device,
    reset_caps_to_7: bool = False,
    grad_ckpt: bool = False,
    is_main: bool = True,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Build 16x1024 d=192 AttnRes-B2 model, load weights, and install qrow + uniform W4 quantizers."""
    import arch
    import rx3

    cfgj = copy.deepcopy(STATIC_TF_MODEL_CFG)
    cfgj["overrides"]["gradient_checkpointing"] = bool(grad_ckpt) and (phase == "qat")
    cfgj["arch"]["attnres"]["impl"] = "naive" if (phase == "fp32" or device.type != "cuda") else "fused"
    if cfgj["overrides"]["gradient_checkpointing"]:
        os.environ["TF2_AR_CKPT"] = "1"

    raw, mc = rx3.build_model(cfgj, phase, device, is_main)
    arch.install(raw, mc, cfgj["arch"], is_main)
    if device.type != "cuda" or phase == "fp32":
        arch.IMPL = "naive"

    rx3.load_init(raw, str(source_model), True, device, is_main)
    n_q = rx3.install_mixed(raw, str(qrow_path), is_main)
    assert n_q == 155, f"Expected 155 weight quantizers, got {n_q}"

    cap_before: Dict[int, int] = {}
    cap_after: Dict[int, int] = {}
    reset_rows = 0
    for name, mod in raw.named_modules():
        if not name.endswith(".quantize_weight") or not hasattr(mod, "qrow"):
            continue
        vals, cnts = torch.unique(mod.qrow.detach().cpu(), return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            cap_before[int(v)] = cap_before.get(int(v), 0) + int(c)
        if reset_caps_to_7:
            low = mod.qrow < 7.0
            n_low = int(low.sum().item())
            if n_low > 0:
                mod.qrow.data.clamp_(min=7.0)
                reset_rows += n_low
        vals2, cnts2 = torch.unique(mod.qrow.detach().cpu(), return_counts=True)
        for v, c in zip(vals2.tolist(), cnts2.tolist()):
            cap_after[int(v)] = cap_after.get(int(v), 0) + int(c)

    if device.type == "cuda" and phase == "qat":
        import fakequant

        na, nw = fakequant.install(raw, verbose=is_main)
        q_info = dict(fused_act=na, fused_weight=nw)
    else:
        q_info = dict(fused_act=0, fused_weight=0)

    meta = dict(
        n_params=sum(p.numel() for p in raw.parameters()),
        n_weight_quantizers=n_q,
        cap_before=cap_before,
        cap_after=cap_after,
        reset_rows=reset_rows,
        grad_ckpt=bool(cfgj["overrides"]["gradient_checkpointing"]),
        quantizer_install=q_info,
    )
    if is_main:
        print(
            f"MODEL params={meta['n_params']:,} qrow_before={cap_before} "
            f"qrow_after={cap_after} reset_rows={reset_rows} grad_ckpt={int(meta['grad_ckpt'])}",
            flush=True,
        )
    return raw, mc, meta


@torch.no_grad()
def guard_scales(raw: nn.Module) -> int:
    """Sign-preserving scale magnitude floor (preserves negative signed weight scales)."""
    from pysrc.quantization import Quantize

    hits = 0
    for name, mod in raw.named_modules():
        if not isinstance(mod, Quantize):
            continue
        s = mod.scale
        assert bool(torch.isfinite(s).all()), f"Non-finite scale in {name}"
        if mod.batched:
            bad = s < SCALE_FLOOR
            n_bad = int(bad.sum().item())
            if n_bad:
                s.clamp_min_(SCALE_FLOOR)
                hits += n_bad
        else:
            bad = s.abs() < SCALE_FLOOR
            n_bad = int(bad.sum().item())
            if n_bad:
                sgn = torch.where(s >= 0, torch.ones_like(s), -torch.ones_like(s))
                s.copy_(torch.where(bad, sgn * SCALE_FLOOR, s))
                hits += n_bad
    return hits


@torch.no_grad()
def hard_snap_model_(raw: nn.Module) -> Dict[str, Any]:
    """Snap latent weights to exact integer grid * BF16 scale, and activation scales to BF16."""
    from pysrc.quantization import Quantize

    mods = dict(raw.named_modules())
    n_w = 0
    n_a = 0
    max_abs_int = 0
    for name, mod in mods.items():
        if not isinstance(mod, Quantize):
            continue
        s_bf16 = mod.scale.detach().bfloat16().float()
        mod.scale.copy_(s_bf16)
        if mod.batched:
            n_a += 1
            continue
        owner_name = name[: -len(".quantize_weight")]
        w = mods[owner_name].weight
        q_ints = mod(w, None, True)
        max_abs_int = max(max_abs_int, int(q_ints.abs().max().item()))
        s_col = s_bf16.reshape(-1, 1).to(w.dtype)
        w.copy_(q_ints.to(w.dtype) * s_col)
        n_w += 1
    return dict(snapped_weights=n_w, snapped_activations=n_a, max_abs_int=max_abs_int)


# --------------------------------------------------------------------------- signed-scale C1 rate controller
class UniformRateController:
    """Pooled soft-histogram C1 entropy rate penalty on uniform integer codes [-7..+7].

    Supports signed BF16 per-row weight scales and exact step-rate gradient
    d(rate)/ds_r = -sum_c (w_{r,c}/s_r) * g_w_{r,c} preconditioned by 1 / sqrt(numel * qmax_r).
    """

    def __init__(
        self,
        raw: nn.Module,
        *,
        tau: float = 0.25,
        step_rate: bool = True,
        zero_rows_log2: float = -20.0,
        chunk_elements: int = 65536,
    ) -> None:
        self.raw = raw
        self.tau = float(tau)
        self.step_rate = bool(step_rate)
        self.zero_rows_log2 = float(zero_rows_log2)
        self.chunk_elements = int(chunk_elements)

        mods = dict(raw.named_modules())
        self.records: List[Dict[str, Any]] = []
        self.included_weights = 0
        self.total_weights = 0

        for name, mod in mods.items():
            if not name.endswith(".quantize_weight") or getattr(mod, "batched", False):
                continue
            owner_name = name[: -len(".quantize_weight")]
            w = mods[owner_name].weight
            assert w.ndim == 2, (owner_name, w.shape)
            s_bf16 = mod.scale.detach().bfloat16().float().reshape(-1)
            if ".mlp." not in name:
                active_rows = s_bf16.abs() >= (2.0 ** self.zero_rows_log2)
            else:
                active_rows = torch.ones_like(s_bf16, dtype=torch.bool)
            self.records.append(
                dict(
                    name=owner_name + ".weight",
                    quant_name=name,
                    weight=w,
                    scale=mod.scale,
                    qrow=mod.qrow,
                    active_rows=active_rows.to(w.device),
                )
            )
            self.total_weights += w.numel()
            self.included_weights += int(active_rows.sum().item()) * w.shape[1]

        self.device = self.records[0]["weight"].device
        self.centers = torch.tensor(UNIFORM_W4_CENTERS, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _eval_pool(self, w_eff: torch.Tensor, s_abs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = w_eff.numel()
        centers = self.centers
        L = centers.numel()
        max_c = float(centers[-1].item())
        lim = max_c + 12.0

        counts = torch.zeros((L,), dtype=torch.float64, device=self.device)
        for b in range(0, n, self.chunk_elements):
            e = min(b + self.chunk_elements, n)
            x = (w_eff[b:e] / s_abs[b:e]).clamp(-lim, lim)
            d = x[:, None] - centers[None, :]
            a = ((-d * d) / self.tau).softmax(dim=-1)
            counts.add_(a.sum(dim=0, dtype=torch.float64))
        probs = (counts / max(n, 1)).to(torch.float32)
        logp = torch.where(probs > 0, probs.log2(), torch.zeros_like(probs))
        rate = -(counts * logp.double()).sum().to(torch.float32)

        g_weff = torch.empty_like(w_eff)
        for b in range(0, n, self.chunk_elements):
            e = min(b + self.chunk_elements, n)
            x_raw = w_eff[b:e] / s_abs[b:e]
            in_clamp = (x_raw >= -lim) & (x_raw <= lim)
            x = x_raw.clamp(-lim, lim)
            d = x[:, None] - centers[None, :]
            a = ((-d * d) / self.tau).softmax(dim=-1)
            ed = (a * d).sum(dim=-1, keepdim=True)
            g = (-2.0 / self.tau) * (a * (ed - d) * logp[None, :]).sum(dim=-1) / s_abs[b:e]
            g_weff[b:e] = torch.where(in_clamp, g, torch.zeros_like(g))
        return rate, g_weff

    @torch.no_grad()
    def add_grad(self, lam: float, n_scored_global: float, grad_accum: int, world: int) -> Dict[str, Any]:
        lam = float(lam)
        if lam <= 0.0:
            return dict(applied=0, coefficient=0.0, rate_bits=0.0, proxy_B=0.0)

        grad_normalizer = float(n_scored_global) / float(grad_accum * world)
        coeff = lam * grad_normalizer
        if coeff <= 0.0:
            return dict(applied=0, coefficient=0.0, rate_bits=0.0, proxy_B=0.0)

        max_c = float(self.centers[-1].item())
        lim = max_c + 12.0

        w_parts, s_parts, slice_info = [], [], []
        off = 0
        for ri, rec in enumerate(self.records):
            w = rec["weight"].detach().float()
            s_bf16 = rec["scale"].detach().reshape(-1).bfloat16().float()
            active_r = rec["active_rows"] & (s_bf16.abs() >= SCALE_FLOOR)
            if not bool(active_r.any()):
                continue
            sgn = torch.where(s_bf16 >= 0, torch.ones_like(s_bf16), -torch.ones_like(s_bf16))
            s_abs = s_bf16.abs().clamp_min(1e-30)

            w_act = w[active_r] * sgn[active_r, None]
            s_act = s_abs[active_r, None].expand_as(w_act)
            n_el = w_act.numel()
            w_parts.append(w_act.reshape(-1))
            s_parts.append(s_act.reshape(-1))
            slice_info.append((ri, off, n_el, active_r, sgn, s_bf16))
            off += n_el

        if not w_parts:
            return dict(applied=0, coefficient=coeff, rate_bits=0.0, proxy_B=0.0)

        w_cat = torch.cat(w_parts).contiguous()
        s_cat = torch.cat(s_parts).contiguous()
        assert bool(torch.isfinite(w_cat).all() & torch.isfinite(s_cat).all())

        rate_p, g_weff_cat = self._eval_pool(w_cat, s_cat)
        assert bool(torch.isfinite(rate_p) & torch.isfinite(g_weff_cat).all())
        total_rate = float(rate_p.item())

        for ri, off_i, n_el, active_r, sgn, s_bf16 in slice_info:
            rec = self.records[ri]
            w_param = rec["weight"]
            s_param = rec["scale"]
            cols = w_param.shape[1]
            g_weff_act = g_weff_cat[off_i : off_i + n_el].view(-1, cols)
            g_w_act = g_weff_act * sgn[active_r, None]

            if w_param.requires_grad:
                g_w_full = torch.zeros_like(w_param, dtype=torch.float32)
                g_w_full[active_r] = g_w_act
                if w_param.grad is None:
                    w_param.grad = g_w_full.to(w_param.dtype).mul(coeff)
                else:
                    w_param.grad.add_(g_w_full.to(w_param.dtype), alpha=coeff)

            if self.step_rate and s_param.requires_grad:
                w_act_orig = w_param.detach().float()[active_r]
                x_act = (w_act_orig / s_bf16[active_r, None]).clamp(-lim, lim)
                gs_act = -(x_act * g_w_act).sum(dim=1)
                q_act = rec["qrow"].detach().float()[active_r].clamp_min(1.0)
                gs_act = gs_act / torch.sqrt(w_param.numel() * q_act)
                gs_full = torch.zeros(w_param.shape[0], device=self.device, dtype=torch.float32)
                gs_full[active_r] = gs_act
                gs_full = gs_full.reshape_as(s_param).to(s_param.dtype)
                assert bool(torch.isfinite(gs_full).all()), f"Non-finite step-rate grad in {rec['name']}"
                if s_param.grad is None:
                    s_param.grad = gs_full.mul(coeff)
                else:
                    s_param.grad.add_(gs_full, alpha=coeff)

        return dict(
            applied=1,
            coefficient=coeff,
            rate_bits=total_rate,
            proxy_B=total_rate / 8.0,
            included_weights=self.included_weights,
        )

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, Any]:
        """Compute exact hard symbol entropy H0 (bytes) across all active weights."""
        L = len(UNIFORM_W4_CENTERS)
        half = L // 2
        counts = np.zeros(L, dtype=np.int64)
        for rec in self.records:
            w = rec["weight"].detach().float()
            s = rec["scale"].detach().reshape(-1).bfloat16().float()
            active_r = rec["active_rows"] & (s.abs() >= SCALE_FLOOR)
            if not bool(active_r.any()):
                continue
            qmax = rec["qrow"].detach().float()[active_r].reshape(-1, 1)
            q = torch.clamp(torch.round(w[active_r] / s[active_r].reshape(-1, 1)), -qmax, qmax)
            idx = q.to(torch.int64).cpu().numpy() + half
            counts += np.bincount(idx.reshape(-1), minlength=L)
        n = int(counts.sum())
        p = counts / max(n, 1)
        nz = p > 0
        h0_bpc = float(-(p[nz] * np.log2(p[nz])).sum()) if n > 0 else 0.0
        bits = h0_bpc * n
        return dict(
            hard_H0_B=bits / 8.0,
            hard_H0_bpc=h0_bpc,
            active_weights=n,
            zero_frac=float(counts[half] / max(n, 1)),
        )


# --------------------------------------------------------------------------- DDP wrapper & optimizers
class QatTrainWrapper(nn.Module):
    def __init__(self, raw: nn.Module) -> None:
        super().__init__()
        self.raw = raw

    def forward(
        self,
        *,
        input_tokens: torch.Tensor,
        priors: torch.Tensor,
        loss_mask: torch.Tensor,
        output_tokens: torch.Tensor,
        cumulative_sequence_lengths: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor:
        if return_logits:
            return self.raw.compute_logits(
                input_tokens=input_tokens,
                priors=priors,
                cumulative_sequence_lengths=cumulative_sequence_lengths,
                override_window_size=None,
            )
        return self.raw(
            input_tokens=input_tokens,
            priors=priors,
            loss_mask=loss_mask,
            output_tokens=output_tokens,
            cumulative_sequence_lengths=cumulative_sequence_lengths,
            override_window_size=None,
        )


def make_qat_optimizers(
    raw: nn.Module,
    multiplier_fn,
    *,
    base_lr: float = 0.0005,
    wd_muon: float = 0.0,
    wd_adamw: float = 0.0,
    wd_scales: float = 0.0,
    device: torch.device,
):
    """Build Muon + AdamW with separate decay groups (quantizer scales default to wd=0.0)."""
    import pysrc.optimizer as po
    from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers as mk_opts
    from pysrc.quantization import Quantize

    if device.type == "cuda":
        import fastmuon

        fastmuon.install(False)
    else:
        po.Muon = FastMuon

    opts = mk_opts(
        raw,
        OptimizerConfig(
            learning_rate_multiplier_schedule=lambda _: multiplier_fn(),
            second_order_config=MuonConfig(
                base_learning_rate=base_lr,
                weight_decay=wd_muon,
                momentum=0.95,
                adjust_lr_fn="match_rms_adamw",
            ),
            adamw_config=AdamWConfig(
                base_learning_rate=base_lr,
                weight_decay=wd_adamw,
                betas=(0.95, 0.99),
            ),
        ),
    )

    scale_ids = {id(m.scale) for m in raw.modules() if isinstance(m, Quantize)}
    opt = opts.adamw
    assert len(opt.param_groups) == 1
    all_p = opt.param_groups[0]["params"]
    mat_p = [p for p in all_p if p.ndim > 1 and id(p) not in scale_ids]
    vec_p = [p for p in all_p if p.ndim <= 1 and id(p) not in scale_ids]
    scl_p = [p for p in all_p if id(p) in scale_ids]
    assert len(scl_p) == len(scale_ids)

    opt.param_groups[0]["params"] = mat_p
    opt.param_groups[0]["weight_decay"] = float(wd_adamw)
    if vec_p:
        opt.add_param_group(dict(params=vec_p, weight_decay=0.0))
    if scl_p:
        opt.add_param_group(dict(params=scl_p, weight_decay=float(wd_scales)))

    return opts, dict(
        muon_tensors=sum(len(g["params"]) for g in opts.second_order.param_groups),
        adamw_mat=len(mat_p),
        adamw_vec=len(vec_p),
        adamw_scales=len(scl_p),
        wd_scales=float(wd_scales),
    )


def cosine_lr_multiplier(step_idx: int, total_steps: int, lr_from: float, lr_to: float) -> float:
    if total_steps <= 1:
        return float(lr_to)
    t = min(max(step_idx / float(total_steps - 1), 0.0), 1.0)
    return float(lr_to + (lr_from - lr_to) * 0.5 * (1.0 + math.cos(math.pi * t)))


def teacher_base_alpha(
    epoch_f: float,
    *,
    alpha_start: float,
    zero_epoch: float,
    schedule: str = "cosine",
) -> float:
    if alpha_start <= 0.0 or zero_epoch <= 0.0 or epoch_f >= zero_epoch:
        return 0.0
    t = min(max(epoch_f / zero_epoch, 0.0), 1.0)
    if schedule == "linear":
        return float(alpha_start * (1.0 - t))
    return float(alpha_start * 0.5 * (1.0 + math.cos(math.pi * t)))


def iter_qat_batches(
    data,
    groups: List[List[List[int]]],
    rank: int,
    world: int,
    device: torch.device,
    teacher_cache: Optional[TopKTeacherCache],
    want_teacher: bool,
):
    for step_groups in groups:
        my_arts = [arts for i, arts in enumerate(step_groups) if i % world == rank]
        mbs = []
        t_slices = []
        for arts in my_arts:
            mb = data._make_micro_batch(arts)
            mbs.append(mb)
            if want_teacher and teacher_cache is not None:
                t_slices.append(teacher_cache.gather_microbatch(arts, mb.loss_mask[0], device))
            else:
                t_slices.append(None)
        yield mbs, t_slices


# --------------------------------------------------------------------------- optional panel evaluation
@torch.no_grad()
def evaluate_panel(
    raw: nn.Module,
    data,
    device: torch.device,
    panel_path: Path,
    *,
    label: str = "model",
    max_docs: int = 0,
) -> Dict[str, Any]:
    """Strict IEEE-FP32 document-panel evaluation."""
    assert panel_path.is_file(), f"Missing panel manifest: {panel_path}"
    was_training = raw.training
    raw.eval()
    t0 = time.perf_counter()

    rows = [c for c in json.loads(panel_path.read_text(encoding="utf-8"))["rows"] if c["scope"] == "main"]
    if max_docs > 0:
        rows = rows[:max_docs]

    total_bits = 0.0
    total_scored = 0
    doc_reports = []
    for c in rows:
        doc = int(c["doc"])
        n = int(c["fed"])
        tok, _target, y, mask, _src, prior = data.zeilen(doc)
        y_n = y[:n].astype("<i8")
        mask_n = mask[:n]
        p = np.array(data._priors[np.maximum(prior[:n] - 1, 0)], copy=True)
        p[prior[:n] < 1] = data._prior0_np

        n_pad = ((n + 127) // 128) * 128
        if n_pad > n:
            tok_pad = np.zeros(n_pad, dtype=np.int64)
            tok_pad[:n] = tok[:n]
            p_pad = np.zeros((n_pad, p.shape[1]), dtype=np.float32)
            p_pad[:n] = p
            p_pad[n:, 0] = 1.0
            cu_dev = torch.tensor([[0, n, n_pad]], dtype=torch.int32, device=device)
        else:
            tok_pad = np.ascontiguousarray(tok[:n])
            p_pad = np.ascontiguousarray(p)
            cu_dev = torch.tensor([[0, n]], dtype=torch.int32, device=device)

        t_dev = torch.from_numpy(tok_pad).to(device=device, dtype=torch.int64)[None]
        p_dev = torch.from_numpy(p_pad).to(device=device, dtype=torch.float32)[None]
        y_dev = torch.from_numpy(np.ascontiguousarray(y_n)).to(device=device, dtype=torch.int64)
        m_dev = torch.from_numpy(np.ascontiguousarray(mask_n)).to(device=device, dtype=torch.bool)

        logits = raw.compute_logits(
            input_tokens=t_dev,
            priors=p_dev,
            cumulative_sequence_lengths=cu_dev,
            override_window_size=None,
        )[0, :n].float()
        ce_bits = F.cross_entropy(logits, y_dev, reduction="none").double() / LN2
        db = float(ce_bits[m_dev].sum().item())
        dc = int(m_dev.sum().item())
        total_bits += db
        total_scored += dc
        doc_reports.append(dict(doc=doc, group=c.get("group"), scored=dc, bits=db, bpt=db / max(dc, 1)))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    if was_training:
        raw.train()

    res = dict(
        label=label,
        docs=len(doc_reports),
        scored=total_scored,
        bpt=total_bits / max(total_scored, 1),
        seconds=elapsed,
        documents=doc_reports,
    )
    print(f"PANEL [{label}] docs={res['docs']} scored={res['scored']:,} bpt={res['bpt']:.6f} time={elapsed:.1f}s", flush=True)
    return res


def paired_panel_delta(cand: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    c_docs = {d["doc"]: d for d in cand["documents"]}
    r_docs = {d["doc"]: d for d in ref["documents"]}
    common = sorted(set(c_docs) & set(r_docs))
    dbits = np.array([c_docs[d]["bits"] - r_docs[d]["bits"] for d in common], dtype=np.float64)
    sc = np.array([c_docs[d]["scored"] for d in common], dtype=np.float64)
    tot_sc = float(sc.sum())
    delta_bpt = float(dbits.sum() / tot_sc)
    resid = dbits - delta_bpt * sc
    n = len(common)
    se_bpt = float(math.sqrt((n / max(n - 1, 1)) * float((resid * resid).sum())) / tot_sc) if n > 1 else 0.0
    return dict(delta_bpt=delta_bpt, se_bpt=se_bpt, docs_improved=int((dbits < 0).sum()), docs_total=n)


# --------------------------------------------------------------------------- FX2TFWP5 .np2.c5 export
def _run_logged(cmd: Sequence[str], log_path: Path, env: Dict[str, str], cwd: Optional[Path] = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        res = subprocess.run(
            list(cmd),
            env=env,
            cwd=str(cwd) if cwd else None,
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if res.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"Export command failed (rc={res.returncode}): {cmd}\n--- log tail ---\n{tail}")


def export_fx2tfwp5_np2(
    *,
    model_path: Path,
    qrow_path: Path,
    out_dir: Path,
    export_device: str = "cpu",
) -> Dict[str, Any]:
    """Run the FX2TFWP5 .np2.c5 container pipeline with dead-neuron pruning & Lehmer bits-back.

    Pipeline:
      1. export_v3_ar.py         -> raw/weights-poc8m_w2048.bin (FX2TFW01) + .bin.json
      2. export4/export.sh       -> c4/weights-poc8m_w2048_pruned_v4.c4 (BF16 + prune + zero-rows)
      3. convert_container_v5.py -> v5.c5 (FX2TFWC5)
      4. train/export_np2.py     -> weights.np2.c5 (FX2TFWP5, bounded Lehmer K, verified bit-exact)
    """
    exp_dir = out_dir / "export"
    raw_dir = exp_dir / "raw"
    c4_dir = exp_dir / "c4"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    c4_dir.mkdir(parents=True, exist_ok=True)

    ex = PATHS["entry_export"]
    entry_tree = PATHS["entry_tree"]
    tft_tree = PATHS["tft_tree"]
    py = sys.executable

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(tft_tree), str(entry_tree)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = ":".join(pp_parts)
    env["TFT_TREE"] = str(tft_tree)
    env["ENTRY_TRAIN_TREE"] = str(entry_tree)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cfg_src = PATHS["entry_root"] / "chain/08_export.json"
    exp_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    exp_cfg["out"] = str(exp_dir)
    exp_cfg["mixed"] = str(qrow_path)

    sd = torch.load(model_path, map_location="cpu", weights_only=True)
    qnpz = np.load(qrow_path)
    need_temp = False
    for qname in qnpz.files:
        qk = qname + ".qrow"
        if qk not in sd:
            sd[qk] = torch.from_numpy(np.asarray(qnpz[qname], dtype=np.float32).reshape(-1))
            need_temp = True
    export_model_path = model_path
    if need_temp:
        export_model_path = exp_dir / "model_for_export.tch"
        atomic_torch(export_model_path, sd)

    exp_cfg_path = exp_dir / "cfg.json"
    atomic_json(exp_cfg_path, exp_cfg)

    raw_env = dict(env, EXPORT_DEVICE=export_device)
    _run_logged(
        [py, "-B", str(ex / "export_v3_ar.py"), str(exp_cfg_path), str(export_model_path), str(raw_dir)],
        exp_dir / "raw.log",
        env=raw_env,
        cwd=ex,
    )
    raw_bin = raw_dir / "weights-poc8m_w2048.bin"
    assert raw_bin.is_file() and (raw_dir / "weights-poc8m_w2048.bin.json").is_file()

    if export_device == "cpu":
        ex4_dir = str(ex / "export4")
        if ex4_dir not in sys.path:
            sys.path.insert(0, ex4_dir)
        import weights_compress_v3 as wc3
        from pysrc import export_weights as ew

        tensors = ew.read_tensor_file(str(raw_bin))
        if "rope.inv_freq" in tensors and "rope.sin" in tensors and "rope.cos" in tensors:
            inv = tensors["rope.inv_freq"][1]
            n_pos = tensors["rope.sin"][1].shape[0]
            tensors["rope.sin"] = (tensors["rope.sin"][0], wc3.cuda_rope_table(inv, n_pos, cos=False))
            tensors["rope.cos"] = (tensors["rope.cos"][0], wc3.cuda_rope_table(inv, n_pos, cos=True))
            ew.write_tensor_file(str(raw_bin), [(k, c, a) for k, (c, a) in tensors.items()])

    c4_env = dict(env, TREE=str(tft_tree), PYTHON=py, CUDA_VISIBLE_DEVICES="")
    _run_logged(
        ["bash", str(ex / "export4/export.sh"), str(raw_bin), str(c4_dir)],
        exp_dir / "c4.log",
        env=c4_env,
    )
    c4_path = c4_dir / "weights-poc8m_w2048_pruned_v4.c4"
    assert c4_path.is_file()

    v5_path = exp_dir / "v5.c5"
    _run_logged(
        [py, "-B", str(ex / "export4/convert_container_v5.py"), str(c4_path), str(v5_path)],
        exp_dir / "v5.log",
        env=dict(env, CUDA_VISIBLE_DEVICES=""),
    )
    assert v5_path.is_file()

    np2_partial = exp_dir / "weights.np2.c5.partial"
    np2_final = out_dir / "weights.np2.c5"
    carry_path = exp_dir / "np2_carry.json"
    writer = PATHS["np2_writer"]
    assert writer.is_file(), f"Missing NP2 writer at {writer}"
    _run_logged(
        [py, "-B", str(writer), "np", str(v5_path), str(np2_partial), "k", "fw", "np2", "dead"],
        exp_dir / "np2.log",
        env=dict(env, CUDA_VISIBLE_DEVICES="", NP2_CARRY_REPORT=str(carry_path)),
    )
    np2_log = (exp_dir / "np2.log").read_text(encoding="utf-8", errors="replace")
    assert "read back NP2 against the permuted tensors: BIT IDENTICAL" in np2_log, (
        f"NP2 round-trip check failed:\n{np2_log[-2000:]}"
    )
    os.replace(np2_partial, np2_final)

    magic = np2_final.read_bytes()[:8]
    assert magic == b"FX2TFWP5", f"Expected magic FX2TFWP5, got {magic!r}"
    carry = json.loads(carry_path.read_text(encoding="utf-8")) if carry_path.is_file() else {}
    used_K = int(carry.get("used_K", 0))
    assert used_K > 0

    w_bytes = np2_final.stat().st_size
    sha = file_sha256(np2_final)
    fnv = file_fnv1a64(np2_final)
    print(
        f"NP2_EXPORT format=FX2TFWP5 W={w_bytes:,} B ({w_bytes/1e6:.4f} MB) K={used_K:,} B "
        f"sha256={sha[:16]}... fnv1a={fnv} roundtrip=BIT_IDENTICAL",
        flush=True,
    )
    return dict(
        format="FX2TFWP5",
        path=str(np2_final),
        bytes=w_bytes,
        sha256=sha,
        fnv1a64=fnv,
        v5_bytes=v5_path.stat().st_size,
        lehmer_carry=carry,
        exact_roundtrip=True,
    )


# --------------------------------------------------------------------------- CLI & training loop
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Static 16-layer Transformer QAT + Mega-Teacher KD + FX2TFWP5 Exporter")
    p.add_argument("--out", required=True, help="Output run directory")
    p.add_argument("--source", required=True, help="Starting checkpoint model.tch")
    p.add_argument("--qrow", required=True, help="Per-row qmax file qrow.npz")
    p.add_argument("--train-tree", default="", help="Override path to upstream packaged train_tree (or set TFT_TREE)")
    p.add_argument("--reset-caps-to-7", type=int, default=0, choices=[0, 1])
    p.add_argument("--u8-mlp-down", type=int, default=0, choices=[0, 1], help="Enable FX2_ACT_U8 [0..254] on mlp.down")
    p.add_argument("--grad-ckpt", type=int, default=0, choices=[0, 1])
    # Schedule & optimizer
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--base-lr", type=float, default=0.0005)
    p.add_argument("--lr-from", type=float, default=0.06)
    p.add_argument("--lr-to", type=float, default=0.0001)
    p.add_argument("--wd-muon", type=float, default=0.0)
    p.add_argument("--wd-adamw", type=float, default=0.0)
    p.add_argument("--wd-scales", type=float, default=0.0)
    # Rate-distortion term
    p.add_argument("--lam", type=float, default=5.8e-9)
    p.add_argument("--tau", type=float, default=0.25)
    p.add_argument("--step-rate", type=int, default=1, choices=[0, 1])
    # Mega-Teacher Top-32 KD
    p.add_argument("--teacher-cache", default="", help="Path to Top-32 teacher cache directory (empty to disable)")
    p.add_argument("--teacher-alpha-start", type=float, default=0.30)
    p.add_argument("--teacher-alpha-zero-epoch", type=float, default=12.0)
    p.add_argument("--teacher-schedule", choices=["cosine", "linear"], default="cosine")
    p.add_argument("--causal-kd-gate", type=int, default=1, choices=[0, 1])
    # Batching, checkpointing, eval
    p.add_argument("--micro-batch-tokens", type=int, default=int(os.environ.get("TFT_MICRO_BATCH_TOKENS", "131072")))
    p.add_argument("--opt-batch-tokens", type=int, default=int(os.environ.get("TFT_OPTIMIZER_BATCH_TOKENS", "1048576")))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--panel-path", default="", help="Optional document-panel JSON for post-train FP32 eval")
    p.add_argument("--skip-export", type=int, default=0, choices=[0, 1])
    p.add_argument("--eval-max-docs", type=int, default=0)
    return p.parse_args()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def main() -> None:
    global PATHS
    args = parse_args()
    PATHS = resolve_paths(args.train_tree or None, validate=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend, timeout=datetime.timedelta(seconds=600))

    torch.set_num_threads(4)
    seed = args.seed * 1000 + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    deadline = float(os.environ.get("TRAIN_DEADLINE", "0") or "0")
    source_path = Path(args.source)
    qrow_path = Path(args.qrow)
    assert source_path.is_file(), f"Missing source model: {source_path}"
    assert qrow_path.is_file(), f"Missing qrow.npz: {qrow_path}"

    set_precision_mode("bf16" if device.type == "cuda" else "fp32", device)
    raw, _mc, model_meta = build_static_model(
        source_model=source_path,
        qrow_path=qrow_path,
        phase="qat",
        device=device,
        reset_caps_to_7=bool(args.reset_caps_to_7),
        grad_ckpt=bool(args.grad_ckpt),
        is_main=is_main,
    )
    if args.u8_mlp_down:
        install_fx2_act_u8_(raw, halve_init_scale=True, is_main=is_main)

    micro_tokens, resolved_ga, opt_tokens = resolve_batch_config(
        world, args.micro_batch_tokens, args.opt_batch_tokens
    )
    from tft import config as tftcfg
    from tft import runner as tr

    tftcfg.MICRO_BATCH_TOKENS = micro_tokens
    tftcfg.OPTIMIZER_BATCH_TOKENS = opt_tokens
    data = tr.make_data_loader(1, device, rank, world)
    grad_accum = int(data.gradient_accumulation_steps)
    assert grad_accum == resolved_ga, (grad_accum, resolved_ga)

    teacher_cache: Optional[TopKTeacherCache] = None
    if args.teacher_cache and args.teacher_alpha_start > 0.0:
        teacher_cache = TopKTeacherCache(args.teacher_cache, n_docs=int(data.n_articles))

    lr_box = [args.lr_from]
    opts, opt_meta = make_qat_optimizers(
        raw,
        lambda: lr_box[0],
        base_lr=args.base_lr,
        wd_muon=args.wd_muon,
        wd_adamw=args.wd_adamw,
        wd_scales=args.wd_scales,
        device=device,
    )
    rate_ctrl = UniformRateController(raw, tau=args.tau, step_rate=bool(args.step_rate))

    generator = np.random.default_rng(0)
    epoch_plans: List[Tuple[np.ndarray, List[List[List[int]]]]] = []
    for _ in range(args.epochs):
        perm = generator.permutation(data.n_articles)
        groups = list(data._iter_batch_article_groups(perm))
        epoch_plans.append((perm, groups))
    total_steps = sum(len(g) for _, g in epoch_plans)

    start_epoch = 0
    global_step = 0
    if (out / "latest.pt").is_file():
        ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        raw.load_state_dict({k: v.to(device) for k, v in ckpt["model"].items()}, strict=False)
        if ckpt.get("opt") is not None:
            opts.second_order.load_state_dict(ckpt["opt"]["second_order"])
            opts.adamw.load_state_dict(ckpt["opt"]["adamw"])
        start_epoch = int(ckpt["meta"]["epoch_done"])
        global_step = int(ckpt["meta"]["step"])
        if is_main:
            print(f"RESUMING from {out}/latest.pt epoch_done={start_epoch}/{args.epochs} step={global_step}", flush=True)

    if is_main:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(
            f"QAT_START world={world} dev={gpu_name} epochs={args.epochs} total_steps={total_steps} "
            f"micro={micro_tokens:,} ga={grad_accum} opt_batch={opt_tokens:,} "
            f"lr_mult={args.lr_from}->{args.lr_to} lam={args.lam} step_rate={args.step_rate} "
            f"u8_mlp_down={args.u8_mlp_down} kd_alpha={args.teacher_alpha_start}->0@e{args.teacher_alpha_zero_epoch}",
            flush=True,
        )
        atomic_json(
            out / "CONFIG.json",
            dict(
                args=vars(args),
                model=model_meta,
                optimizers=opt_meta,
                total_steps=total_steps,
                world=world,
                grad_accum=grad_accum,
                opt_batch_tokens=opt_tokens,
                source_sha256=file_sha256(source_path),
                qrow_sha256=file_sha256(qrow_path),
                teacher_cache_meta=(teacher_cache.meta if teacher_cache is not None else None),
            ),
        )

    wrapper = QatTrainWrapper(raw)
    if world > 1:
        model: nn.Module = DDP(wrapper, device_ids=[local_rank] if device.type == "cuda" else None)
    else:
        model = wrapper

    completed_all = start_epoch >= args.epochs
    steps_this_launch = 0

    for epoch in range(start_epoch, args.epochs):
        stop_flag = [deadline > 0 and time.time() + 900 >= deadline if is_main else False]
        if world > 1:
            dist.broadcast_object_list(stop_flag, src=0)
        if stop_flag[0]:
            completed_all = False
            break

        _, groups = epoch_plans[epoch]
        n_batches = len(groups)
        want_teacher_epoch = (
            teacher_cache is not None
            and args.teacher_alpha_start > 0.0
            and float(epoch) < float(args.teacher_alpha_zero_epoch)
        )

        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.perf_counter()
        t_mark = t_ep
        ep_ce_nats = torch.zeros((), device=device, dtype=torch.float64)
        ep_kl_nats = torch.zeros((), device=device, dtype=torch.float64)
        ep_scored = torch.zeros((), device=device, dtype=torch.float64)
        interrupted = False

        batch_iter = safe_prefetch(
            iter_qat_batches(data, groups, rank, world, device, teacher_cache, want_teacher_epoch),
            maxsize=2,
        )

        for k, (mbs, t_slices) in enumerate(batch_iter):
            if args.max_steps and steps_this_launch >= args.max_steps:
                break
            if deadline > 0 and (k % 8 == 0):
                chk = [time.time() + 600 >= deadline if is_main else False]
                if world > 1:
                    dist.broadcast_object_list(chk, src=0)
                if chk[0]:
                    interrupted = True
                    break

            epoch_f = epoch + (k / max(n_batches, 1))
            lr_mult = cosine_lr_multiplier(global_step, total_steps, args.lr_from, args.lr_to)
            lr_box[0] = lr_mult
            opts.update_learning_rate_schedule(0.0)

            base_alpha = (
                teacher_base_alpha(
                    epoch_f,
                    alpha_start=args.teacher_alpha_start,
                    zero_epoch=args.teacher_alpha_zero_epoch,
                    schedule=args.teacher_schedule,
                )
                if want_teacher_epoch
                else 0.0
            )

            step_ce = torch.zeros((), device=device, dtype=torch.float64)
            step_kl = torch.zeros((), device=device, dtype=torch.float64)
            step_sc = torch.zeros((), device=device, dtype=torch.float64)
            n_mb = len(mbs)

            for mi, (mb, t_slice) in enumerate(zip(mbs, t_slices)):
                use_nosync = (world > 1) and (mi < n_mb - 1)
                ctx = model.no_sync() if use_nosync else _nullcontext()
                with ctx:
                    if base_alpha > 0.0 and t_slice is not None:
                        logits = model(
                            input_tokens=mb.input_tokens,
                            priors=mb.priors,
                            loss_mask=mb.loss_mask,
                            output_tokens=mb.output_tokens,
                            cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                            return_logits=True,
                        )
                        scored_idx, t_ids, t_logp, t_tail = t_slice
                        logits_sc = logits[0].index_select(0, scored_idx)
                        targets_sc = mb.output_tokens[0].index_select(0, scored_idx)
                        priors_sc = mb.priors[0].index_select(0, scored_idx)

                        ce_tok = F.cross_entropy(logits_sc.float(), targets_sc, reduction="none")
                        kl_tok = teacher_cache.kl_loss(logits_sc, t_ids, t_logp, t_tail)
                        a_tok = causal_kd_alpha(priors_sc, base_alpha) if args.causal_kd_gate else torch.full_like(ce_tok, base_alpha)
                        loss = ((1.0 - a_tok) * ce_tok + a_tok * kl_tok).sum()
                        (loss / float(grad_accum)).backward()

                        step_ce += ce_tok.detach().double().sum()
                        step_kl += kl_tok.detach().double().sum()
                        step_sc += float(scored_idx.numel())
                    else:
                        ce_sum = model(
                            input_tokens=mb.input_tokens,
                            priors=mb.priors,
                            loss_mask=mb.loss_mask,
                            output_tokens=mb.output_tokens,
                            cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                            return_logits=False,
                        )
                        (ce_sum / float(grad_accum)).backward()
                        step_ce += ce_sum.detach().double()
                        step_sc += mb.loss_mask.sum().double()

            n_sc_global = step_sc.clone()
            if world > 1:
                dist.all_reduce(n_sc_global)

            rate_info = rate_ctrl.add_grad(args.lam, float(n_sc_global.item()), grad_accum, world)
            gsum = torch.stack([p.grad.sum() for p in raw.parameters() if p.grad is not None]).sum()
            assert bool(torch.isfinite(step_ce) & torch.isfinite(step_kl) & torch.isfinite(gsum))

            opts.step()
            opts.zero_grad()
            floor_hits = guard_scales(raw)

            global_step += 1
            steps_this_launch += 1
            ep_ce_nats += step_ce
            ep_kl_nats += step_kl
            ep_scored += step_sc

            if is_main and (k < 3 or k % args.log_every == 0 or k == n_batches - 1 or args.max_steps):
                now = time.perf_counter()
                dt = now - t_mark
                t_mark = now
                sc_val = max(float(step_sc.item()), 1.0)
                bpt = float(step_ce.item()) / sc_val / LN2
                kl_b = float(step_kl.item()) / sc_val / LN2
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                print(
                    f"QAT e={epoch}/{args.epochs} k={k}/{n_batches} step={global_step}/{total_steps} "
                    f"bpt={bpt:.4f} kl={kl_b:.4f} a={base_alpha:.3f} lr_m={lr_mult:.5f} "
                    f"rate_MB={rate_info['proxy_B']/1e6:.3f} s={dt:.2f} mem={mem_gb:.1f}GB floor={floor_hits}",
                    flush=True,
                )

        if interrupted:
            completed_all = False
            break

        if world > 1:
            dist.all_reduce(ep_ce_nats)
            dist.all_reduce(ep_kl_nats)
            dist.all_reduce(ep_scored)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - t_ep
        sc_tot = max(float(ep_scored.item()), 1.0)
        ep_bpt = float(ep_ce_nats.item()) / sc_tot / LN2
        ep_kl = float(ep_kl_nats.item()) / sc_tot / LN2
        diag = rate_ctrl.diagnostics()
        mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

        meta = dict(
            epoch_done=epoch + 1,
            total_epochs=args.epochs,
            step=global_step,
            train_bpt=ep_bpt,
            train_kl=ep_kl,
            scored=int(ep_scored.item()),
            hard_H0_B=diag["hard_H0_B"],
            hard_H0_bpc=diag["hard_H0_bpc"],
            zero_frac=diag["zero_frac"],
            epoch_seconds=ep_sec,
            peak_mem_gb=mem_gb,
        )
        if is_main:
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(meta) + "\n")
            print(
                f"EPOCH_DONE e={epoch+1}/{args.epochs} step={global_step} train_bpt={ep_bpt:.5f} "
                f"kl={ep_kl:.4f} H0={diag['hard_H0_B']/1e6:.3f}MB zero={100*diag['zero_frac']:.2f}% "
                f"sec={ep_sec:.1f}s mem={mem_gb:.1f}GB",
                flush=True,
            )
            sd_clean = clean_state_dict(raw)
            atomic_torch(
                out / "latest.pt",
                dict(
                    meta=meta,
                    model=sd_clean,
                    opt=dict(second_order=opts.second_order.state_dict(), adamw=opts.adamw.state_dict()),
                ),
            )
            atomic_json(out / "STATUS.json", meta)
            if args.save_every > 0 and ((epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs):
                mdir = out / "milestones" / f"e{epoch+1:04d}"
                mdir.mkdir(parents=True, exist_ok=True)
                atomic_torch(mdir / "model.tch", sd_clean)
                np.savez(mdir / "qrow.npz", **export_qrow_dict(raw))

        if world > 1:
            dist.barrier()

        if args.max_steps and steps_this_launch >= args.max_steps:
            completed_all = True
            break
    else:
        completed_all = True

    final_diag = rate_ctrl.diagnostics() if is_main else None
    if is_main and completed_all:
        atomic_torch(out / "model.tch", clean_state_dict(raw))
        np.savez(out / "qrow.npz", **export_qrow_dict(raw))

    del model, wrapper, opts, rate_ctrl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

    if not is_main or not completed_all:
        return

    final_model_path = out / "model.tch"
    final_qrow_path = out / "qrow.npz"

    np2_res: Optional[Dict[str, Any]] = None
    if not args.skip_export:
        np2_res = export_fx2tfwp5_np2(
            model_path=final_model_path,
            qrow_path=final_qrow_path,
            out_dir=out,
            export_device=("cuda" if device.type == "cuda" else "cpu"),
        )

    eval_summary: Dict[str, Any] = dict(
        source=str(source_path),
        u8_mlp_down=bool(args.u8_mlp_down),
        reset_caps_to_7=bool(args.reset_caps_to_7),
        weight_entropy=final_diag,
        np2=np2_res,
    )

    if args.panel_path and Path(args.panel_path).is_file():
        del raw
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        set_precision_mode("fp32", device)
        eval_loader = tr.make_data_loader(1, device, 0, 1)
        cand_raw, _, _ = build_static_model(
            source_model=final_model_path,
            qrow_path=final_qrow_path,
            phase="fp32",
            device=device,
            reset_caps_to_7=False,
            grad_ckpt=False,
            is_main=False,
        )
        if args.u8_mlp_down:
            install_fx2_act_u8_(cand_raw, halve_init_scale=False, is_main=False)
        hard_snap_model_(cand_raw)
        cand_panel = evaluate_panel(
            cand_raw, eval_loader, device, Path(args.panel_path), label="qat_final", max_docs=args.eval_max_docs
        )
        eval_summary["panel_bpt"] = cand_panel["bpt"]

    atomic_json(out / "EVAL.json", eval_summary)
    atomic_json(out / "DONE.json", dict(complete=True, np2=np2_res, weight_entropy=final_diag))
    print(f"QAT_COMPLETE out={out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Knowledge distillation cache reader, causal gating, and loader utilities.

Self-contained helpers shared by train_qat.py and polish_frozen_q.py:
  - TopKTeacherCache   : O(1) memory-mapped reader for top-32 teacher logit caches
  - causal_kd_alpha    : causal PPMd-confidence modulated KD weight alpha(x)
  - resolve_batch_config : world-invariant (micro_batch, grad_accum, opt_batch) sizing
  - safe_prefetch      : exception-propagating background iterator prefetch
  - FastMuon           : re-exported from teacher_optim.py
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from teacher_optim import FastMuon  # noqa: F401

_COMPILED_LEAVES: dict[str, Any] = {}


def _leaf_compile_enabled(t: torch.Tensor) -> bool:
    return t.is_cuda and hasattr(torch, "compile")


def _get_compiled_leaf(name: str, fn: Any, enabled: bool) -> Any:
    if not enabled:
        return fn
    op = _COMPILED_LEAVES.get(name)
    if op is None:
        op = torch.compile(fn)
        _COMPILED_LEAVES[name] = op
    return op


def causal_kd_alpha(priors_sc: torch.Tensor, base_alpha: float) -> torch.Tensor:
    """Strictly proper causal PPMd-confidence modulated KD weight alpha(x).

    Depends strictly on the causal PPMd prior vector P_PPMd(. | x), never on target y:
      - p_max < 0.90        -> 1.00 * base_alpha (hard / medium tokens)
      - 0.90 <= p_max < 0.99 -> 0.60 * base_alpha (easy tokens)
      - p_max >= 0.99       -> 0.20 * base_alpha (very easy syntax)
    """
    with torch.no_grad():
        p_max = priors_sc.float().amax(dim=-1)
        gate = torch.where(
            p_max >= 0.99,
            torch.full_like(p_max, 0.20),
            torch.where(p_max >= 0.90, torch.full_like(p_max, 0.60), torch.ones_like(p_max)),
        )
    return float(base_alpha) * gate


def resolve_batch_config(
    world: int,
    micro_batch_tokens: int = 131072,
    target_opt_batch_tokens: int = 1048576,
) -> tuple[int, int, int]:
    """Compute (micro_batch_tokens, grad_accum, opt_batch_tokens) valid for any world >= 1."""
    assert world >= 1 and micro_batch_tokens > 0 and target_opt_batch_tokens > 0
    step_unit = world * micro_batch_tokens
    grad_accum = max(1, int(round(target_opt_batch_tokens / step_unit)))
    opt_batch_tokens = grad_accum * step_unit
    return int(micro_batch_tokens), int(grad_accum), int(opt_batch_tokens)


def _kl_from_log_probs_impl(
    s_lp: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp: torch.Tensor,
    tail_logp: torch.Tensor,
) -> torch.Tensor:
    """Algebraic (K+1)-class lumped-tail KL(p_teacher || p_student) from student log-probs."""
    idx = topk_ids.long()
    s_lp_top = s_lp.gather(-1, idx)

    t_lp = topk_logp.float()
    t_tail_lp = tail_logp.float()

    log_z = torch.logaddexp(torch.logsumexp(t_lp, dim=-1), t_tail_lp)
    t_lp = t_lp - log_z.unsqueeze(-1)
    t_tail_lp = t_tail_lp - log_z

    p_top = t_lp.exp()
    p_tail = t_tail_lp.exp()

    kl_top = (p_top * (t_lp - s_lp_top)).sum(dim=-1)

    top_lse = torch.logsumexp(s_lp_top, dim=-1)
    s_tail_lp = torch.log((-torch.expm1(top_lse)).clamp_min(1e-7))
    kl_tail = p_tail * (t_tail_lp - s_tail_lp)

    return (kl_top + kl_tail).clamp_min(0.0)


def _kl_from_logits_impl(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp: torch.Tensor,
    tail_logp: torch.Tensor,
) -> torch.Tensor:
    s_lp = F.log_softmax(student_logits.float(), dim=-1)
    return _kl_from_log_probs_impl(s_lp, topk_ids, topk_logp, tail_logp)


def _ce_and_kl_from_logits_impl(
    logits_sc: torch.Tensor,
    target_sc: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp: torch.Tensor,
    tail_logp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass log_softmax returning both exact CE and lumped-tail KL."""
    s_lp = F.log_softmax(logits_sc.float(), dim=-1)
    ce_sc = -s_lp.gather(-1, target_sc.unsqueeze(-1)).squeeze(-1)
    kl_sc = _kl_from_log_probs_impl(s_lp, topk_ids, topk_logp, tail_logp)
    return ce_sc, kl_sc


class TopKTeacherCache:
    """Memory-mapped top-K teacher cache produced by train/dump_teacher_cache.py.

    Expected files in cache_dir:
      - meta.json       : {"top_k": 32, "n_docs": ..., "n_scored": ...}
      - doc_offsets.i64 : int64[n_docs + 1]
      - topk_ids.u8     : uint8[n_scored, K]
      - topk_logp.f16   : float16[n_scored, K]
      - tail_logp.f16   : float16[n_scored]
    """

    def __init__(self, cache_dir: str | Path, n_docs: int | None = None) -> None:
        d = Path(cache_dir)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.k = int(self.meta["top_k"])
        self.n_docs = int(self.meta["n_docs"])
        self.n_scored = int(self.meta["n_scored"])
        if n_docs is not None:
            assert self.n_docs == int(n_docs), (
                f"teacher cache n_docs ({self.n_docs}) != dataset n_articles ({n_docs})"
            )
        self.doc_offsets = np.fromfile(d / "doc_offsets.i64", dtype=np.int64)
        assert len(self.doc_offsets) == self.n_docs + 1
        assert int(self.doc_offsets[0]) == 0 and int(self.doc_offsets[-1]) == self.n_scored
        self.topk_ids = np.memmap(d / "topk_ids.u8", dtype=np.uint8, mode="r", shape=(self.n_scored, self.k))
        self.topk_logp = np.memmap(d / "topk_logp.f16", dtype=np.float16, mode="r", shape=(self.n_scored, self.k))
        self.tail_logp = np.memmap(d / "tail_logp.f16", dtype=np.float16, mode="r", shape=(self.n_scored,))

    def gather_microbatch(
        self,
        articles: list[int],
        loss_mask_1d: torch.Tensor,
        device: torch.device,
        doc_scored_counts: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice scored tokens per doc via doc_offsets into contiguous buffers + async H2D."""
        pin = device.type == "cuda"
        mask_np = loss_mask_1d.detach().cpu().numpy()
        scored_idx_cpu = torch.from_numpy(np.flatnonzero(mask_np).astype(np.int64, copy=False))

        offsets = self.doc_offsets
        total_scored = 0
        for i, a in enumerate(articles):
            c = int(offsets[a + 1] - offsets[a])
            if doc_scored_counts is not None:
                assert c == doc_scored_counts[i], (
                    f"teacher cache scored count mismatch on doc {a}: cache={c} vs loader={doc_scored_counts[i]}"
                )
            total_scored += c
        assert int(scored_idx_cpu.numel()) == total_scored, (
            f"microbatch loss_mask scored ({int(scored_idx_cpu.numel())}) != teacher cache scored ({total_scored})"
        )

        out_ids = np.empty((total_scored, self.k), dtype=np.uint8)
        out_lp = np.empty((total_scored, self.k), dtype=np.float16)
        out_tail = np.empty((total_scored,), dtype=np.float16)

        src_ids = self.topk_ids
        src_lp = self.topk_logp
        src_tail = self.tail_logp
        pos = 0
        for a in articles:
            lo = int(offsets[a])
            hi = int(offsets[a + 1])
            m = hi - lo
            if m > 0:
                out_ids[pos : pos + m] = src_ids[lo:hi]
                out_lp[pos : pos + m] = src_lp[lo:hi]
                out_tail[pos : pos + m] = src_tail[lo:hi]
                pos += m

        t_ids = torch.from_numpy(out_ids)
        t_logp = torch.from_numpy(out_lp)
        t_tail = torch.from_numpy(out_tail)
        if pin:
            scored_idx_cpu = scored_idx_cpu.pin_memory()
            t_ids = t_ids.pin_memory()
            t_logp = t_logp.pin_memory()
            t_tail = t_tail.pin_memory()

        return (
            scored_idx_cpu.to(device, non_blocking=pin),
            t_ids.to(device, non_blocking=pin),
            t_logp.to(device, non_blocking=pin),
            t_tail.to(device, non_blocking=pin),
        )

    def kl_loss_from_log_probs(
        self,
        s_lp: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_logp: torch.Tensor,
        tail_logp: torch.Tensor,
    ) -> torch.Tensor:
        if s_lp.shape[0] == 0:
            return torch.zeros(0, dtype=torch.float32, device=s_lp.device)
        fn = _get_compiled_leaf("kl_from_log_probs", _kl_from_log_probs_impl, _leaf_compile_enabled(s_lp))
        return fn(s_lp, topk_ids, topk_logp, tail_logp)

    def kl_loss(
        self,
        student_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_logp: torch.Tensor,
        tail_logp: torch.Tensor,
    ) -> torch.Tensor:
        if student_logits.shape[0] == 0:
            return torch.zeros(0, dtype=torch.float32, device=student_logits.device)
        fn = _get_compiled_leaf("kl_from_logits", _kl_from_logits_impl, _leaf_compile_enabled(student_logits))
        return fn(student_logits, topk_ids, topk_logp, tail_logp)

    def ce_and_kl_loss(
        self,
        logits_sc: torch.Tensor,
        target_sc: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_logp: torch.Tensor,
        tail_logp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if logits_sc.shape[0] == 0:
            z = torch.zeros(0, dtype=torch.float32, device=logits_sc.device)
            return z, z
        fn = _get_compiled_leaf("ce_and_kl", _ce_and_kl_from_logits_impl, _leaf_compile_enabled(logits_sc))
        return fn(logits_sc, target_sc, topk_ids, topk_logp, tail_logp)


class _PrefetchFailure:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def safe_prefetch(iterator, maxsize: int = 2):
    """Prefetch iterator items in a daemon thread while re-raising exceptions cleanly."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    end = object()

    def producer() -> None:
        try:
            for item in iterator:
                q.put(item)
        except BaseException as exc:
            q.put(_PrefetchFailure(exc))
            return
        q.put(end)

    threading.Thread(target=producer, daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, _PrefetchFailure):
            raise RuntimeError("Data loader thread failed") from item.exc
        yield item

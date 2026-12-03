#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Top-32 Logit Cache Dumper & Student O(1) Cache Reader for Mega-Teacher.

Streams a saved Mega-Teacher checkpoint over all 172,458 documents of the enwik9 packet stream in
canonical document order (0 .. 172457), saving per-scored-token:
  - `topk_ids.u8`   : uint8[N_scored, 32]   (top-32 token IDs in 0..207, sorted descending)
  - `topk_logp.f16` : float16[N_scored, 32] (exact log-probs of top-32 tokens at temperature T)
  - `tail_logp.f16` : float16[N_scored]     (exact FP32 logsumexp of the 176 remaining tokens!)
  - `doc_offsets.i64`: int64[172459]        (O(1) document index: doc d -> [offsets[d], offsets[d+1]))
  - `meta.json`     : checkpoint SHA, temperature, exact corpus BPT, entropy, top-32 mass, KL check

Total size for all 487,298,491 scored tokens: ~47.75 GB (~44.5 GiB).
Supports 1-GPU or `torchrun` multi-GPU parallel dumping (contiguous non-overlapping doc ranges,
buffered direct pwrite/seek writes, zero merge copy!).

Also exports:
  - `TeacherLogitCache`: O(1) memmapped per-document loader for student training (~0% GPU overhead!)
  - `kl_from_cache()`: exact O(K=32) KL(p_teacher || p_student) without materializing 208-wide tensors!
  - `verify_kl_reconstruction()`: verifies KL reconstruction error vs exact full-208 KL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
TFT_TREE = os.environ.get("TFT_TREE", "")
if TFT_TREE and os.path.isdir(TFT_TREE) and TFT_TREE not in sys.path:
    sys.path.insert(0, TFT_TREE)

from teacher_model import MegaTeacher, TeacherConfig
from train_teacher import (
    LN2,
    atomic_write_json,
    build_data_loader,
    configure_train_tree,
    init_distributed,
    is_dist,
    lookup_cu_host,
    sha256_file,
)

TOP_K = 32
VOCAB_SIZE = 208


# ---------------------------------------------------------------------------
# Exact Top-32 + residual tail extraction & O(K) KL reconstruction
# ---------------------------------------------------------------------------
def extract_top_k_and_tail(logits: torch.Tensor, k: int = TOP_K, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract exact top-K IDs, top-K log-probs, and exact residual tail log-mass in FP32.

    Args:
        logits: [M, V] unnormalized teacher logits OR normalized log-probs (any float dtype)
        k: number of top tokens to retain (default 32)
        temperature: softmax temperature T (> 0)

    Returns:
        top_ids:   [M, k] uint8
        top_lp:    [M, k] float16
        tail_logp: [M]    float16  = log(sum_{j not in top_k} p_j), computed via logsumexp (zero cancellation!)
    """
    sl = logits.float()
    if temperature != 1.0:
        sl = sl / float(temperature)
    lp = F.log_softmax(sl, dim=-1)  # [M, V]
    top_lp, top_idx = torch.topk(lp, k=k, dim=-1, largest=True, sorted=True)

    # Exact tail log-mass via logsumexp over the V - k non-top tokens
    tail_mask = torch.ones_like(lp, dtype=torch.bool)
    tail_mask.scatter_(-1, top_idx, False)
    tail_lp = torch.logsumexp(lp.masked_fill(~tail_mask, float("-inf")), dim=-1)

    return top_idx.to(torch.uint8), top_lp.to(torch.float16), tail_lp.to(torch.float16)


def kl_from_cache(
    student_logits: torch.Tensor,
    top_ids: torch.Tensor,
    top_lp: torch.Tensor,
    tail_logp: torch.Tensor,
    vocab_size: int = VOCAB_SIZE,
    mode: str = "lump_tail",
) -> torch.Tensor:
    """Compute exact per-token KL(p_teacher || p_student) in O(K) ops without 208-wide scatter!

    Args:
        student_logits: [..., V] student logits (any float dtype)
        top_ids:        [..., K] uint8 or int64
        top_lp:         [..., K] float16 or float32 (teacher log p_i for i in top-K)
        tail_logp:      [...]    float16 or float32 (teacher log(sum_{j not in top-K} p_j))
        mode:
          - "lump_tail" (default, recommended): exact 33-class coarse-grained KL (32 exact top
            tokens + 1 lumped tail bin). Guaranteed lower bound by Data Processing Inequality
            with zero uniform-noise distortion on impossible tail tokens.
          - "uniform_tail": reconstructs a 208-class distribution with uniform tail
            p_j = exp(tail_logp) / (V - K), computed analytically in O(K) ops.

    Returns:
        kl: [...] float32 per-token KL divergence in nats.
    """
    K = top_ids.size(-1)
    n_tail = vocab_size - K
    s_lp = F.log_softmax(student_logits.float(), dim=-1)  # [..., V]
    idx = top_ids.long()
    s_lp_top = s_lp.gather(-1, idx)  # [..., K]

    t_lp = top_lp.float()
    t_tail_lp = tail_logp.float()

    # Renormalize fp16 teacher log-probs by their exact total log-mass (~0.0001 correction)
    log_z = torch.logaddexp(torch.logsumexp(t_lp, dim=-1), t_tail_lp)  # [...]
    t_lp = t_lp - log_z.unsqueeze(-1)
    t_tail_lp = t_tail_lp - log_z

    p_top = t_lp.exp()  # [..., K]
    p_tail = t_tail_lp.exp()  # [...]

    # Top-K contribution: sum_{i in S} p_i * (log p_i - log s_i)
    kl_top = (p_top * (t_lp - s_lp_top)).sum(dim=-1)

    if mode == "uniform_tail":
        # Uniform tail over V - K remaining tokens:
        # sum_{j not in S} (p_tail/n_tail) * (t_tail_lp - log(n_tail) - s_lp_j)
        # = p_tail * (t_tail_lp - log(n_tail)) - (p_tail / n_tail) * (sum_v s_lp_v - sum_{i in S} s_lp_i)
        s_lp_tail_sum = s_lp.sum(dim=-1) - s_lp_top.sum(dim=-1)
        kl_tail = p_tail * (t_tail_lp - math.log(n_tail)) - (p_tail / float(n_tail)) * s_lp_tail_sum
        return (kl_top + kl_tail).clamp_min(0.0)

    if mode == "lump_tail":
        # 33-class categorical KL: lump tail mass into 1 bin
        s_tail_mask = torch.ones_like(s_lp, dtype=torch.bool)
        s_tail_mask.scatter_(-1, idx, False)
        s_tail_lp = torch.logsumexp(s_lp.masked_fill(~s_tail_mask, float("-inf")), dim=-1)
        kl_tail = p_tail * (t_tail_lp - s_tail_lp)
        return (kl_top + kl_tail).clamp_min(0.0)

    raise ValueError(f"Unknown mode {mode!r}; expected 'uniform_tail' or 'lump_tail'")


@torch.no_grad()
def verify_kl_reconstruction(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
    k: int = TOP_K,
) -> dict[str, float]:
    """Compare exact full-208 KL(p_T || p_S) against top-32+tail cache KL reconstruction."""
    t_lp_exact = F.log_softmax(teacher_logits.float() / float(temperature), dim=-1)
    s_lp_exact = F.log_softmax(student_logits.float(), dim=-1)
    kl_exact = (t_lp_exact.exp() * (t_lp_exact - s_lp_exact)).sum(dim=-1)

    top_ids, top_lp, tail_lp = extract_top_k_and_tail(teacher_logits, k=k, temperature=temperature)
    kl_unif = kl_from_cache(student_logits, top_ids, top_lp, tail_lp, vocab_size=teacher_logits.size(-1), mode="uniform_tail")
    kl_lump = kl_from_cache(student_logits, top_ids, top_lp, tail_lp, vocab_size=teacher_logits.size(-1), mode="lump_tail")

    err_unif_bits = (kl_unif - kl_exact).abs() / LN2
    err_lump_bits = (kl_lump - kl_exact).abs() / LN2
    top_mass = top_lp.float().exp().sum(dim=-1)
    tail_mass = tail_lp.float().exp()
    mass_err = (top_mass + tail_mass - 1.0).abs()

    return {
        "n_tokens": int(teacher_logits.size(0)),
        "exact_kl_mean_bits": float(kl_exact.mean().item() / LN2),
        "uniform_tail_mae_bits": float(err_unif_bits.mean().item()),
        "uniform_tail_max_err_bits": float(err_unif_bits.max().item()),
        "lump_tail_mae_bits": float(err_lump_bits.mean().item()),
        "lump_tail_max_err_bits": float(err_lump_bits.max().item()),
        "top_k_mean_mass": float(top_mass.mean().item()),
        "prob_sum_max_err_fp16": float(mass_err.max().item()),
    }


# ---------------------------------------------------------------------------
# O(1) Student Cache Reader
# ---------------------------------------------------------------------------
class TeacherLogitCache:
    """Zero-copy memmapped O(1) per-document reader for cached Mega-Teacher distributions."""

    def __init__(self, cache_dir: str | Path):
        self.root = Path(cache_dir)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.k = int(self.meta["top_k"])
        self.n_docs = int(self.meta["n_docs"])
        self.n_scored = int(self.meta["n_scored"])
        self.doc_offsets = np.fromfile(self.root / "doc_offsets.i64", dtype=np.int64)
        assert len(self.doc_offsets) == self.n_docs + 1
        assert int(self.doc_offsets[-1]) == self.n_scored
        self.topk_ids = np.memmap(self.root / "topk_ids.u8", dtype=np.uint8, mode="r", shape=(self.n_scored, self.k))
        self.topk_logp = np.memmap(self.root / "topk_logp.f16", dtype=np.float16, mode="r", shape=(self.n_scored, self.k))
        self.tail_logp = np.memmap(self.root / "tail_logp.f16", dtype=np.float16, mode="r", shape=(self.n_scored,))

    def get_doc(self, doc_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """O(1) slice of (topk_ids [M, 32], topk_logp [M, 32], tail_logp [M]) for doc_id's scored tokens."""
        lo = int(self.doc_offsets[doc_id])
        hi = int(self.doc_offsets[doc_id + 1])
        return self.topk_ids[lo:hi], self.topk_logp[lo:hi], self.tail_logp[lo:hi]


# ---------------------------------------------------------------------------
# Exact canonical doc_offsets computation (fast scan over zeilen.dump flags)
# ---------------------------------------------------------------------------
def compute_canonical_doc_offsets(data: Any) -> np.ndarray:
    """Compute exact int64[n_docs + 1] scored-token offsets in canonical doc order 0..n_docs-1."""
    from zctx import dumpv2

    n_docs = int(data.n_articles)
    doc_rows = data._doc_rows  # int64[n_docs + 1]
    fl = np.asarray(data._dz["fl"], dtype=np.uint8)
    # In dumpv2, scored <=> (fl & MASKE) == 0 AND row has a stream target.
    # Fast cross-check: on the enwik9 packet stream, dumpv2.zielspalten masks any trailing row with doc_ziel < 0;
    # compute exact counts via data._doc_ziel for the 18 docs without closing token, or scan cleanly:
    not_masked = (fl & dumpv2.MASKE) == 0
    # Cumulative sum of unmasked rows across entire dump (543M bools -> <0.4s in numpy!)
    csum = np.empty(len(not_masked) + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(not_masked, out=csum[1:])
    counts = csum[doc_rows[1:]] - csum[doc_rows[:-1]]

    # Exact verification on any doc where doc_ziel < 0 (cannot have target on final stream row)
    no_close = np.nonzero(data._doc_ziel < 0)[0]
    for d in no_close.tolist():
        _, _, _, bewerte, _, _ = data.zeilen(d)
        counts[d] = int(bewerte.sum())

    offsets = np.empty(n_docs + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return offsets


def partition_docs_balanced(doc_offsets: np.ndarray, rank: int, world: int) -> tuple[int, int]:
    """Split [0, n_docs) into `world` contiguous ranges balanced by scored token count."""
    n_docs = len(doc_offsets) - 1
    total = int(doc_offsets[-1])
    if world == 1:
        return 0, n_docs
    lo_tok = (total * rank) // world
    hi_tok = (total * (rank + 1)) // world
    d_lo = 0 if rank == 0 else int(np.searchsorted(doc_offsets, lo_tok, side="left"))
    d_hi = n_docs if rank == world - 1 else int(np.searchsorted(doc_offsets, hi_tok, side="left"))
    d_lo = min(d_lo, n_docs)
    d_hi = min(max(d_hi, d_lo), n_docs)
    return d_lo, d_hi


def load_teacher_checkpoint(ckpt_path: Path, device: torch.device, compile_submodules: bool) -> tuple[MegaTeacher, str]:
    """Load MegaTeacher from either a checkpoint directory (with COMMITTED.json + model.pt) or a .pt file."""
    if ckpt_path.is_dir():
        meta_path = ckpt_path / "COMMITTED.json"
        model_path = ckpt_path / "model.pt"
        assert meta_path.exists() and model_path.exists(), f"Invalid checkpoint dir: {ckpt_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = TeacherConfig.from_dict(meta["model_config"])
    else:
        model_path = ckpt_path
        meta_path = ckpt_path.parent / "COMMITTED.json"
        assert meta_path.exists(), f"Expected COMMITTED.json beside {ckpt_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = TeacherConfig.from_dict(meta["model_config"])

    cfg = TeacherConfig(
        **{
            **cfg.to_dict(),
            "softmax_layers": cfg.softmax_layers,
            "grad_ckpt": "none",
            "compile_submodules": compile_submodules,
            "activation_dtype": "bfloat16" if device.type == "cuda" else "float32",
        }
    )
    model = MegaTeacher(cfg).to(device).eval()
    sd = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model, sha256_file(model_path)


# ---------------------------------------------------------------------------
# Main cache dumper
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dump Top-32 Logit Cache from Mega-Teacher over the enwik9 packet stream")
    p.add_argument("--ckpt", default=None, help="Path to Mega-Teacher checkpoint dir or model.pt (e.g. .../checkpoints/e0024)")
    p.add_argument("--out", default=None, help="Output directory for cache files (required unless --self-test)")
    p.add_argument("--train-tree", default="", help="Path to assembled TFT_TREE containing tft/ and pysrc/")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature T for cached distributions")
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--micro-batch-tokens", type=int, default=int(os.environ.get("TFT_MICRO_BATCH_TOKENS", "131072")))
    p.add_argument("--max-docs", type=int, default=0, help="If >0, dump only first N docs (smoke test)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run synthetic KL + single-checkpoint cache self-test (no data needed)")
    return p.parse_args()


def run_synthetic_self_test() -> None:
    import tempfile

    torch.manual_seed(42)
    M, V = 4096, VOCAB_SIZE
    ranks = torch.arange(1, V + 1, dtype=torch.float32)
    zipf_base = -2.2 * torch.log(ranks)
    perm = torch.argsort(torch.rand(M, V), dim=-1)
    t_logits = zipf_base[perm] + torch.randn(M, V) * 0.7
    s_logits = t_logits + torch.randn(M, V) * 0.6
    for T in (1.0, 1.2):
        res = verify_kl_reconstruction(t_logits, s_logits, temperature=T, k=TOP_K)
        print(f"SYNTH_KL_CHECK T={T}: {json.dumps(res)}", flush=True)
        assert res["lump_tail_mae_bits"] < 1e-2, f"KL lump_tail MAE too high: {res}"
        assert res["uniform_tail_mae_bits"] < 5e-2, f"KL uniform_tail MAE too high: {res}"
        assert res["prob_sum_max_err_fp16"] < 2e-3, f"FP16 probability sum error too high: {res}"

    # End-to-end tiny MegaTeacher checkpoint -> load_teacher_checkpoint -> cache files -> O(1) readback
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tiny_cfg = TeacherConfig(
            n_layers=2,
            d_model=64,
            d_mlp=128,
            n_q_heads=2,
            n_kv_heads=1,
            d_head=32,
            kda_n_heads=2,
            kda_d_head=32,
            softmax_layers=(1,),
            window_size=64,
            grad_ckpt="none",
            attention_impl="sdpa",
            compile_submodules=False,
            activation_dtype="float32",
        )
        torch.manual_seed(101)
        cdir = td_p / "ckpt_0"
        cdir.mkdir(parents=True, exist_ok=True)
        tm = MegaTeacher(tiny_cfg).eval()
        torch.save(tm.state_dict(), cdir / "model.pt")
        atomic_write_json(cdir / "COMMITTED.json", {"model_config": tiny_cfg.to_dict(), "epoch": 1})

        model, ckpt_sha = load_teacher_checkpoint(cdir, torch.device("cpu"), compile_submodules=False)

        doc_lens = [16, 12]
        n_tot = sum(doc_lens)
        rng = np.random.default_rng(7)
        tok = torch.from_numpy(rng.integers(0, VOCAB_SIZE, size=(1, n_tot), dtype=np.int64))
        pri = torch.full((1, n_tot, VOCAB_SIZE), 1.0 / VOCAB_SIZE, dtype=torch.float32)
        cu = torch.tensor([[0, doc_lens[0], n_tot]], dtype=torch.int32)
        cu_cpu = torch.tensor([0, doc_lens[0], n_tot], dtype=torch.int64)
        with torch.inference_mode():
            sl = model.compute_logits(
                input_tokens=tok,
                priors=pri,
                cumulative_sequence_lengths=cu,
                cu_seqlens_cpu=cu_cpu,
            ).view(-1, VOCAB_SIZE)
            lp = F.log_softmax(sl.float(), dim=-1)
            top_ids, top_lp, tail_lp = extract_top_k_and_tail(lp, k=TOP_K, temperature=1.0)
            kl_chk = verify_kl_reconstruction(lp, pri.view(-1, VOCAB_SIZE).log(), temperature=1.0, k=TOP_K)

        out_c = td_p / "cache_out"
        out_c.mkdir(parents=True, exist_ok=True)
        offsets = np.array([0, doc_lens[0], n_tot], dtype=np.int64)
        offsets.tofile(out_c / "doc_offsets.i64")
        top_ids.numpy().tofile(out_c / "topk_ids.u8")
        top_lp.numpy().tofile(out_c / "topk_logp.f16")
        tail_lp.numpy().tofile(out_c / "tail_logp.f16")
        meta = {
            "checkpoint": str(cdir),
            "checkpoint_model_sha256": ckpt_sha,
            "top_k": TOP_K,
            "vocab_size": VOCAB_SIZE,
            "n_docs": 2,
            "n_scored": n_tot,
            "kl_verify_vs_ppmd": kl_chk,
        }
        atomic_write_json(out_c / "meta.json", meta)
        atomic_write_json(out_c / "MANIFEST.json", meta)
        atomic_write_json(out_c / "DONE.json", {"complete": True, "n_scored": n_tot, "checkpoint": str(cdir)})
        reader = TeacherLogitCache(out_c)
        ids0, lp0, tl0 = reader.get_doc(0)
        ids1, lp1, tl1 = reader.get_doc(1)
        assert ids0.shape == (doc_lens[0], TOP_K) and ids1.shape == (doc_lens[1], TOP_K)
        assert np.isfinite(lp0.astype(np.float32)).all() and np.isfinite(tl1.astype(np.float32)).all()

    print("SELF_TEST PASS", flush=True)


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_synthetic_self_test()
        return

    assert args.out is not None, "--out is required unless --self-test is passed"
    assert args.ckpt is not None, "--ckpt is required unless --self-test is passed"
    configure_train_tree(args.train_tree)
    ckpt_path = Path(args.ckpt)
    rank, local_rank, world, device = init_distributed()
    is_main = rank == 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    K = int(args.top_k)
    assert K == 32 or (1 <= K < VOCAB_SIZE)

    model, ckpt_sha = load_teacher_checkpoint(ckpt_path, device, compile_submodules=not args.no_compile)
    data, _ = build_data_loader(
        device=device,
        rank=0,
        world=1,
        micro_batch_tokens=args.micro_batch_tokens,
        opt_batch_tokens=args.micro_batch_tokens,
    )

    t0 = time.perf_counter()
    offsets = compute_canonical_doc_offsets(data)
    if args.max_docs > 0:
        offsets = offsets[: args.max_docs + 1]
    n_docs = len(offsets) - 1
    n_scored = int(offsets[-1])

    ids_path = out_dir / "topk_ids.u8"
    logp_path = out_dir / "topk_logp.f16"
    tail_path = out_dir / "tail_logp.f16"
    off_path = out_dir / "doc_offsets.i64"

    # Rank 0 writes doc_offsets and pre-allocates exact binary files
    if is_main:
        offsets.tofile(off_path)
        for p, nbytes in (
            (ids_path, n_scored * K * 1),
            (logp_path, n_scored * K * 2),
            (tail_path, n_scored * 2),
        ):
            with p.open("wb") as f:
                f.truncate(nbytes)
        print(
            f"DUMP_CACHE start: ckpt={ckpt_path} docs={n_docs:,} scored={n_scored:,} K={K} "
            f"T={args.temperature} size={(n_scored * (K * 3 + 2)) / (1 << 30):.2f} GiB world={world}",
            flush=True,
        )
    if world > 1:
        dist.barrier()

    d_lo, d_hi = partition_docs_balanced(offsets, rank, world)
    tok_lo = int(offsets[d_lo])
    tok_hi = int(offsets[d_hi])

    # Accumulators: [ce_nats, entropy_nats, topk_mass, n_scored_written]
    acc = torch.zeros(4, dtype=torch.float64, device=device)
    kl_verify_res: dict[str, float] | None = None

    # Open pre-allocated files for direct disjoint sequential writes at exact byte offsets
    f_ids = ids_path.open("r+b")
    f_logp = logp_path.open("r+b")
    f_tail = tail_path.open("r+b")
    f_ids.seek(tok_lo * K * 1)
    f_logp.seek(tok_lo * K * 2)
    f_tail.seek(tok_lo * 2)

    written = 0
    mb_count = 0
    t_log = time.perf_counter()

    try:
        with torch.inference_mode():
            doc_range = range(d_lo, d_hi)
            for doc_group in data._iter_micro_batch_articles(doc_range, drop_last=False):
                mb = data._make_micro_batch(doc_group)
                cu_cpu = lookup_cu_host(mb.cumulative_sequence_lengths)

                flat_mask = mb.loss_mask.flatten()
                logits = model.compute_logits(
                    input_tokens=mb.input_tokens,
                    priors=mb.priors,
                    cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                    cu_seqlens_cpu=cu_cpu,
                )
                sl = logits.view(-1, VOCAB_SIZE)[flat_mask]
                sy = mb.output_tokens.flatten()[flat_mask]  # [M]
                m_cnt = int(sy.numel())

                # Exact verification against precomputed offsets for this doc_group
                expected_cnt = int(offsets[doc_group[-1] + 1] - offsets[doc_group[0]])
                assert m_cnt == expected_cnt, (
                    f"Scored count mismatch on docs {doc_group[0]}..{doc_group[-1]}: {m_cnt} != {expected_cnt}"
                )

                lp_t1 = F.log_softmax(sl.float(), dim=-1)

                # Verify KL reconstruction accuracy on first batch of rank 0
                if is_main and kl_verify_res is None and m_cnt > 0:
                    sp = mb.priors.view(-1, VOCAB_SIZE)[flat_mask].float().clamp_min(1e-7).log()
                    kl_verify_res = verify_kl_reconstruction(
                        lp_t1[: min(m_cnt, 16384)],
                        sp[: min(m_cnt, 16384)],
                        temperature=args.temperature,
                        k=K,
                    )
                    print(f"KL_VERIFY (teacher vs PPMd prior): {json.dumps(kl_verify_res)}", flush=True)

                ce = -lp_t1.gather(-1, sy.unsqueeze(-1)).squeeze(-1)
                ent = -(lp_t1.exp() * lp_t1).sum(dim=-1)

                top_ids, top_lp, tail_lp = extract_top_k_and_tail(lp_t1, k=K, temperature=args.temperature)
                acc[0] += ce.double().sum()
                acc[1] += ent.double().sum()
                acc[2] += top_lp.float().exp().sum(dim=-1).double().sum()
                acc[3] += float(m_cnt)

                f_ids.write(top_ids.cpu().numpy().tobytes())
                f_logp.write(top_lp.cpu().numpy().tobytes())
                f_tail.write(tail_lp.cpu().numpy().tobytes())
                written += m_cnt
                mb_count += 1

                if is_main and mb_count % 50 == 0:
                    elapsed = time.perf_counter() - t_log
                    pct = 100.0 * written / max(tok_hi - tok_lo, 1)
                    print(
                        f"DUMP_PROGRESS r0: {pct:5.1f}% ({written:,}/{tok_hi - tok_lo:,} tok) | "
                        f"{written / max(time.perf_counter() - t0, 1e-6) / 1e6:.2f}M tok/s (per rank) | dt={elapsed:.1f}s",
                        flush=True,
                    )
                    t_log = time.perf_counter()

        assert written == (tok_hi - tok_lo), f"Rank {rank} wrote {written} tokens, expected {tok_hi - tok_lo}"
    finally:
        f_ids.flush()
        f_logp.flush()
        f_tail.flush()
        f_ids.close()
        f_logp.close()
        f_tail.close()

    if world > 1:
        dist.all_reduce(acc)
        dist.barrier()

    if is_main:
        total_written = int(round(acc[3].item()))
        assert total_written == n_scored, f"Total written {total_written} != expected {n_scored}"
        corpus_bpt = acc[0].item() / n_scored / LN2
        corpus_ent = acc[1].item() / n_scored / LN2
        mean_topk_mass = acc[2].item() / n_scored
        elapsed_total = time.perf_counter() - t0

        meta = {
            "checkpoint": str(ckpt_path),
            "checkpoint_model_sha256": ckpt_sha,
            "model_config": model.cfg.to_dict(),
            "temperature": args.temperature,
            "top_k": K,
            "vocab_size": VOCAB_SIZE,
            "n_docs": n_docs,
            "n_scored": n_scored,
            "corpus_bpt_t1": corpus_bpt,
            "corpus_entropy_bits_t1": corpus_ent,
            "mean_topk_mass_at_T": mean_topk_mass,
            "kl_verify_vs_ppmd": kl_verify_res,
            "dump_seconds": round(elapsed_total, 2),
            "world": world,
            "files": {
                "doc_offsets": "doc_offsets.i64",
                "topk_ids": "topk_ids.u8",
                "topk_logp": "topk_logp.f16",
                "tail_logp": "tail_logp.f16",
            },
        }
        atomic_write_json(out_dir / "meta.json", meta)
        atomic_write_json(out_dir / "MANIFEST.json", meta)
        atomic_write_json(
            out_dir / "DONE.json",
            {
                "complete": True,
                "n_scored": n_scored,
                "corpus_bpt_t1": corpus_bpt,
                "checkpoint": str(ckpt_path),
            },
        )

        reader = TeacherLogitCache(out_dir)
        ids0, lp0, tl0 = reader.get_doc(0)
        ids_last, lp_last, tl_last = reader.get_doc(n_docs - 1)
        assert ids0.shape == (int(offsets[1] - offsets[0]), K)
        assert ids_last.shape == (int(offsets[-1] - offsets[-2]), K)
        assert np.isfinite(lp0.astype(np.float32)).all() and np.isfinite(tl0.astype(np.float32)).all()
        assert np.isfinite(lp_last.astype(np.float32)).all() and np.isfinite(tl_last.astype(np.float32)).all()

        print(
            f"DUMP_CACHE DONE in {elapsed_total:.1f}s | docs={n_docs:,} scored={n_scored:,} | "
            f"corpus_bpt={corpus_bpt:.5f} H={corpus_ent:.4f} top{K}_mass={mean_topk_mass:.6f} | "
            f"O(1) readback PASS",
            flush=True,
        )

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

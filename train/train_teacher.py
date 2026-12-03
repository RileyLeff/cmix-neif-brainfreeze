#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Multi-GPU Mega-Teacher Trainer on the preprocessed enwik9 packet stream.

Features:
  - Exact enwik9 packet stream PaketDumpDataLoader (172,458 docs, 487,298,491 scored tokens,
    exact cu_seqlens) with host-side `cu_seqlens_cpu` side table (zero GPU->CPU syncs) and
    exception-safe prefetch.
  - Proper unweighted cross-entropy only.
  - Fixed optimizer grouping: FastMuon ONLY on true 2D hidden linear matrices (cosine WD 0.1 -> 0.03),
    AdamW on embeddings/head (wd=0.01) and on KDA convs/beta_projection/1D controls (wd=0.0).
  - Overlapped DDP (`no_sync()` on grad-accum micro-batches 0..A-2, overlapped all-reduce on A-1);
    also runs cleanly on 1 GPU without torchrun.
  - Atomic epoch checkpoints (model + optimizer + RNG + loader RNG) with clean auto-resume,
    milestone retention, and optional wall-clock deadline yielding (`TRAIN_DEADLINE`).
  - Optional document-panel evaluation (--panel) with entropy, top-1 prob, top-32 probability mass,
    optimal calibration temperature T*, and memorization-gap logging.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import hashlib
import json
import math
import os
import queue
import random
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# Add TFT_TREE (for zctx.zpdump / tft.runner) and this directory to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
TFT_TREE = os.environ.get("TFT_TREE", "")
if TFT_TREE and os.path.isdir(TFT_TREE) and TFT_TREE not in sys.path:
    sys.path.insert(0, TFT_TREE)


def configure_train_tree(train_tree_override: str = "") -> Path:
    """Validate and add the assembled TFT_TREE (containing tft/ and pysrc/) to sys.path."""
    raw = train_tree_override or os.environ.get("TFT_TREE", "")
    tree = Path(raw).resolve() if raw else None
    if tree is None or not (tree / "tft").is_dir() or not (tree / "pysrc").is_dir():
        raise RuntimeError(
            f"Invalid or missing TFT_TREE ({raw!r}): expected an assembled training tree containing "
            "both 'tft/' and 'pysrc/'. See TRAINING.md (Prerequisites) for the 3-line assembly "
            "commands (tree_upstream + tree_overlay + patch_paket11.py) and pass --train-tree or set TFT_TREE."
        )
    s = str(tree)
    if s not in sys.path:
        sys.path.insert(0, s)
    os.environ["TFT_TREE"] = s
    return tree


from teacher_model import PRESETS, MegaTeacher, TeacherConfig, make_config, print_model_report
from teacher_optim import OptimScheduleConfig, TeacherOptimizers, build_teacher_optimizers

LN2 = math.log(2.0)
DEFAULT_PANEL_PATH = ""


# ---------------------------------------------------------------------------
# Host cu_seqlens side table (zero GPU->CPU syncs for chunk_kda & causal_conv1d)
# ---------------------------------------------------------------------------
_CU_HOST_CACHE: collections.OrderedDict[int, torch.Tensor] = collections.OrderedDict()
_CU_CACHE_MAX = 256
_CU_LOCK = threading.Lock()


def remember_cu_host(dev_cu: torch.Tensor, host_cu: torch.Tensor) -> None:
    ptr = dev_cu.data_ptr()
    with _CU_LOCK:
        _CU_HOST_CACHE.pop(ptr, None)
        _CU_HOST_CACHE[ptr] = host_cu
        while len(_CU_HOST_CACHE) > _CU_CACHE_MAX:
            _CU_HOST_CACHE.popitem(last=False)


def lookup_cu_host(dev_cu: torch.Tensor | None) -> torch.Tensor | None:
    if dev_cu is None:
        return None
    ptr = dev_cu.data_ptr()
    with _CU_LOCK:
        h = _CU_HOST_CACHE.get(ptr)
        if h is not None:
            _CU_HOST_CACHE.move_to_end(ptr)
        return h


def install_pkd_cu_host_hook() -> None:
    """Hook PaketDumpDataLoader._make_micro_batch to cache pinned int64 host cu_seqlens."""
    import zctx.zpdump as zp

    if getattr(zp, "_cu_host_hooked", False):
        return
    tl = threading.local()
    orig_tensor = zp.tensor

    def rec_tensor(data, *a, **kw):
        t = orig_tensor(data, *a, **kw)
        if kw.get("dtype") == torch.int32:
            tl.last = t
        return t

    zp.tensor = rec_tensor
    orig_mmb = zp.PaketDumpDataLoader._make_micro_batch

    def _make_micro_batch(self, articles):
        tl.last = None
        mb = orig_mmb(self, articles)
        host = getattr(tl, "last", None)
        if host is not None:
            h = host[0].to(torch.int64)
            if self.device.type == "cuda":
                h = h.pin_memory()
            remember_cu_host(mb.cumulative_sequence_lengths, h)
        return mb

    zp.PaketDumpDataLoader._make_micro_batch = _make_micro_batch
    zp._cu_host_hooked = True


# ---------------------------------------------------------------------------
# Exception-propagating background prefetcher
# ---------------------------------------------------------------------------
class _PrefetchFailure:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException):
        self.exc = exc


def safe_prefetch(iterator: Iterator, num_prefetch: int = 2) -> Iterator:
    q: queue.Queue = queue.Queue(maxsize=num_prefetch)
    end = object()

    def producer():
        try:
            for item in iterator:
                q.put(item)
        except BaseException as e:  # noqa: BLE001
            q.put(_PrefetchFailure(e))
            return
        q.put(end)

    threading.Thread(target=producer, daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, _PrefetchFailure):
            raise RuntimeError("Data loader prefetch failed") from item.exc
        yield item


# ---------------------------------------------------------------------------
# Atomic I/O & checkpoint helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex[:8]}"
    data = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_torch_sync(path: Path, obj: Any) -> None:
    with path.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


def fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj


def capture_rng(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------
def init_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        timeout = datetime.timedelta(seconds=int(os.environ.get("DDP_JOIN_SECONDS", "300")))
        dist.init_process_group(backend="nccl", timeout=timeout)
        rank = dist.get_rank()
        world = dist.get_world_size()
        return rank, local_rank, world, torch.device("cuda", local_rank)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return 0, 0, 1, torch.device("cuda", 0)
    return 0, 0, 1, torch.device("cpu")


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def bcast_bool(flag: bool, rank: int, world: int) -> bool:
    if world == 1:
        return flag
    box = [flag if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return bool(box[0])


# ---------------------------------------------------------------------------
# Loader construction (enwik9 packet stream)
# ---------------------------------------------------------------------------
def build_data_loader(
    device: torch.device,
    rank: int,
    world: int,
    micro_batch_tokens: int,
    opt_batch_tokens: int,
):
    from tft import config as tftcfg
    from tft import runner as tftrun

    tftcfg.MICRO_BATCH_TOKENS = micro_batch_tokens
    tftcfg.OPTIMIZER_BATCH_TOKENS = opt_batch_tokens
    install_pkd_cu_host_hook()
    data = tftrun.make_data_loader(epochs=1, device=device, rank=rank, world_size=world)
    A = data.gradient_accumulation_steps
    assert A * world * data.micro_batch_tokens == opt_batch_tokens, (
        f"A({A}) * world({world}) * micro({data.micro_batch_tokens}) != opt_batch({opt_batch_tokens})"
    )
    return data, A


def iter_epoch_batches(data, groups: list[list[list[int]]], rank: int, world: int) -> Iterator[list[Any]]:
    for article_groups in groups:
        mbs = [
            data._make_micro_batch(articles)
            for idx, articles in enumerate(article_groups)
            if idx % world == rank
        ]
        yield mbs


# ---------------------------------------------------------------------------
# Optional document-panel evaluation + optimal calibration temperature T*
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_panel(
    raw_model: MegaTeacher,
    data: Any,
    panel_path: Path,
    device: torch.device,
    rank: int,
    world: int,
    micro_batch_tokens: int,
) -> dict[str, Any]:
    """Evaluate on an optional document-panel manifest JSON.

    Packs panel documents into isolated varlen micro-batches (identical cu_seqlens isolation
    as single-doc inference), verifies optional per-doc targets_sha256 and scored counts, and logs:
      - panel_bpt, panel_entropy_bits, panel_top1_prob, panel_top32_mass
      - panel_opt_temp (T* minimizing NLL of logits/T) and panel_opt_temp_bpt
    """
    t0 = time.perf_counter()
    assert panel_path.is_file(), f"Missing panel manifest file: {panel_path}"
    manifest_sha = sha256_file(panel_path)

    rows = [r for r in json.loads(panel_path.read_text(encoding="utf-8"))["rows"] if r.get("scope", "main") == "main"]
    assert len(rows) > 0, f"Panel manifest {panel_path} contains no main rows"

    # Pack the 460 panel prefixes into micro-batches of <= micro_batch_tokens (multiple of 128)
    packs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for r in rows:
        fed = int(r["fed"])
        assert fed <= micro_batch_tokens, f"Panel doc {r['doc']} fed={fed} > micro_batch={micro_batch_tokens}"
        if cur and cur_len + fed > micro_batch_tokens:
            packs.append(cur)
            cur = []
            cur_len = 0
        cur.append(r)
        cur_len += fed
    if cur:
        packs.append(cur)

    # Temperature calibration grid: coarse grid in [0.5, 2.5] evaluated in a single pass over logits!
    temp_grid = torch.tensor(
        [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40, 1.55, 1.75, 2.00, 2.50],
        dtype=torch.float64,
        device=device,
    )
    temp_nll = torch.zeros_like(temp_grid)

    # Accumulators: [ce_nats, entropy_nats, top1_prob, top32_mass, n_scored, n_docs]
    acc = torch.zeros(6, dtype=torch.float64, device=device)

    was_training = raw_model.training
    raw_model.eval()
    V = raw_model.cfg.vocabulary_size
    pin = device.type == "cuda"

    for pi in range(rank, len(packs), world):
        pack = packs[pi]
        real_len = sum(int(r["fed"]) for r in pack)
        n_pos = ((real_len + 127) // 128) * 128

        inp = torch.zeros((1, n_pos), dtype=torch.int64, pin_memory=pin)
        out = torch.zeros((1, n_pos), dtype=torch.int64, pin_memory=pin)
        msk = torch.zeros((1, n_pos), dtype=torch.bool, pin_memory=pin)
        pri = torch.zeros((1, n_pos, V), dtype=torch.float16, pin_memory=pin)

        boundaries = [0]
        pos = 0
        for r in pack:
            doc_id = int(r["doc"])
            fed = int(r["fed"])
            eingabe, _ziel, ziel_tok, bewerte, _src, prior_idx = data.zeilen(doc_id)
            y_doc = np.ascontiguousarray(ziel_tok[:fed], dtype="<i8")
            m_doc = np.ascontiguousarray(bewerte[:fed], dtype=bool)
            if "targets_sha256" in r:
                assert hashlib.sha256(y_doc.tobytes()).hexdigest() == r["targets_sha256"], (
                    f"targets_sha256 mismatch on panel doc {doc_id}"
                )
            if "scored" in r:
                assert int(m_doc.sum()) == int(r["scored"]), (
                    f"scored count mismatch on panel doc {doc_id}: {int(m_doc.sum())} vs {r['scored']}"
                )

            p_idx = prior_idx[:fed]
            ps = np.where(p_idx >= 0, p_idx - 1, -1)
            valid = ps >= 0
            p_block = np.asarray(data._priors[np.where(valid, ps, 0)])
            if not valid.all():
                p_block = np.array(p_block, copy=True)
                p_block[~valid] = data._prior0_np

            inp[0, pos : pos + fed] = torch.from_numpy(np.ascontiguousarray(eingabe[:fed]))
            out[0, pos : pos + fed] = torch.from_numpy(y_doc)
            msk[0, pos : pos + fed] = torch.from_numpy(m_doc)
            pri[0, pos : pos + fed] = torch.from_numpy(np.ascontiguousarray(p_block))
            pos += fed
            boundaries.append(pos)

        if pos < n_pos:
            boundaries.append(n_pos)

        cu_cpu = torch.tensor(boundaries, dtype=torch.int64)
        cu_dev = torch.tensor([boundaries], dtype=torch.int32, device=device)
        inp_dev = inp.to(device, non_blocking=pin)
        out_dev = out.to(device, non_blocking=pin)
        msk_dev = msk.to(device, non_blocking=pin)
        pri_dev = pri.to(device, non_blocking=pin)

        logits = raw_model.compute_logits(
            input_tokens=inp_dev,
            priors=pri_dev,
            cumulative_sequence_lengths=cu_dev,
            cu_seqlens_cpu=cu_cpu,
        )
        flat_mask = msk_dev.flatten()
        sl = logits.view(-1, V)[flat_mask].float()  # [M, 208]
        sy = out_dev.flatten()[flat_mask]  # [M]

        lp = F.log_softmax(sl, dim=-1)
        p = lp.exp()
        ce = -lp.gather(-1, sy.unsqueeze(-1)).squeeze(-1)
        ent = -(p * lp).sum(dim=-1)
        top1 = p.amax(dim=-1)
        top32_mass = torch.topk(p, k=min(32, V), dim=-1).values.sum(dim=-1)

        acc[0] += ce.double().sum()
        acc[1] += ent.double().sum()
        acc[2] += top1.double().sum()
        acc[3] += top32_mass.double().sum()
        acc[4] += float(sy.numel())
        acc[5] += float(len(pack))

        # Evaluate calibration temperature grid in chunks to keep memory tiny
        chunk = 16384
        for c0 in range(0, sl.size(0), chunk):
            sl_c = sl[c0 : c0 + chunk]
            sy_c = sy[c0 : c0 + chunk]
            for ti in range(temp_grid.numel()):
                inv_t = float(1.0 / temp_grid[ti].item())
                temp_nll[ti] += F.cross_entropy(sl_c * inv_t, sy_c, reduction="sum").double()

    if world > 1:
        dist.all_reduce(acc)
        dist.all_reduce(temp_nll)

    if was_training:
        raw_model.train()

    n_scored = int(round(acc[4].item()))
    n_docs = int(round(acc[5].item()))
    assert n_docs == len(rows), f"Evaluated {n_docs} panel docs, expected {len(rows)}"
    assert n_scored > 0, "Evaluated 0 scored tokens in panel"

    panel_bpt = acc[0].item() / n_scored / LN2
    panel_entropy_bits = acc[1].item() / n_scored / LN2
    panel_top1_prob = acc[2].item() / n_scored
    panel_top32_mass = acc[3].item() / n_scored

    best_idx = int(torch.argmin(temp_nll).item())
    opt_temp = float(temp_grid[best_idx].item())
    opt_temp_bpt = float(temp_nll[best_idx].item() / n_scored / LN2)

    return {
        "panel_docs": n_docs,
        "panel_scored": n_scored,
        "panel_manifest_sha256": manifest_sha,
        "panel_bpt": panel_bpt,
        "panel_entropy_bits": panel_entropy_bits,
        "panel_entropy_ratio": panel_entropy_bits / max(panel_bpt, 1e-12),
        "panel_top1_prob": panel_top1_prob,
        "panel_top32_mass": panel_top32_mass,
        "panel_opt_temp": opt_temp,
        "panel_opt_temp_bpt": opt_temp_bpt,
        "panel_temp_gain_bpt": panel_bpt - opt_temp_bpt,
        "panel_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Atomic epoch checkpointing + auto-resume
# ---------------------------------------------------------------------------
def find_latest_checkpoint(out_dir: Path) -> tuple[Path | None, dict[str, Any] | None]:
    latest_path = out_dir / "LATEST.json"
    if not latest_path.exists():
        return None, None
    meta = json.loads(latest_path.read_text(encoding="utf-8"))
    ckpt_dir = Path(meta["checkpoint"])
    committed = ckpt_dir / "COMMITTED.json"
    if not committed.exists():
        raise RuntimeError(f"LATEST.json points to uncommitted checkpoint {ckpt_dir}")
    cmeta = json.loads(committed.read_text(encoding="utf-8"))
    return ckpt_dir, cmeta


def commit_checkpoint(
    out_dir: Path,
    raw_model: MegaTeacher,
    opts: TeacherOptimizers,
    epoch: int,
    step: int,
    generator: np.random.Generator,
    rank: int,
    world: int,
    device: torch.device,
    report: dict[str, Any],
    milestones: set[int],
    keep_every: int,
) -> float:
    t0 = time.perf_counter()
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    token_box = [uuid.uuid4().hex[:8] if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(token_box, src=0)
    tmp_dir = ckpt_root / f"e{epoch:04d}.tmp-{token_box[0]}"
    dest_dir = ckpt_root / f"e{epoch:04d}"

    if rank == 0:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    save_torch_sync(tmp_dir / f"rng-r{rank}.pt", to_cpu(capture_rng(device)))
    if world > 1:
        dist.barrier()

    if rank == 0:
        model_cpu = to_cpu(raw_model.state_dict())
        opt_cpu = to_cpu(opts.state_dict())
        save_torch_sync(tmp_dir / "model.pt", model_cpu)
        save_torch_sync(tmp_dir / "opt.pt", opt_cpu)
        save_torch_sync(
            tmp_dir / "state.pt",
            {
                "epoch": epoch,
                "step": step,
                "world": world,
                "model_config": raw_model.cfg.to_dict(),
                "loader_rng": generator.bit_generator.state,
            },
        )
        committed_meta = {
            "epoch": epoch,
            "step": step,
            "world": world,
            "model_config": raw_model.cfg.to_dict(),
            "report": report,
            "model_sha256": sha256_file(tmp_dir / "model.pt"),
            "timestamp": time.time(),
        }
        atomic_write_json(tmp_dir / "COMMITTED.json", committed_meta)
        fsync_dir(tmp_dir)
        if dest_dir.exists():
            # Clean replace if re-committing same epoch
            import shutil

            shutil.rmtree(dest_dir)
        os.rename(tmp_dir, dest_dir)
        fsync_dir(ckpt_root)
        atomic_write_json(
            out_dir / "LATEST.json",
            {
                "checkpoint": str(dest_dir),
                "epoch": epoch,
                "step": step,
                "model_sha256": committed_meta["model_sha256"],
            },
        )

        # Prune old non-milestone optimizer states (keep latest opt.pt for resume + milestone model.pt)
        for prev in sorted(ckpt_root.glob("e[0-9][0-9][0-9][0-9]")):
            if prev == dest_dir:
                continue
            prev_ep = int(prev.name[1:])
            is_milestone = (prev_ep in milestones) or (keep_every > 0 and prev_ep % keep_every == 0)
            old_opt = prev / "opt.pt"
            if old_opt.exists():
                old_opt.unlink()
            if not is_milestone:
                import shutil

                shutil.rmtree(prev, ignore_errors=True)

    if world > 1:
        dist.barrier()
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Mega-Teacher on the enwik9 packet stream")
    p.add_argument("--out", required=True, help="Output run directory")
    p.add_argument("--train-tree", default="", help="Path to assembled TFT_TREE containing tft/ and pysrc/")
    p.add_argument("--preset", default="100m", choices=sorted(PRESETS))
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--d-mlp", type=int, default=None)
    p.add_argument("--n-q-heads", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--grad-ckpt", default="mlp", choices=("none", "mlp", "all"))
    p.add_argument("--attention-impl", default="flash_attention_2", choices=("flash_attention_2", "flex_attention", "sdpa"))
    p.add_argument("--no-attnres", action="store_true")
    p.add_argument("--no-compile", action="store_true")

    # Training schedule
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--muon-lr", type=float, default=2.0e-3)
    p.add_argument("--adamw-lr", type=float, default=1.5e-3)
    p.add_argument("--warmup-start-mult", type=float, default=0.05)
    p.add_argument("--min-lr-mult", type=float, default=0.05)
    p.add_argument("--muon-wd-start", type=float, default=0.10)
    p.add_argument("--muon-wd-end", type=float, default=0.03)
    p.add_argument("--adamw-wd", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--micro-batch-tokens", type=int, default=int(os.environ.get("TFT_MICRO_BATCH_TOKENS", "131072")))
    p.add_argument("--opt-batch-tokens", type=int, default=int(os.environ.get("TFT_OPTIMIZER_BATCH_TOKENS", "1048576")))
    p.add_argument("--seed", type=int, default=1)

    # Eval, checkpoints & deadline
    p.add_argument("--panel", default=os.environ.get("EVAL_PANEL", DEFAULT_PANEL_PATH), help="Optional document-panel JSON")
    p.add_argument("--eval-every", type=int, default=0, help="Run optional --panel eval every N epochs (0=off)")
    p.add_argument("--keep-every", type=int, default=4, help="Keep milestone model.pt every N epochs")
    p.add_argument("--milestone-epochs", default="2,4,6,8,10,12,16,20,24")
    p.add_argument("--deadline-margin-sec", type=float, default=1200.0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--smoke-steps", type=int, default=0, help="Stop after N optimizer steps (smoke test)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_train_tree(args.train_tree)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rank, local_rank, world, device = init_distributed()
    is_main = rank == 0

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed = args.seed * 1000 + rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Auto-fallback flash_attention_2 -> flex_attention if flash_attn is not installed in container
    if args.attention_impl == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            if is_main:
                print("NOTE: flash_attn not installed in container; falling back to --attention-impl flex_attention", flush=True)
            args.attention_impl = "flex_attention"

    # Build model config (auto-resume loads saved config to guarantee exact architecture match)
    latest_dir, latest_meta = find_latest_checkpoint(out_dir)
    if latest_dir is not None and latest_meta is not None:
        cfg = TeacherConfig.from_dict(latest_meta["model_config"])
        # Allow runtime execution flags (grad_ckpt, compile) to be updated on resume
        cfg = TeacherConfig(
            **{
                **cfg.to_dict(),
                "softmax_layers": cfg.softmax_layers,
                "grad_ckpt": args.grad_ckpt,
                "compile_submodules": not args.no_compile,
                "attention_impl": args.attention_impl,
            }
        )
    else:
        cfg = make_config(
            args.preset,
            n_layers=args.n_layers,
            d_model=args.d_model,
            d_mlp=args.d_mlp,
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            window_size=args.window_size,
            grad_ckpt=args.grad_ckpt,
            attention_impl=args.attention_impl,
            use_attnres=not args.no_attnres,
            compile_submodules=not args.no_compile,
            activation_dtype="bfloat16" if device.type == "cuda" else "float32",
        )

    raw_model = MegaTeacher(cfg).to(device)
    if is_main:
        model_report = print_model_report(raw_model, micro_batch_tokens=args.micro_batch_tokens)
    else:
        model_report = {}

    # Broadcast initial weights from rank 0 before wrapping in DDP
    if world > 1 and latest_dir is None:
        with torch.no_grad():
            for v in raw_model.state_dict().values():
                dist.broadcast(v, src=0)

    opt_cfg = OptimScheduleConfig(
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        warmup_epochs=args.warmup_epochs,
        total_epochs=float(args.epochs),
        warmup_start_mult=args.warmup_start_mult,
        min_lr_mult=args.min_lr_mult,
        muon_wd_start=args.muon_wd_start,
        muon_wd_end=args.muon_wd_end,
        adamw_wd=args.adamw_wd,
    )
    opts = build_teacher_optimizers(raw_model, opt_cfg, verbose=is_main)

    # Data loader (enwik9 packet stream PaketDumpDataLoader)
    data, grad_accum = build_data_loader(
        device=device,
        rank=rank,
        world=world,
        micro_batch_tokens=args.micro_batch_tokens,
        opt_batch_tokens=args.opt_batch_tokens,
    )
    generator = np.random.default_rng(seed=0)
    epoch = 0
    step = 0

    if latest_dir is not None:
        state = torch.load(latest_dir / "state.pt", map_location="cpu", weights_only=False)
        raw_model.load_state_dict(torch.load(latest_dir / "model.pt", map_location=device, weights_only=True), strict=True)
        opts.load_state_dict(torch.load(latest_dir / "opt.pt", map_location=device, weights_only=False))
        rng_path = latest_dir / f"rng-r{rank}.pt"
        if not rng_path.exists():
            rng_path = latest_dir / "rng-r0.pt"
        restore_rng(torch.load(rng_path, map_location="cpu", weights_only=False), device)
        generator.bit_generator.state = state["loader_rng"]
        epoch = int(state["epoch"])
        step = int(state["step"])
        if is_main:
            print(f"RESUMED from {latest_dir} (epoch={epoch}, step={step})", flush=True)

    # Wrap in DDP (overlapped backward + all-reduce on last grad-accum micro-batch!)
    model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else raw_model

    milestones = {int(x) for x in args.milestone_epochs.split(",") if x.strip()}
    deadline_env = float(os.environ.get("TRAIN_DEADLINE", "0") or "0")
    deadline = deadline_env if deadline_env > 0 else float("inf")
    panel_path = Path(args.panel) if args.panel else None

    if is_main:
        atomic_write_json(
            out_dir / "run_config.json",
            {
                "args": vars(args),
                "model": model_report,
                "optimizer_groups": opts.group_report,
                "world": world,
                "grad_accum": grad_accum,
                "n_articles": int(data.n_articles),
                "device": torch.cuda.get_device_name(local_rank) if device.type == "cuda" else "cpu",
                "torch": torch.__version__,
            },
        )

    epoch_times: list[float] = []
    params_list = [p for p in raw_model.parameters() if p.requires_grad]

    while epoch < args.epochs:
        # Yield cleanly if a whole epoch won't fit before wall-clock deadline
        if epoch_times:
            est_next = max(epoch_times[-3:]) * 1.15 + args.deadline_margin_sec
            should_yield = bcast_bool(time.time() + est_next >= deadline, rank, world)
            if should_yield:
                if is_main:
                    atomic_write_json(
                        out_dir / "YIELD.json",
                        {"epoch": epoch, "step": step, "reason": "next epoch exceeds deadline margin", "deadline": deadline},
                    )
                    print(f"YIELD before epoch {epoch + 1} (deadline margin)", flush=True)
                break

        perm = generator.permutation(data.n_articles)
        groups = list(data._iter_batch_article_groups(perm))
        n_updates = len(groups)
        assert n_updates > 0, "Empty epoch: check micro_batch_tokens and opt_batch_tokens"

        raw_model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.perf_counter()
        t_mark = t_ep

        # Epoch accumulators: [ce_nats, entropy_nats, top1_prob, n_scored]
        ep_acc = torch.zeros(4, dtype=torch.float64, device=device)
        interrupted = False

        for k, micro_batches in enumerate(safe_prefetch(iter_epoch_batches(data, groups, rank, world))):
            if bcast_bool(time.time() + args.deadline_margin_sec >= deadline, rank, world):
                interrupted = True
                break

            epoch_pos = epoch + (k / n_updates)
            sched = opts.update_schedule(epoch_pos)

            step_acc = torch.zeros(4, dtype=torch.float64, device=device)
            n_mb = len(micro_batches)
            # Normalize by (grad_accum * micro_batch_tokens) so loss is mean per-token scale
            # (~0.9 * mean_ce_nats), keeping grad_norm O(1) so grad_clip=1.0 works properly
            # instead of shrinking AdamW gradients by ~300,000x!
            loss_denom = float(grad_accum) * float(args.micro_batch_tokens)
            for mb_idx, mb in enumerate(micro_batches):
                cu_cpu = lookup_cu_host(mb.cumulative_sequence_lengths)
                # Overlap DDP all-reduce ONLY on the final micro-batch of the accumulation step!
                sync_ctx = model.no_sync() if (world > 1 and mb_idx < n_mb - 1) else contextlib.nullcontext()
                with sync_ctx:
                    loss_sum, m = model(
                        input_tokens=mb.input_tokens,
                        priors=mb.priors,
                        loss_mask=mb.loss_mask,
                        output_tokens=mb.output_tokens,
                        cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                        cu_seqlens_cpu=cu_cpu,
                        return_metrics=True,
                    )
                    (loss_sum / loss_denom).backward()

                step_acc[0] += m["ce_nats_sum"]
                step_acc[1] += m["entropy_nats_sum"]
                step_acc[2] += m["top1_prob_sum"]
                step_acc[3] += m["n_scored"]

            if world > 1:
                dist.all_reduce(step_acc)

            if args.grad_clip > 0.0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params_list, args.grad_clip).item())
            else:
                grad_norm = 0.0

            assert bool(torch.isfinite(step_acc).all()), f"Non-finite loss/metrics at step {step}"
            assert math.isfinite(grad_norm), f"Non-finite grad_norm={grad_norm} at step {step}"

            opts.step()
            opts.zero_grad(set_to_none=True)
            step += 1
            ep_acc += step_acc

            if is_main:
                now = time.perf_counter()
                dt = now - t_mark
                t_mark = now
                n_sc = max(step_acc[3].item(), 1.0)
                step_bpt = step_acc[0].item() / n_sc / LN2
                step_ent = step_acc[1].item() / n_sc / LN2
                step_top1 = step_acc[2].item() / n_sc
                tok_s = args.opt_batch_tokens / max(dt, 1e-6)
                mem_mb = (torch.cuda.max_memory_allocated(device) >> 20) if device.type == "cuda" else 0

                row = {
                    "step": step,
                    "epoch": round(epoch_pos, 5),
                    "k": k,
                    "of": n_updates,
                    "bpt": round(step_bpt, 5),
                    "entropy_bits": round(step_ent, 5),
                    "top1_prob": round(step_top1, 5),
                    "grad_norm": round(grad_norm, 3),
                    "lr_muon": round(sched["lr_muon"], 7),
                    "lr_adamw": round(sched["lr_adamw"], 7),
                    "wd_muon": round(sched["wd_muon"], 5),
                    "tok_per_s": round(tok_s, 1),
                    "seconds": round(dt, 3),
                    "mem_mb": mem_mb,
                }
                with (out_dir / "updates.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                if k < 3 or (k + 1) % args.log_every == 0 or (k + 1) == n_updates:
                    print(
                        f"STEP {step:6d} | ep {epoch_pos:6.3f} ({k+1:4d}/{n_updates}) | "
                        f"bpt={step_bpt:.4f} H={step_ent:.4f} top1={step_top1:.3f} | "
                        f"gn={grad_norm:.2f} lrM={sched['lr_muon']:.2e} wdM={sched['wd_muon']:.4f} | "
                        f"{tok_s/1e6:.2f}M tok/s | {mem_mb}MB",
                        flush=True,
                    )

            if args.smoke_steps > 0 and step >= args.smoke_steps:
                if is_main:
                    print(f"SMOKE_DONE step={step}", flush=True)
                if is_dist():
                    dist.destroy_process_group()
                return

        if interrupted:
            if is_main:
                atomic_write_json(
                    out_dir / "YIELD.json",
                    {"epoch": epoch, "uncommitted_step": step, "reason": "deadline margin hit mid-epoch"},
                )
                print(f"YIELD mid-epoch {epoch} (discarded uncommitted steps; will resume cleanly from epoch {epoch})", flush=True)
            break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_seconds = time.perf_counter() - t_ep
        epoch += 1

        ep_sc = max(ep_acc[3].item(), 1.0)
        train_bpt = ep_acc[0].item() / ep_sc / LN2
        train_ent = ep_acc[1].item() / ep_sc / LN2
        train_top1 = ep_acc[2].item() / ep_sc
        mem_mb = (torch.cuda.max_memory_allocated(device) >> 20) if device.type == "cuda" else 0

        report: dict[str, Any] = {
            "epoch": epoch,
            "step": step,
            "train_bpt": train_bpt,
            "train_entropy_bits": train_ent,
            "train_top1_prob": train_top1,
            "train_scored": int(round(ep_sc)),
            "epoch_seconds": round(ep_seconds, 2),
            "mem_mb": mem_mb,
            "lr_muon": sched["lr_muon"],
            "lr_adamw": sched["lr_adamw"],
            "wd_muon": sched["wd_muon"],
        }

        # Optional document-panel evaluation
        if args.eval_every > 0 and args.panel and panel_path is not None and panel_path.is_file() and (
            epoch % args.eval_every == 0 or epoch == args.epochs
        ):
            panel_res = evaluate_panel(
                raw_model=raw_model,
                data=data,
                panel_path=panel_path,
                device=device,
                rank=rank,
                world=world,
                micro_batch_tokens=args.micro_batch_tokens,
            )
            panel_res["panel_gap_bpt"] = panel_res["panel_bpt"] - train_bpt
            report.update(panel_res)
            if is_main:
                atomic_write_json(out_dir / f"panel-e{epoch:04d}.json", {"epoch": epoch, "step": step, **panel_res})
                with (out_dir / "eval.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"epoch": epoch, "step": step, **panel_res}) + "\n")
                print(
                    f"PANEL ep={epoch:3d} | panel_bpt={panel_res['panel_bpt']:.5f} "
                    f"(gap={panel_res['panel_gap_bpt']:+.5f}) | "
                    f"H={panel_res['panel_entropy_bits']:.4f} ratio={panel_res['panel_entropy_ratio']:.3f} "
                    f"top1={panel_res['panel_top1_prob']:.4f} top32_mass={panel_res['panel_top32_mass']:.6f} | "
                    f"T*={panel_res['panel_opt_temp']:.2f} (T*_bpt={panel_res['panel_opt_temp_bpt']:.5f}) | "
                    f"{panel_res['panel_seconds']:.1f}s",
                    flush=True,
                )

        ckpt_s = commit_checkpoint(
            out_dir=out_dir,
            raw_model=raw_model,
            opts=opts,
            epoch=epoch,
            step=step,
            generator=generator,
            rank=rank,
            world=world,
            device=device,
            report=report,
            milestones=milestones,
            keep_every=args.keep_every,
        )
        report["ckpt_seconds"] = round(ckpt_s, 2)
        epoch_times.append(ep_seconds + ckpt_s)

        if is_main:
            with (out_dir / "epochs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")
            print(
                f"EPOCH {epoch:3d}/{args.epochs} DONE | train_bpt={train_bpt:.5f} H={train_ent:.4f} | "
                f"time={ep_seconds:.1f}s ckpt={ckpt_s:.1f}s mem={mem_mb}MB",
                flush=True,
            )

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

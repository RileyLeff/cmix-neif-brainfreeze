#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Multi-GPU Frozen-Q (zero-dW) pure-CE BF16-scale + continuous-parameter polish.

Freezes every quantized weight's integer code q in [-cap, +cap] (keeping container
size virtually constant, ~0 B growth) and optimizes ONLY:
  - BF16-STE per-row weight scales (155 tensors, ~39k params)
  - Activation quantizer scales + continuous FP32 parameters (AttnRes queries,
    prior logit-mixing head, linear-attention controls, norms; ~44k params)
under pure cross-entropy (lam=0, wd=0).

Also supports converting a signed-8-bit (S8) checkpoint to unsigned-8-bit ReLU^2
(FX2_ACT_U8, [0..254]) on mlp.down via `--u8-mlp-down --u8-halve-init-scale`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import train_qat as tq


def init_dist():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world, device


def install_frozen_q_bf16_scales(raw: torch.nn.Module, is_main: bool = True):
    """Freeze all weight integer codes q and attach signed BF16-STE scale-only forward."""
    from pysrc.quantization import Quantize

    frozen_info = []
    n_q_params = 0
    scale_param_ids = set()

    for mname, mod in raw.named_modules():
        if not isinstance(mod, Quantize) or mod.batched or not hasattr(mod, "qrow"):
            continue
        if len(mod.size) != 2:
            continue
        parent_name = mname.rsplit(".", 1)[0]
        parent = raw.get_submodule(parent_name)
        with torch.no_grad():
            q_fixed = mod(parent.weight, None, True).to(torch.float32)
            ref_deq = mod(parent.weight, None, False).float()
            eps = float(mod.quant.epsilon) if mod.quant.epsilon is not None else 1e-24
            s0 = mod.scale.detach().float().bfloat16().float()
            s0 = torch.where(s0 >= 0, s0.abs().clamp_min(eps), -s0.abs().clamp_min(eps))
            chk_deq = q_fixed * s0.view(-1, 1)
            diff = float((chk_deq - ref_deq).abs().max().item())
            assert diff < 1e-6, f"Frozen-Q mismatch on {mname}: max_diff={diff}"
            mod.scale.data.copy_(s0)
        parent.weight.requires_grad_(False)
        mod.register_buffer("q_fixed_buf", q_fixed, persistent=False)
        mod._q_eps = eps
        n_q_params += q_fixed.numel()
        scale_param_ids.add(id(mod.scale))

        def _frozen_q_fwd(self, input, initialize_scales_steps=None, return_ints=False):
            if return_ints:
                return self.q_fixed_buf.to(torch.int64)
            s_raw = self.scale.float()
            s_bf16 = s_raw.bfloat16().float()
            s_bf16 = torch.where(
                s_bf16 >= 0,
                s_bf16.abs().clamp_min(self._q_eps),
                -s_bf16.abs().clamp_min(self._q_eps),
            )
            s_ste = s_raw + (s_bf16 - s_raw).detach()
            out = self.q_fixed_buf * s_ste.view(-1, 1)
            return out.to(input.dtype)

        mod.forward = types.MethodType(_frozen_q_fwd, mod)
        frozen_info.append((parent, mod))

    scale_params = []
    cont_params = []
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in scale_param_ids or name.endswith(".scale"):
            scale_params.append((name, p))
        else:
            cont_params.append((name, p))

    if is_main:
        ns = sum(p.numel() for _, p in scale_params)
        nc = sum(p.numel() for _, p in cont_params)
        print(
            f"[FROZEN-Q] Frozen {len(frozen_info)} weight matrices ({n_q_params:,} int codes); "
            f"trainable: scales={ns:,} ({len(scale_params)} tensors) + continuous={nc:,} ({len(cont_params)} tensors) "
            f"= {ns + nc:,} total",
            flush=True,
        )
    return frozen_info, [p for _, p in scale_params], [p for _, p in cont_params]


@torch.no_grad()
def commit_frozen_q_weights_(frozen_info, is_main: bool = True) -> None:
    """Rewrite parent.weight = q_fixed * signed_bf16(scale) so export preserves q_fixed 100%."""
    max_q_err = 0.0
    for parent, mod in frozen_info:
        s_bf16 = mod.scale.data.float().bfloat16().float()
        s_bf16 = torch.where(
            s_bf16 >= 0,
            s_bf16.abs().clamp_min(mod._q_eps),
            -s_bf16.abs().clamp_min(mod._q_eps),
        )
        mod.scale.data.copy_(s_bf16)
        q = mod.q_fixed_buf
        w_new = q * s_bf16.view(-1, 1)
        parent.weight.data.copy_(w_new.to(parent.weight.dtype))
        q_chk = torch.clamp(torch.round(w_new / s_bf16.view(-1, 1)), -mod.qrow.view(-1, 1), mod.qrow.view(-1, 1))
        err = float((q_chk - q).abs().max().item())
        if err > max_q_err:
            max_q_err = err
    if is_main:
        print(f"[FROZEN-Q] Committed weights; max_q_roundtrip_err={max_q_err:.1f} (must be 0.0)", flush=True)
    assert max_q_err == 0.0, f"q roundtrip mismatch: {max_q_err}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen-Q BF16-scale + continuous-parameter polish")
    ap.add_argument("--out", type=str, required=True, help="Output directory")
    ap.add_argument("--source", type=str, required=True, help="Input QAT checkpoint model.tch")
    ap.add_argument("--qrow", type=str, required=True, help="Per-row qmax file qrow.npz")
    ap.add_argument("--train-tree", type=str, default="", help="Optional override for TFT_TREE")
    ap.add_argument("--u8-mlp-down", action="store_true", help="Enable FX2_ACT_U8 [0..254] on mlp.down")
    ap.add_argument("--u8-halve-init-scale", action="store_true", help="Halve mlp.down activation scale on load (S8->U8)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-scale", type=float, default=0.0, help="Override LR for scale params (0 => --lr)")
    ap.add_argument("--lr-cont", type=float, default=0.0, help="Override LR for continuous params (0 => --lr)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--panel-path", type=str, default="", help="Optional document-panel JSON for periodic FP32 eval")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--max-eval-docs", type=int, default=160)
    ap.add_argument("--export-np2", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tq.PATHS = tq.resolve_paths(args.train_tree or None, validate=True)

    rank, _local_rank, world, device = init_dist()
    is_main = rank == 0

    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    tq.set_precision_mode("bf16", device)
    raw, _, _ = tq.build_static_model(
        source_model=Path(args.source),
        qrow_path=Path(args.qrow),
        phase="qat",
        device=device,
        reset_caps_to_7=False,
        grad_ckpt=True,
        is_main=is_main,
    )
    if args.u8_mlp_down:
        tq.install_fx2_act_u8_(raw, halve_init_scale=bool(args.u8_halve_init_scale), is_main=is_main)

    from tft import config as tftcfg
    from tft import runner as tr

    tftcfg.MICRO_BATCH_TOKENS = 131072
    tftcfg.OPTIMIZER_BATCH_TOKENS = 1048576
    data = tr.make_data_loader(1, device, rank, world)
    panel_path = Path(args.panel_path) if args.panel_path else None
    eval_data = tr.make_data_loader(1, device, 0, 1) if (is_main and panel_path and panel_path.is_file()) else None

    frozen_info, scale_params, cont_params = install_frozen_q_bf16_scales(raw, is_main=is_main)
    train_params = scale_params + cont_params

    if world > 1:
        for p in train_params:
            dist.broadcast(p.data, src=0)
        dist.barrier()

    r_before = None
    if is_main and eval_data is not None and panel_path is not None:
        tq.set_precision_mode("fp32", device)
        r_before = tq.evaluate_panel(raw, eval_data, device, panel_path, label="before_polish", max_docs=args.max_eval_docs)
        tq.set_precision_mode("bf16", device)
    if world > 1:
        dist.barrier()

    generator = np.random.default_rng(args.seed)
    epoch_plans = []
    for _ in range(args.epochs):
        perm = generator.permutation(data.n_articles)
        groups = list(data._iter_batch_article_groups(perm))
        epoch_plans.append(groups)
    total_steps = sum(len(g) for g in epoch_plans)
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    lr_scale = args.lr_scale if args.lr_scale > 0 else args.lr
    lr_cont = args.lr_cont if args.lr_cont > 0 else args.lr
    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "base_lr": lr_scale},
            {"params": cont_params, "lr": lr_cont, "base_lr": lr_cont},
        ],
        betas=(0.9, 0.99),
        weight_decay=0.0,
    )
    if is_main:
        print(
            f"[TRAIN] world={world} epochs={args.epochs} total_steps={total_steps} "
            f"warmup={warmup_steps} lr_scale={lr_scale:.2e} lr_cont={lr_cont:.2e} u8={args.u8_mlp_down}",
            flush=True,
        )

    history = []
    best_bpt = float("inf")
    best_ep = args.epochs
    global_step = 0

    for ep_idx, groups in enumerate(epoch_plans):
        ep = ep_idx + 1
        raw.train()
        t_ep = time.perf_counter()
        ep_nats = 0.0
        ep_tok = 0

        batch_iter = tq.safe_prefetch(
            tq.iter_qat_batches(data, groups, rank, world, device, None, False),
            maxsize=2,
        )
        for mbs, _ in batch_iter:
            opt.zero_grad(set_to_none=True)
            step_nats_t = torch.zeros(1, device=device, dtype=torch.float64)
            step_tok_t = torch.zeros(1, device=device, dtype=torch.float64)

            local_tok = sum(int(mb.loss_mask.view(-1).bool().sum().item()) for mb in mbs)
            tok_tensor = torch.tensor([float(local_tok)], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(tok_tensor, op=dist.ReduceOp.SUM)
            denom = max(float(tok_tensor.item()), 1.0)

            for mb in mbs:
                logits = raw.compute_logits(
                    input_tokens=mb.input_tokens,
                    priors=mb.priors,
                    cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                    override_window_size=None,
                )
                loss_flat = F.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(),
                    mb.output_tokens.view(-1),
                    reduction="none",
                )
                m_flat = mb.loss_mask.view(-1).bool()
                n_m = int(m_flat.sum().item())
                if n_m > 0:
                    loss_sum = loss_flat[m_flat].sum()
                    (loss_sum / denom).backward()
                    step_nats_t += loss_sum.detach().to(torch.float64)
                    step_tok_t += float(n_m)

            if world > 1:
                for p in train_params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                dist.all_reduce(step_nats_t, op=dist.ReduceOp.SUM)
                dist.all_reduce(step_tok_t, op=dist.ReduceOp.SUM)

            ep_nats += float(step_nats_t.item())
            ep_tok += int(step_tok_t.item())

            global_step += 1
            if global_step <= warmup_steps:
                mult = float(global_step) / float(warmup_steps)
            else:
                frac = min(1.0, float(global_step - warmup_steps) / max(float(total_steps - warmup_steps), 1.0))
                mult = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            tq.guard_scales(raw)

            if is_main and (global_step % 100 == 0 or global_step == total_steps):
                print(
                    f"  ep={ep}/{args.epochs} step={global_step}/{total_steps} mult={mult:.4f} "
                    f"bpt={ep_nats / max(ep_tok, 1) / math.log(2):.6f} ({time.perf_counter()-t_ep:.0f}s)",
                    flush=True,
                )

        ep_bpt = ep_nats / max(ep_tok, 1) / math.log(2)
        ep_sec = time.perf_counter() - t_ep
        if is_main:
            print(f"[EPOCH {ep}/{args.epochs}] train_bpt={ep_bpt:.6f} tok={ep_tok:,} time={ep_sec:.1f}s", flush=True)

        do_eval = (ep % max(args.eval_every, 1) == 0) or (ep == args.epochs)
        if do_eval:
            if world > 1:
                dist.barrier()
            if is_main:
                saved_scales = [mod.scale.data.clone() for _, mod in frozen_info]
                commit_frozen_q_weights_(frozen_info, is_main=True)
                rec = dict(epoch=ep, train_bpt=ep_bpt, sec=ep_sec)
                score = ep_bpt
                if eval_data is not None and panel_path is not None and r_before is not None:
                    tq.set_precision_mode("fp32", device)
                    r_ep = tq.evaluate_panel(raw, eval_data, device, panel_path, label=f"ep{ep}_polish", max_docs=args.max_eval_docs)
                    delta_ep = tq.paired_panel_delta(r_ep, r_before)
                    rec.update(eval_bpt=r_ep["bpt"], delta_bpt=delta_ep["delta_bpt"], se_bpt=delta_ep["se_bpt"])
                    score = r_ep["bpt"]
                history.append(rec)
                torch.save(tq.clean_state_dict(raw), out / f"ep{ep}_model.tch")
                if score < best_bpt:
                    best_bpt = score
                    best_ep = ep
                    torch.save(tq.clean_state_dict(raw), out / "model.tch")
                tq.atomic_json(
                    out / "SUMMARY.json",
                    dict(
                        source=args.source,
                        qrow=args.qrow,
                        u8_mlp_down=bool(args.u8_mlp_down),
                        before_bpt=(r_before["bpt"] if r_before else None),
                        best_ep=best_ep,
                        best_bpt=best_bpt,
                        history=history,
                    ),
                )
                if ep < args.epochs:
                    for (_, mod), sc in zip(frozen_info, saved_scales):
                        mod.scale.data.copy_(sc)
                    tq.set_precision_mode("bf16", device)
            if world > 1:
                dist.barrier()

    if is_main and args.export_np2:
        exp = tq.export_fx2tfwp5_np2(
            model_path=out / "model.tch",
            qrow_path=Path(args.qrow),
            out_dir=out / "np2_export",
            export_device="cpu",
        )
        print("[EXPORT]", json.dumps(exp, indent=2), flush=True)
        summary = json.loads((out / "SUMMARY.json").read_text(encoding="utf-8"))
        summary["export"] = exp
        tq.atomic_json(out / "SUMMARY.json", summary)

    if is_main:
        print(f"POLISH_FROZEN_Q_DONE=1 best_ep={best_ep} best_bpt={best_bpt:.6f}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

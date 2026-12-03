# Training & Weight Export Guide (`cmix-neif-brainfreeze`)

This document describes the complete, reproducible training pipeline used to produce the 16-layer static transformer weights, ending with the shipped container (`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`, **`3,223,848 B`**, `BFSGA002` lossless codec, `1.407217 bpt` full 487M corpus, FNV-1a `0xd9a7e2cfa83ce2c0`, SHA-256 `06e64067bbbf113f0c4b547074ed54b9373f228bb62f6a73b603cbeac83a5508`).

All scripts live in [`train/`](train/) and build on top of the upstream data-preparation and export tools in [`training/tf/`](training/tf/).

---

## Pipeline Overview

```
enwik9 packet stream (172,458 docs, 487,298,491 scored tokens)
   │
   ├── 1. Mega-Teacher (24L, d=512, d_mlp=3072, BF16, ~100.4M params)
   │      train/train_teacher.py  ──►  mega_teacher_100m (24 ep, 0.9722 bpt)
   │
   ├── 2. Top-32 Logit Cache (exact top-32 log-probs + residual tail logsumexp)
   │      train/dump_teacher_cache.py  ──►  45 GB memmapped cache (99.54% mass)
   │
   ├── 3. Rate-Distortion QAT + Causal KD (16L, d=192, d_mlp=1024, uniform W4)
   │      train/train_qat.py  ──►  20 epochs, lam=5.8e-9, step_rate=1
   │                              (3,292,650 B, train_bpt=1.410885)
   │
   ├── 4. Brainfreeze BF16-Scale & Continuous Polish (S8 → FX2_ACT_U8 [0..254])
   │      train/polish_frozen_q.py  ──►  4 ep S8 polish + 4 ep U8 conversion polish
   │                                    (1.407685 bpt full 487M corpus, 3,292,874 B)
   │
   └── 5. FX2TFWP5 (.np2.c5) Container Export
          train/export_np2.py  ──►  dead-neuron pruning + bounded Lehmer bits-back
                                    (K=20,349 B, bit-identical round-trip)
```

---

## Prerequisites

The training scripts separate the **assembled Python code tree (`TFT_TREE`)** from the **preprocessed `enwik9` packet data package (`PKG`)**:

1. **Assemble `TFT_TREE` (code tree):** Combine the verbatim upstream `fx2-cmix-transformer` tree with the `cmix-neif` overlay and apply the idempotent packet-loader patch (see [`training/README.md`](training/README.md)):
   ```bash
   export TFT_TREE=/path/to/work/train_tree
   cp -a training/tf/tree_upstream "$TFT_TREE"
   cp -a training/tf/tree_overlay/. "$TFT_TREE/"
   python3 training/tf/2_package/patch_paket11.py "$TFT_TREE"
   ```
2. **Build `PKG` (data package):** Follow [`training/README.md`](training/README.md) and [`training/tf/1_dump/README.md`](training/tf/1_dump/README.md) (`1_dump` and `2_package`) to generate the preprocessed `enwik9` packet dump and causal PPMd prior table (`172,458` documents, `487,298,491` scored tokens, 208-token vocabulary + 8 sentinels + `X=2` predecessors + match channel).
3. **Export the training environment:**
   ```bash
   export PKG=/path/to/enwik9_package_dir
   source training/tf/3_train/tree/exp.env
   export TFT_MICRO_BATCH_TOKENS=131072
   ```
4. **Python environment:** CPython 3.11+, PyTorch with CUDA BF16 support, `flash-linear-attention` (`fla` 0.5.1+), `flash-attn` (for Mega-Teacher; automatically falls back to `flex_attention` if absent), and `numpy`.

All scripts in `train/` accept `--train-tree "$TFT_TREE"` (or read `$TFT_TREE`) and fail fast if `tft/` or `pysrc/` is missing.

---

## Stage 1: Mega-Teacher Training (`train/train_teacher.py`)

We first train an unconstrained BF16 float teacher on the exact `enwik9` packet stream with proper cross-entropy only:

- **Architecture (`--preset 100m`, defined in [`train/teacher_model.py`](train/teacher_model.py)):**
  - `n_layers = 24`, `d_model = 512`, `d_mlp = 3072` (`ReLU^2`), ~`100.37M` parameters
  - 8 sliding-window Softmax attention layers (`2, 5, 8, 11, 14, 17, 20, 23`, `window = 2048`, `8q / 2kv` GQA, `d_head = 64`, half-truncated RoPE + PKO)
  - 16 full-width Kimi linear-attention layers (`8 x 64`, `conv_size = 4`), `AttnRes` block-2 residuals, logit softcap `15.0`, causal PPMd prior logit mixing (`prior_logprob_cap = -12.0`)
- **Optimizer (`train/teacher_optim.py`):**
  - `FastMuon` on true 2D hidden linear matrices (`lr = 2.0e-3`, cosine WD `0.10 -> 0.03`, momentum `0.95`, Nesterov)
  - `AdamW` on embeddings/unembedding (`lr = 1.5e-3`, `wd = 0.01`, `betas = (0.95, 0.99)`) and on 1D / depthwise-conv / gate-control parameters (`wd = 0.0`)
  - 24 epochs total, 1-epoch linear warmup (`0.05 -> 1.0`), cosine decay to `0.05`

```bash
torchrun --nproc_per_node=4 train/train_teacher.py \
  --preset 100m \
  --out /path/to/runs/mega_teacher_100m \
  --epochs 24
```

**Verified Epoch 24 Teacher Metrics:**
- Full-corpus loss (`T = 1.0`, `487,298,491` scored tokens): **`0.972218 bpt`**
- Full-corpus entropy (`T = 1.0`): **`1.023794 bits`**
- 460-document panel (`558,549` scored tokens): **`0.990582 bpt`**, top-1 prob `78.48%`, top-32 probability mass **`99.48%`**

---

## Stage 2: Top-32 Logit Cache Extraction (`train/dump_teacher_cache.py`)

To distill without running the 100M teacher forward pass during every QAT epoch, we stream the Epoch 24 teacher once over all `172,458` documents in canonical order and save an `O(1)` memory-mapped cache:

- `topk_ids.u8` (`uint8[N_scored, 32]`, ~15 GB)
- `topk_logp.f16` (`float16[N_scored, 32]`, ~30 GB)
- `tail_logp.f16` (`float16[N_scored]`, ~930 MB — exact FP32 logsumexp of the remaining 176 tokens)
- `doc_offsets.i64` (`int64[172459]`, 1.4 MB)
- `meta.json`

```bash
torchrun --nproc_per_node=4 train/dump_teacher_cache.py \
  --ckpt /path/to/runs/mega_teacher_100m/checkpoints/e0024 \
  --out /path/to/runs/teacher_top32_cache \
  --temperature 1.0
```

**Verified Cache Quality:** Mean top-32 probability mass across all `487.3M` tokens is **`99.537%`**; lumped-tail KL reconstruction MAE vs exact 208-way KL is `0.0096 bits`.

---

## Stage 3: Static 16-Layer Rate-Distortion QAT + Causal KD (`train/train_qat.py`)

We fine-tune the static 16-layer `d=192`, `d_mlp=1024` AttnRes-B2 transformer (`9,325,119` parameters, 155 quantized weight matrices) starting from a warm-started QAT checkpoint (`model.tch` + `qrow.npz`). You can either start from our released Stage-3 checkpoint or initialize directly from the upstream `cmix-neif-2.0` container using `training/tf/3_train/container_to_tch.py` (generating a matching per-row `qrow.npz` with `qmax = 7` for uniform 4-bit weights, or preserving the upstream per-row `qrow.npz` caps):

- **Quantization:** Uniform per-row 4-bit weights (`[-7..+7]`) with signed BF16 scales; zero weight decay on all quantizer scales (`--wd-scales 0.0`) and sign-preserving scale floor (`2^-80`).
- **Rate-Distortion Objective:** Pooled C1 soft-histogram entropy rate (`--lam 5.8e-9`, `--tau 0.25`) with exact LSQ-preconditioned step-rate gradient (`--step-rate 1`).
- **Causal PPMd-Confidence Gated KD (`train/kd_utils.py`):** Minimizes `(1 - alpha(x)) CE + alpha(x) KL(p_teacher || p_student)` where `alpha(x)` depends strictly on the causal PPMd prior's max probability `p_max` (`1.0x` for `p_max < 0.90`, `0.6x` for `[0.90, 0.99)`, `0.2x` for `>= 0.99`), cosine-annealed from `0.30` to `0.0` at epoch 12, followed by 8 pure-CE epochs (`13..20`).

```bash
torchrun --nproc_per_node=8 train/train_qat.py \
  --source /path/to/start_checkpoint/model.tch \
  --qrow /path/to/start_checkpoint/qrow.npz \
  --out /path/to/runs/qat_lam58_q20 \
  --teacher-cache /path/to/runs/teacher_top32_cache \
  --epochs 20 \
  --base-lr 0.0005 --lr-from 0.06 --lr-to 0.0001 \
  --wd-muon 0.0 --wd-adamw 0.0 --wd-scales 0.0 \
  --lam 5.8e-9 --tau 0.25 --step-rate 1 \
  --teacher-alpha-start 0.30 --teacher-alpha-zero-epoch 12.0 \
  --teacher-schedule cosine --causal-kd-gate 1 \
  --micro-batch-tokens 131072 --opt-batch-tokens 1048576 \
  --seed 11
```

**Verified Stage 3 Endpoint (`e20`):**
- `train_bpt`: `1.410885`
- Active weight hard entropy `H0`: `3,243,678 B` (`2.8121 bits/weight`, `25.98%` zeros)
- Exported `FX2TFWP5` container: **`3,292,650 B`** (FNV-1a `0x6ab64e626cafcf38`)

---

## Stage 4: Brainfreeze Polish & `FX2_ACT_U8` Conversion (`train/polish_frozen_q.py`)

With all 9.23M integer weight codes `q` frozen (guaranteeing ~0 B weight growth), we optimize ONLY the ~39k per-row BF16 weight scales (via BF16-STE) and ~44k activation scales & continuous FP32 parameters under pure cross-entropy (`lam = 0`, `wd = 0`):

### 4a. Signed-8-bit (S8) Brainfreeze Polish (4 epochs)
```bash
torchrun --nproc_per_node=4 train/polish_frozen_q.py \
  --source /path/to/runs/qat_lam58_q20/model.tch \
  --qrow /path/to/runs/qat_lam58_q20/qrow.npz \
  --out /path/to/runs/polish_lam58_s8_ep4 \
  --epochs 4 --lr 3e-4 --export-np2
```

| Epoch | `train_bpt` | 160-doc FP32 `eval_bpt` | Paired `delta_bpt` |
|---:|---:|---:|---:|
| Before | — | 1.528986 | 0.000000 |
| 1 | 1.410635 | 1.528913 | -0.000073 |
| 2 | 1.410054 | 1.527909 | -0.001077 |
| 3 | 1.409330 | 1.527168 | -0.001818 |
| **4** | **1.408781** | **1.526883** | **-0.002102** |

Exported S8 container: `3,292,858 B` (FNV-1a `0xd31f9e96c2584ddd`).

### 4b. Unsigned-8-bit `ReLU^2` (`FX2_ACT_U8`, `[0..254]`) Brainfreeze Polish (4 epochs)
Because `ReLU^2(x) >= 0`, signed 8-bit activation quantization wastes the entire negative half `[-127..-1]`. Switching `mlp.down.quantize_activation` to `buckets = 509` (`[0..254]`) and halving the initial activation scale doubles quantization resolution on `mlp.down` inputs at identical bit width and zero extra AVX2 instructions:

```bash
torchrun --nproc_per_node=4 train/polish_frozen_q.py \
  --source /path/to/runs/polish_lam58_s8_ep4/model.tch \
  --qrow /path/to/runs/qat_lam58_q20/qrow.npz \
  --out /path/to/runs/polish_lam58_u8_ep4 \
  --u8-mlp-down --u8-halve-init-scale \
  --epochs 4 --lr 3e-4 --export-np2
```

| Epoch | `train_bpt` | 160-doc FP32 `eval_bpt` |
|---:|---:|---:|
| 1 | 1.409432 | 1.527422 |
| 2 | 1.409098 | 1.527002 |
| 3 | 1.408416 | 1.525938 |
| **4 (shipped)** | **1.407885** | **1.525937** |

**Verified Full-Corpus (`486,856,908` scored tokens) Evaluation of Shipped Checkpoint:**
- Exact full-corpus loss: **`1.4076853 bpt`** (`475,042,409.85 nats`) — note that the training stream holds `487,298,491` total scored tokens, while the strict standalone full-corpus evaluator scores `486,856,908` tokens after fixed article-window boundary alignment.
- Exported `FX2TFWP5` container: **`3,292,874 B`** (`-451,755 B` vs `cmix-neif-2.0`'s `3,744,629 B`)
- Lehmer bits-back permutation carry: **`20,349 B`** (`0` lost carry bytes, `583` `nA` tensors, `14` `B` tensors, verified bit-identical round-trip)
- FNV-1a 64-bit fingerprint: **`0xb306a58a7e657f47`**
- SHA-256: **`8e23ab34fa60b26e99817556aab623726a9446d0819308b909d80e746c9d4c4d`**

---

## Stage 5: `FX2TFWP5` Container Export (`train/export_np2.py`)

Both `train_qat.py` and `polish_frozen_q.py` automatically invoke the full 4-step export chain:
1. `training/tf/3_train/export/export_v3_ar.py` → raw `FX2TFW01` tensor dump (with exact CUDA libdevice RoPE tables on CPU exports)
2. `training/tf/3_train/export/export4/export.sh` → BF16 rounding, dead-neuron pruning, collapsed-row zeroing (`v4.c4`)
3. `training/tf/3_train/export/export4/convert_container_v5.py` → `FX2TFWC5` (`v5.c5`, `3,316,327 B`)
4. `train/export_np2.py` → `FX2TFWP5` (`weights.np2.c5`, `3,292,874 B`, bounded Lehmer carry + bit-exact round-trip verification)

> **Why `export_v3_ar.py` requires no `--u8` flag:** The `FX2TFWP5` weight container stores only quantized weights and BF16 activation scale scalars — not the integer clamp ceiling. In Stage 4b, `polish_frozen_q.py --u8-mlp-down --u8-halve-init-scale` halves `mlp.down.quantize_activation.scale` and trains against `[0..254]`. `export_v3_ar.py` exports those halved BF16 activation scales verbatim into the container, and the C++ inference engine (`src/tf1/opt/qmat_dense.cpp` + `qmat_sparse.cpp`) clamps `ReLU^2` activations to `254.0f` and multiplies unsigned `[0..254]` activations against signed 4-bit weight nibbles via `_mm256_maddubs_epi16(av, t)`.

After exporting a new container, update the FNV-1a 64-bit fingerprint in `src/transformer.h`, `src/tf1/weights_io.h`, and `src/tf1/weights_io_compressed.cpp`, copy the file to `weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`, and run `./build.sh`.

---

## Training & Rate-Distortion Curves

![Training and Rate-Distortion Curves](docs/curves/training_curves.png)

Complete per-epoch numerical logs for every stage are included as clean CSVs:
- **Stage 1 (100M Mega-Teacher, 24 epochs):** [`docs/curves/mega_teacher_epochs.csv`](docs/curves/mega_teacher_epochs.csv)
- **Stage 3 (16-layer Rate-Distortion QAT + Causal KD, 20 epochs):** [`docs/curves/qat_rd_epochs.csv`](docs/curves/qat_rd_epochs.csv)
- **Stage 4 (Brainfreeze Polish: S8 vs `FX2_ACT_U8`, 4 epochs each):** [`docs/curves/frozen_q_polish.csv`](docs/curves/frozen_q_polish.csv)

---

## What Actually Mattered (Ablation & Compute Summary)

| Stage / Change | Approximate GPU Budget | Measured Effect |
|---|---:|---|
| **Mega-Teacher (`100m`, 24 ep)** + Top-32 cache | ~6.4 h on 3x/4x 80 GB GPUs (+7 min cache dump) | Reaches `0.9722 bpt` (`99.54%` mass in top-32); provides dark-knowledge targets for compact QAT |
| **Rate-Distortion QAT (`lam=5.8e-9`, `step_rate=1`, `wd_scales=0.0`, 20 ep)** | ~2.9 h on 8x 80 GB GPUs | Shrinks `FX2TFWP5` container by **`-451,979 B`** vs `cmix-neif-2.0` (`3,744,629 B -> 3,292,650 B`) — worth **`-904 kB`** in `S` since weights count twice (`comp9` + `archive9`) |
| **Brainfreeze BF16-scale + continuous polish (4 ep S8)** | ~0.7 h on 4x 80 GB GPUs | Recovers **`-0.00210 bpt`** on strict FP32 panel (`train_bpt 1.410885 -> 1.408781`) at **+208 B** container cost |
| **`FX2_ACT_U8` (`[0..254]` `ReLU^2` `mlp.down`, 4 ep Brainfreeze polish)** | ~0.9 h on 4x 80 GB GPUs | Further improves to **`1.407685 bpt`** full 487M corpus (`train_bpt -> 1.407885`) at **+16 B** container cost and **0** extra AVX2 instructions |

---

## Checkpoints & Intermediate Snapshots Manifest

To support full community reproducibility without re-running the 24-epoch teacher or 20-epoch QAT stages, all checkpoints and intermediate snapshots are hosted at [`huggingface.co/rileyleff/cmix-neif-brainfreeze`](https://huggingface.co/rileyleff/cmix-neif-brainfreeze):

| Artifact | Stage / Description | Format / Size | Verification Hash | Download |
|---|---|---|---|---|
| `mega_teacher_100m_e24.pt` | Stage 1 Final — Epoch 24 BF16 100M Mega-Teacher (`0.972218 bpt` full corpus) | PyTorch (`384 MB`) | SHA-256 `9c9a468f25ec6494530c0c7cbcfb267a48979c4fa00f45ebc205ee2617e84327` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/checkpoints/mega_teacher_100m_e24.pt) |
| `mega_teacher_100m_e08.pt` | Intermediate Mega-Teacher snapshot (Epoch 8) | PyTorch (`384 MB`) | SHA-256 `fa4d1913a709cf4d42aea93bf53e9ca3e0f1b9ed3bd1ce3582946991428db6d6` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/checkpoints/mega_teacher_100m_e08.pt) |
| `mega_teacher_100m_e16.pt` | Intermediate Mega-Teacher snapshot (Epoch 16) | PyTorch (`384 MB`) | SHA-256 `5c0d7d12b239b899ecf6c60ceb1f5f2e8ced5f49001997164a3f7414964b03bf` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/checkpoints/mega_teacher_100m_e16.pt) |
| `qat_lam58_e20.tch` + `qat_lam58_e20_qrow.npz` | Stage 3 QAT endpoint (`lam=5.8e-9`, 20 ep, `train_bpt=1.410885`) | PyTorch (`36 MB`) + NPZ (`204 KB`) | SHA-256 `3d853133...` / `fc7e89a6...` (`FX2TFWP5` FNV-1a `0x6ab64e626cafcf38`) | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |
| `polish_s8_ep{1..4}.tch` | Stage 4a Signed-8-bit (S8) Brainfreeze polish trajectory (`ep4 train_bpt=1.408781`) | PyTorch (`36 MB` each) | `ep4` SHA-256 `c807300de18ed53cff23db58b3bda34a533dc25a30a3bae32a621348e73a5ffb` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |
| `polish_u8_ep{1..4}.tch` | Stage 4b `FX2_ACT_U8` (`[0..254]`) Brainfreeze polish trajectory | PyTorch (`36 MB` each) | `ep4` SHA-256 `1425da7a20e88973fa6600a59af99db3962d09d0302fdac15e10d0032b715168` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |
| `brainfreeze_final_u8_ep{1..4}.tch` | Final continued QAT + Brainfreeze U8 polish trajectory (`1.407217 bpt` full corpus) | PyTorch (`36 MB` each) | `ep4` SHA-256 `e1b80262770e57c7fbf37760a00fa2b7b0c946b20fbdeda5e99b3f18e562e87d` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |
| `weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5` | Final packed `BFSGA002` container (`1.407217 bpt` full corpus, included directly in this repo) | `BFSGA002` (`3,223,848 B`) | SHA-256 `06e64067bbbf113f0c4b547074ed54b9373f228bb62f6a73b603cbeac83a5508`, FNV-1a `0xd9a7e2cfa83ce2c0` | [HF](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5) |

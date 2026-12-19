# cmix-neif-brainfreeze

Hi, I'm Riley. This is the code behind my submission to the Hutter Prize. I've been working on this (alongside numerous AI agents) for the last several months, and finally got far enough ahead of the leader to punch in a submission of my own. This whole process has been a ton of fun and I've learned so much.

> **Update (12/18/26):** Officially **PASSED** Hutter Prize technical judging (`S = 92,377,889 B`, `52:02:11` decompress / `52:12:07` compress vs `54:33:34` allowance, `9.69 GiB` formal peak RSS, byte-exact `enwik9`) — see the [Hutter Prize thread](https://groups.google.com/g/Hutter-Prize/c/cgyR49zT6sk).

| Metric | `cmix-neif-2.0` | **`cmix-neif-brainfreeze`** | Delta |
|---|---:|---:|---:|
| **Hutter Score (`S`)** | `93,388,956 B` | **`92,377,889 B`** | **`-1,011,067 B` (`-1.08%`)** |
| Self-extracting `archive9` | `89,346,392 B` | **`88,866,386 B`** | `-480,006 B` |
| Compressor `comp9` | `4,042,564 B` | **`3,511,503 B`** | `-531,061 B` |
| Packed neural weights (`BFSGA002`) | `3,744,629 B` | **`3,223,848 B`** | `-520,781 B` (`-1.04 MB` in `S`) |
| Compress / Decompress (`c2d`, 1 core) | `49.18 h` / `49.30 h` | **`51.84 h`** / **`52.28 h`** | limit `54.18 h` (`GB5=1292`) |
| Peak RAM / Temp Disk | `9.77 GiB` / `~13 GB` | **`9.69 GiB`** / **`12.48 GB`** (`8.06 GB` decomp) | limit `10 GiB` / `100 GB` |

## About The Hutter Prize

For any newcomers, the aim of the Hutter Prize is to build a model that compresses 1 GB of Wikipedia text (a dataset called `enwik9`) as small as possible and decompresses it back to the original 1 GB file losslessly. The size of your model counts against your score: including pre-trained neural weights actually counts *double* against your score if they appear in both the compressor and decompressor.

To qualify, your model has to run within a fairly narrow compute envelope: 1 CPU core, 10 GiB RAM, 100 GB storage, and a time limit based on the CPU's performance. No GPU at runtime. I quite like this aspect of the prize because it incentivizes algorithmic developments rather than levering up on GPU muscle, which is also cool but gets plenty of attention elsewhere.

Compression is a prediction problem, and prediction is an intelligence problem. The amount of information a model needs to store (e.g. the compressed size) to *predict* the full dataset depends on how much it knows about the world and how good it is at leveraging its resources: intelligence! For example, consider a text string that ends with `...away from him.`. If the model knows a little bit about the structure of English text, the next character will probably be a space after the period, and it won't need to store much information to remember it and decompress it later. Consider other strings like `"The capital of California is"` or `"The completely randomly-generated secret code was"`: for a compression model, what exactly is worth learning, what's worth storing, and how much does it cost to do so? You can think about a Hutter Prize compressor's job as finding the shortest possible description of both the dataset and the compressor, together.

Why not just use a frontier AI model? Those are excellent text predictors, far better than the tiny `brainfreeze` model here, but they have enormous amounts (maybe trillions?) of parameters, and storing them would likely require far more bytes than `enwik9` itself. The Hutter Prize's scoring system penalizes these giant models.

Earlier approaches to the Hutter Prize leveraged arsenals of "classical" models, handcrafted models that provide useful context for every prediction, and a system to mix information together across them. When I first started working on the Hutter Prize, I tried fiddling with the context models by hand, and saw all of my little context improvements swallowed by the (already carefully-tuned) mixer that didn't need them.

More recently, Vladimir Ivanov (`fx2-cmix-transformer`, July 2026) successfully added a small pre-trained transformer to the Hutter Prize, the same model family underneath frontier LLMs, on top of the classical models and the mixer, improving compression from 109.7 MB (`cmix-lex`) down to 100.4 MB (the largest single improvement in the prize's history, since pushed to 93.4 MB by `cmix-neif-2.0` and others). Even though the double-counted model weights are expensive, they pay for themselves by improving compression. This has opened a new meta-challenge within the Hutter Prize of compressing the compressor itself: if you can shrink the model's file size without harming the model's predictions (or while offsetting them with other algorithmic improvements) you can further shrink the Hutter Prize score.

I'm excited about the potential for this contest to surface new architectures and approaches to learning, and I intend to keep trying new tactics and learning more about compression as I go. I'm a biologist by trade but I like thinking about my research problems in information-theoretic terms, and this work has been a great way to challenge my understanding. It's beautiful how empirical of a science this can be.

## How Brainfreeze Works

The premise of brainfreeze is to make the model weights smaller while keeping roughly the same predictive power as its predecessor, [`cmix-neif-2.0`](https://github.com/marwoelk/cmix-neif-2.0) (commit `35d1957`).

### Part 1: Shrinking the Weights & Binary (`-531.1 kB/copy` = `-1.06 MB` in `S`)

#### 1. 100M-Parameter Mega-Teacher & Causal-Gated Distillation

I trained a larger teacher model to help the smaller brainfreeze model learn.

I altered the weight of the teacher based on how challenging the next token is to predict, using one of the classical models (PPMd) to measure difficulty. My rationale is that this helps the small model focus its capacity on hard tokens. 

The teacher is available below if you'd like to work with it!

| Field | Value |
|---|---|
| Architecture | 24-layer BF16 transformer (`d=512`, `d_mlp=3072`, `100.4M` params) |
| Training | 24 epochs (`~6.4 h` on 4x 80 GB GPUs), `FastMuon` WD `0.10 -> 0.03` |
| Metrics | `0.9722 bpt` full corpus, `1.0238 bits` entropy, `99.54%` mass in top-32 cache |
| KD Schedule | Causal PPMd gate (`1.0x` / `0.6x` / `0.2x` at `p_max` `0.90` / `0.99`), `alpha: 0.30 -> 0.0` by ep 12, then 8 pure-CE epochs |
| Code & Artifacts | [`train/train_teacher.py`](train/train_teacher.py), [`train/teacher_model.py`](train/teacher_model.py), [`train/dump_teacher_cache.py`](train/dump_teacher_cache.py), [`train/kd_utils.py`](train/kd_utils.py), [HF Checkpoint (`384 MB`)](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/checkpoints/mega_teacher_100m_e24.pt) |

#### 2. Rate-Distortion QAT with Step-Rate Scale Gradients

Naively you might want to train a model to just predict the text. Here, I continued training the 4-bit quantized `cmix-neif-2.0` transformer *with an added rate penalty* that encourages the model to learn lower-entropy (and thus more easily packable) representations. The idea is that I'm tilting the training signal closer towards the Hutter Prize scoring system, which includes both the text compression capability and the packed model size.

`cmix-neif-2.0` and `beehive` already used a size penalty, but here we've fed it directly into the per-row quantization scales, with the idea of collapsing more weights to zero, where they're easy to store.

| Field | Value |
|---|---|
| Target Model | 16-layer `d=192`, `d_mlp=1024` (`9.33M` params, `155` quantized matrices) |
| Rate Penalty | Pooled soft-histogram Shannon entropy (`lam = 5.8e-9`, `tau = 0.25`, `step_rate = 1`, `wd_scales = 0.0`) |
| Key Change | Exact step-rate gradient `d(rate)/ds` fed directly into per-row BF16 scales |
| Measured Effect | `25.98%` zeros, `2.812 bpw`; shrank `FX2TFWP5` container `3,744,629 B -> 3,292,650 B` (`-452.0 kB/copy`) in 20 epochs (`~2.9 h`, 8x 80 GB GPUs) |
| Code & Artifacts | [`train/train_qat.py`](train/train_qat.py), [`docs/curves/qat_rd_epochs.csv`](docs/curves/qat_rd_epochs.csv), [`docs/curves/training_curves.png`](docs/curves/training_curves.png), [HF Checkpoints](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |

```python
d = (w / s.abs())[:, None] - centers[None, :]
a = ((-d * d) / tau).softmax(dim=-1)
probs = a.sum(dim=0) / n
rate_bits = -(a.sum(dim=0) * probs.log2()).sum()
```

#### 3. Two-Pass `BFSGA002` Lossless Weight Codec

`cmix-neif-2.0` already packed weights pretty small. Here, we improve further by splitting the weights into two information streams: one for magnitudes, one for signedness (+/-). For the sign stream, an extremely tiny 7-parameter online predictor sees correlations between columns and paired partner matrices.

Predicting the signs buys back a few tens of kB.

| Field | Value |
|---|---|
| Mechanism | 2-stream range coder separating magnitudes (`|q|`) and `+/-` signs on top of `cmix-neif-2.0`'s Lehmer bits-back (`K = 20,349 B`) |
| Sign Predictor | 7-weight linear model (`beta[0..6]`) using running column Gram matrix (`X^T X`) + peer matrices (`mlp.down`/`mlp.up^T`, `key`/`query`, `value`/`key`) |
| Final Container | **`3,223,848 B`** (`-520,781 B/copy` = `-1,041.6 kB` in `S` vs `cmix-neif-2.0`; FNV-1a `0xd9a7e2cfa83ce2c0`) |
| Code & Artifacts | [`src/tf1/weights_io_compressed.cpp`](src/tf1/weights_io_compressed.cpp), [`train/export_np2.py`](train/export_np2.py), [`train/repack_bfsga002.py`](train/repack_bfsga002.py), [`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`](weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5), [HF Weights](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/resolve/main/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5) |

#### 4. Self-Extracting x86-CM Packer & Compact Build Flags

`cmix-neif` has a custom packer for its own machine code. I built on this by giving the packer some extra context about the compiled machine code. I also tweaked the build flags for leaner compiler output: I removed dead NOP alignment padding and compiled some less performance-sensitive files for size rather than speed.

| Field | Value |
|---|---|
| Packer Upgrades | Jump-target flags & distance contexts, function/region contexts, big-endian 32-bit field transforms, adaptive mixer LR decay |
| Build Flags | `-falign-functions=1 -falign-loops=1`, `-Wl,-mllvm,-align-loops=1`, `-Os` on non-kernel C++ units |
| Measured Effect | Extra **`-10.3 kB/copy`** (`-20.6 kB` in `S`) beyond weight savings; final `comp9 = 3,511,503 B` (`-531.1 kB/copy` total) |
| Code & Artifacts | [`tools_src/packer/x86t.h`](tools_src/packer/x86t.h), [`tools_src/packer/boot_models.h`](tools_src/packer/boot_models.h), [`tools_src/packer/cm_core.h`](tools_src/packer/cm_core.h), [`makefile`](makefile) |

---

### Part 2: Offsetting Shrinkage, Online Memory & Speed

#### 5. Unsigned 8-Bit `ReLU^2` Activation Quantization (`FX2_ACT_U8`)

`cmix-neif-2.0` quantized its `ReLU^2` outputs as signed 8-bit integers, but squared numbers can’t be negative, so I switched to unsigned, doubling their precision.

This has a cool interaction with AVX2 hardware, where the relevant instruction already multiplies an unsigned byte by a signed one, so this costs zero extra CPU instructions and only +16 bytes in the container.

| Field | Value |
|---|---|
| Change | Quantized all 16 `mlp.down` `ReLU^2` inputs as unsigned `[0..254]` instead of signed `[0..127]` |
| Kernel | Operand-swapped `_mm256_maddubs_epi16` (`0` extra AVX2 instructions, `+16 B` container delta) |
| Measured Effect | Doubled `mlp.down` activation precision; final full-487M corpus loss **`1.407217 bpt`** |
| Code & Artifacts | [`src/tf1/opt/qmat_dense.cpp`](src/tf1/opt/qmat_dense.cpp), [`src/tf1/opt/qmat_sparse.cpp`](src/tf1/opt/qmat_sparse.cpp), [`train/polish_frozen_q.py`](train/polish_frozen_q.py) |

#### 6. Brainfreeze Polish

After the additional training with the weight penalty and teacher, I froze the weights in place (hence "brainfreeze") and fine-tuned the scales and norms without the teacher (or weight penalty). This bought back a bit of accuracy without adding any size.

| Field | Value |
|---|---|
| Frozen | All `9.23M` quantized integer weight codes `q` (locks compressed weight size) |
| Tuned | Only `~39k` per-row BF16 weight scales + `~44k` activation scales/norms under pure cross-entropy (`lam = 0`, `wd = 0`) |
| Measured Effect | Recovered **`-0.00210 bpt`** on strict FP32 panel (`train_bpt 1.410885 -> 1.408781 -> 1.407885`, 4 ep S8 + 4 ep U8, `~0.7-0.9 h` each on 4x 80 GB GPUs) at `~0 B` extra size |
| Code & Artifacts | [`train/polish_frozen_q.py`](train/polish_frozen_q.py), [`docs/curves/frozen_q_polish.csv`](docs/curves/frozen_q_polish.csv), [HF Checkpoints](https://huggingface.co/rileyleff/cmix-neif-brainfreeze/tree/main/checkpoints) |

#### 7. Redirect-to-Article Reset (`OnFirstArticle`)

The preprocessing pipeline puts a bunch of `#REDIRECT [[Article]]` stubs at the start of the data (71,148 of 'em). The online-learner models get a bit polluted by this, so right after the `#REDIRECT` junk ends, I roll the fast weights, semantic caches, and saturated mixer tables/learning rates back to a clean state. ¯\\\_(ツ)\_/¯

| Field | Value |
|---|---|
| Trigger | First real encyclopedia article (`Seite() >= 71148`), immediately after the `71,148` `#REDIRECT` stubs |
| Reset Scope | Semantic cache means & LSH buckets (`SemKeyReset`), transformer fast weights (`fw_reset`), saturated `mixer_0_` tables (`>= 8000` rows via `Mixer::Rekey` + `MetalrSteps0`) |
| Code & Artifacts | [`src/runner.cpp`](src/runner.cpp), [`src/predictor.cpp`](src/predictor.cpp), [`src/mixer/mixer.cpp`](src/mixer/mixer.cpp), [`src/tf1/opt/model_opt.cpp`](src/tf1/opt/model_opt.cpp) |

#### 8. Dual Semantic Cache (`sem2`) & Online Memory Expansion

`cmix-neif-2.0` had one semantic cache (looks up similar earlier states when the model is uncertain about something). I added a second semantic cache at a different network depth, and also let the mixer see the agreement/disagreement between the two caches.

This likely only improves by a few kB and I don't have a clean measurement that separates it perfectly from the others, but I had spare RAM under the 10 GiB limit, so I might as well use it, you know.

| Field | Value |
|---|---|
| New Cache (`sem2`) | `2^24` (`16.8M`) entries keyed on layer-12 residual states (`kFlip2=1`, `kPre2=48`) alongside `sem1` (`2^24`) + cross-cache feature (`cross_rx`) |
| Memory & Context Limits | Shared stream history ring widened to `64 MiB` (`kWhLog=26`), `mixer_0_[0]` cap to `65,536`, `tf1_z3` link prefix (`budget=512`, `max_mentions=16`) |
| PPMd Pool | Dynamic page pool ceiling raised `4096 -> 4480 MiB` under `10,420,000 KiB` RSS clamp (`~9.69 GiB` live peak RSS) |
| Code & Artifacts | [`src/semantic_cache.h`](src/semantic_cache.h), [`src/predictor.cpp`](src/predictor.cpp), [`src/models/ppmd_page.cpp`](src/models/ppmd_page.cpp), [`src/tf1/tf1_z3.h`](src/tf1/tf1_z3.h) |

#### 9. Fast-Weight Prior Gradient, Stateful `BITLSTM` Refit & Adaptive SSE Gate

I retrained BITLSTM to suit the altered model weights. 

I also updated the blend for the tiny calibration table at the end (SSE): it was previously hard-coded at 40%, now a small online learner decides how to blend it in.

Finally, I made a couple changes to the transformer's fast weights: a better connection to PPMd's guess and a smaller step size.

| Field | Value |
|---|---|
| Fast Weights | Added exact prior-logit gate derivative (`BankFwPriorAdd`) + `0.5x` step-size scaling (`kap`) in `fw_update` |
| `BITLSTM` Refit | Retrained `24,579` BF16 bit-head weights on the updated stream with recurrent `(h, c)` state carry across windows (`-136.1 B/MB` on native 26M probe) + clean `*bitl_zone_ == 3u` gating |
| SSE Blend | Replaced fixed `0.4` SSE blend with an adaptive 8-slot per-bit-position gate (`SseGate` / `SseLearn`) |
| Code & Artifacts | [`src/tf1/opt/bank_fw_prior.h`](src/tf1/opt/bank_fw_prior.h), [`src/bit_head.cpp`](src/bit_head.cpp), [`src/bit_head_weights.h`](src/bit_head_weights.h), [`src/final_mix.cpp`](src/final_mix.cpp) |

#### 10. Pruning Low-ROI Classical `cmix` / DSM Models

The transformer and the classical models have overlapping knowledge. Pruning some of the classical models frees up more compute resources under the Hutter Prize limits.

| Field | Value |
|---|---|
| Removed in `fxcmv1` | All 5 `dcsm` dynamic context state map banks (`dcsm`, `dcsm0`, `dcsm1`, `dcsm2`, `dcsmN`, 19 lookups/bit) |
| Removed in `Predictor` | 6 legacy `cmix` model families (`bracket_model_`, `direct_models_`, `indirect_ns_models_`, `indirect_r_models_`, `grammar_match_`, `hashes_ind1`), keeping exact mixer slot ABI & match selectors (`StateOnlyPerceive`) |
| Trade-off | Traded `~20-30 kB` coded bits to reclaim **`~1.5-2.5 hours`** of 1-core CPU time + RAM reinvested into `sem2` and PPMd |
| Code & Artifacts | [`src/models/fxcmv1.cpp`](src/models/fxcmv1.cpp), [`src/predictor.cpp`](src/predictor.cpp), [`src/context-manager.cpp`](src/context-manager.cpp), [`src/models/match.cpp`](src/models/match.cpp) |

#### 11. Bit-Exact Zen-3 AVX2 Speedups & I/O Hinting

A handful of pure engineering speedups used to afford some of the changes above. My favorites of the bunch are skipping blocks with attention scores that are guaranteed to round to zero, and a simple Linux syscall (`POSIX_FADV_RANDOM`) that tells the OS to stop trying to read ahead on PPMd's random disk lookups.

| Field | Value |
|---|---|
| Attention | Fused `exp_quant_pairs` (`-9.80f` zero-skip) + sparse PV accumulation (`<= 75%` active pairs) |
| Fast Weights | `O(nnz)` pending expiry ring + AVX2-vectorized `fw_update` (`_mm256_mul/sqrt/div_ps`) + `fw_apply` prefetch + removed redundant `head_softcap_softmax` |
| Semantic Cache & I/O | Deduplicated `SemByteStart`, partial top-k selection, 0-ULP `sqrt` LUT (`8193` entries), hugepage key rings, `POSIX_FADV_RANDOM` on PPMd paging file |
| Impact | `100%` bit-exact; verified 1-core `enwik9` compress **`51.84 h`** (`+2.34 h` margin) / cold-cache decompress **`52.28 h`** (`+1.90 h` margin) under `54.18 h` limit |
| Code & Artifacts | [`src/tf1/opt/attn.cpp`](src/tf1/opt/attn.cpp), [`src/tf1/opt/model_opt.cpp`](src/tf1/opt/model_opt.cpp), [`src/semantic_cache.h`](src/semantic_cache.h), [`src/models/ppmd_page.cpp`](src/models/ppmd_page.cpp), [`makefile`](makefile) |

In the interest of being a good Hutter Prize citizen, I'm sharing the full training scripts ([`TRAINING.md`](TRAINING.md), [`train/`](train/)), intermediate checkpoints (including the 100M teacher, see [checkpoint manifest](TRAINING.md#checkpoints--intermediate-snapshots-manifest)), training curves ([`docs/curves/`](docs/curves/)), and AVX2 kernels ([`src/tf1/opt/`](src/tf1/opt/)). If there's something you need to reproduce this work or build on it and you don't see it in the repo, please file an issue and let me know!

Thanks Big Dawgs,  
Riley

---

## Verified Results

| Quantity | `cmix-neif-2.0` | `cmix-neif-brainfreeze` |
|---|---:|---:|
| `comp9` (self-contained compressor) | 4,042,564 B | **3,511,503 B** |
| Transformer weights container (`BFSGA002`) | 3,744,629 B | **3,223,848 B** |
| `comp9.args` | 0 B | **0 B** |
| `archive9` (self-extracting archive) | 89,346,392 B | **88,866,386 B** |
| **Total `S = comp9 + archive9 + comp9.args`** | **93,388,956 B** | **92,377,889 B** |
| Margin vs `cmix-neif-2.0` (`(L - S) / L`) | n/a | **1.08%** (`-1,011,067 B`) |
| Test machine & Geekbench 5 (1-core) | AMD EPYC 7B13 (`c2d-highcpu-8`, 1 core) | AMD EPYC 7B13 (`c2d-highcpu-8`, 1 core, GB5 = **1292**, limit `54.18 h`) |
| Compression wall time (`c2d-highcpu-8`, 1 core) | 49.18 h | **51.84 h** (`186,607 s`) |
| Decompression wall time (`c2d-highcpu-8`, 1 core, cold cache) | 49.30 h | **52.28 h** (`188,202 s`, HPJA `PASS`, bit-exact) |
| Peak process-tree RSS | 9.77 GiB | **9.69 GiB** (`10,162,092 KiB` comp / `10,160,988 KiB` decomp) |
| Peak temporary disk (HDD) | ~13 GB | **12.48 GB** (`12,475,310,080 B` comp / `8.06 GB` decomp) |
| `sha256(comp9)` | `976bf2d3...` | `8f131584ada52e09e65375004ac5f8b14ffc25232ece9054e61ab8ffef2e1131` |
| `sha256(archive9)` | `88dd7087...` | `93074c96f6515808d5fc5785f39c6276449576ebff34fe558a6af0b604d823d0` |
| `sha256(enwik9_uncompressed)` | `159b8535...` | `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc` (bit-exact `enwik9`) |
| `sha256(comp9.tar.gz)` (HPJA source package) | n/a | `ca3bf0b9ba2ea4dce0fb997690e6cfc2cc4b4880e9f51cde8004cdb00424300a` |

---

## Building & Running (Ubuntu 24.04 x86_64)

This repository follows the standard Hutter Prize Judging Assistant (`HPJA`) layout:

```bash
# 1. Install build dependencies (clang-18, lld-18, gcc, etc.)
./install.sh

# 2. Build self-contained `comp9` executable (with embedded weights & x86-CM packer)
./build.sh

# 3. Compress ./enwik9 -> ./archive9 (bare argc == 1 invocation, 0-byte comp9.args)
./comp9

# 4. Decompress in an archive-only directory: ./archive9 -> ./enwik9_uncompressed
./archive9
cmp -s enwik9 enwik9_uncompressed
```

All C++ sources, build scripts, BITLSTM records, and the embedded transformer weights container in this repository are bit-identical to the submitted HPJA `comp9.tar.gz` source package (`sha256: ca3bf0b9ba2ea4dce0fb997690e6cfc2cc4b4880e9f51cde8004cdb00424300a`).

---

## Open-Source Training Pipeline & Checkpoints

All scripts needed to reproduce the Mega-Teacher, Top-32 logit cache, static 16-layer transformer rate-distortion QAT, `FX2_ACT_U8` Brainfreeze polish, and weight container export are provided in [`train/`](train/) and documented in [`TRAINING.md`](TRAINING.md).

A technical summary of all C++, packer, and build changes on top of `cmix-neif-2.0` is in [`CHANGES.md`](CHANGES.md).

---

## Attribution & License

`cmix-neif-brainfreeze` is released under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)).

This project stands directly on the work of the Hutter Prize and open-source compression community, including:
- **Byron Knoll** (`cmix`)
- **Kaido Orav** (`fx2-cmix`)
- **Ibrahim Marcouch** (`cmix-lex`)
- **Vladimir Ivanov** (`fx2-cmix-transformer`)
- **Vladimir Malinovskii** (`cmix-neif-beehive`)
- **Ryan Landay** (`ex-girlfriend 1.0`)
- **Marcus Wölk** (`cmix-neif-1.0` and `cmix-neif-2.0`, commit `35d1957`, the direct fork base of this repository)

Also, thank you to the Research Computing staff at my university for lending me some A100 time for the model retraining!

---

**Update (12/17/26):** Forgot to include the `BFSGA002` weight encoder in the initial release — added it at [`train/repack_bfsga002.py`](train/repack_bfsga002.py) in commit [`96b7300`](https://github.com/RileyLeff/cmix-neif-brainfreeze/commit/96b7300cc5e67e54c4f523b0329ca750e5a502b9) (h/t Aryan Shrivastava for the request!).

**Update (12/18/26):** Official Hutter Prize technical judging verdict: **PASS** (`S = 92,377,889 B`, `52:02:11` decompress / `52:12:07` compress vs `54:33:34` allowance, `9.69 GiB` peak RSS, bit-exact `enwik9`; [Hutter Prize Google Group thread](https://groups.google.com/g/Hutter-Prize/c/cgyR49zT6sk)).

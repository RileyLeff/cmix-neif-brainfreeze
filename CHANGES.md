# Changes against `cmix-neif-2.0` (`35d1957`)

**Modified:** December 2026.

This file is the modification notice required by section 5a of the GNU General
Public License v3.0 for `cmix-neif-brainfreeze`, forked from `cmix-neif-2.0`
(<https://github.com/marwoelk/cmix-neif-2.0>, commit `35d1957`). The upstream
`cmix-neif-2.0` changelog is preserved below.

## 1. Online Memory, Dual Semantic Cache, Fast-Weight Prior Gradient & Pruning

* **Dual Semantic Cache (`src/semantic_cache.h`, `src/predictor.{h,cpp}`, `src/tf1/opt/model_opt.{h,cpp}`, `src/tf1/tf1_engine.{h,cpp}`):**
  Added a second semantic cache (`sem2`) keyed on transformer layer-12 residual
  states (`LastKey12()`, `kNLog2=24`, `kFlip2=1`, `kPre2=48`) alongside `sem1`
  (layer-2, `kNLog=24`, `kFlip=3`, `kPre=128`), sharing a widened 64 MiB stream
  history ring (`kWhLog=26`), with cross-cache log-odds feature (`cross_rx`)
  and deduplicated `sem_cur_` dispatch. Wired `sem2` into layer-0, stage-1, and
  end-stage correction/learning.
* **Exact Fast-Weight Prior-Gate Gradient (`src/tf1/opt/bank_fw_prior.h`, `src/tf1/opt/glue.{h,cpp}`, `src/tf1/opt/model_opt.cpp`):**
  Added the exact prior-logit gate derivative (`BankFwPriorAdd`) to the online
  fast-weight backward pass (`fw_update`) and scaled the fast-weight step size
  (`kap`) by `0.5x`.
* **BITLSTM Refit, State Carry & Adaptive SSE Gate (`src/bit_head.{h,cpp}`, `src/bit_head_weights.h`, `training/bitl/record/*.nblb`, `src/coder/{encoder,decoder}.cpp`, `src/final_mix.{h,cpp}`, `src/predictor.cpp`):**
  Refitted stateful BITLSTM weights on the updated stream, carried BITLSTM
  recurrent state `(h, c)` across windows (resetting only on slot switches),
  gated the meta-off indicator cleanly on `*bitl_zone_ == 3u`, indexed hidden
  projection refreshes by an explicit byte boundary epoch (`OnByteBoundary()`),
  and replaced the fixed `0.4` SSE blend with an adaptive 8-slot per-bitpos
  gate (`SseGate` / `SseLearn`).
* **Mixer, Link-Context & Memory Allocation (`src/mixer/mixer.{h,cpp}`, `src/tf1/tf1_z3.h`, `src/models/ppmd_page.{h,cpp}`):**
  Lifted `mixer_0_[0]` context limit to `65,536`, widened `tf1_z3` link-context
  prefix (`budget=512`, `max_mentions=16`), lifted the PPMd dynamic page pool
  ceiling from `4096 MiB` to `4480 MiB`, set the RSS clamp `DYN_KLEMME_KIB` to
  `10,420,000 KiB` (safely below the 10 GiB cap), and added
  `posix_fadvise(..., POSIX_FADV_RANDOM)` on the PPMd backing file.
* **Legacy Model & DSM Pruning (`src/predictor.cpp`, `src/context-manager.cpp`, `src/models/match.{h,cpp}`, `src/models/fxcmv1.cpp`):**
  Pruned unused legacy `cmix` models (`bracket_model_`, `direct_models_`,
  `indirect_ns_models_`, `indirect_r_models_`, `grammar_match_`, `hashes_ind1`,
  and `fxcmv1` `dcsm*`) while preserving exact mixer ABI slot indices and
  maintaining match-length context selectors via `Match::StateOnlyPerceive()`.

## 2. Redirect-to-Article Boundary Reset (`OnFirstArticle`)

* **`src/runner.cpp`, `src/predictor.{h,cpp}`, `src/mixer/mixer.{h,cpp}`, `src/tf1/tf1_engine.{h,cpp}`, `src/tf1/opt/model_opt.{h,cpp}`:**
  At the first article after the redirect block (`author_block::aut.Seite() >= 71148`),
  `Predictor::OnFirstArticle()` clears redirect-era semantic cache means and LSH
  buckets (`SemKeyReset()`), resets transformer fast-weight state (`fw_reset()`),
  and recycles saturated `mixer_0_` tables (`>= 8000` rows) via a reusable
  `Mixer::Rekey()` pool and `Mixer::MetalrSteps0()`.

## 3. Bit-Exact AVX2 Inference Speed Stack

* **Attention (`src/tf1/opt/attn.cpp`):** Added fused `exp_quant_pairs<FIXED>`
  skipping 8-lane groups strictly below `-9.80f` (exact for `EQ_BITS=13`) and
  active-pair sparse value aggregation (`pv_int_pairs3_sparse`) when `<= 75%` of
  pairs are non-zero.
* **Fast Weights (`src/tf1/opt/model_opt.cpp`, `src/tf1/opt/glue.{h,cpp}`):**
  Replaced full `FWK x DMLP` expiry scans with an `O(nnz)` pending-update ring
  (`fw_ring_bj` / `fw_ring_n`), vectorized `fw_update` variance decay, `sqrt`,
  and reciprocal scaling with AVX2 (`_mm256_mul_ps`, `_mm256_sqrt_ps`,
  `_mm256_div_ps`), added column prefetching in `fw_apply`, and removed the
  redundant `head_softcap_softmax` call in `fw_head` by returning `out_softcap`
  from `head_plm_softcap_softmax`.
* **Semantic Cache (`src/predictor.{h,cpp}`, `src/semantic_cache.h`):**
  Deduplicated the `SemByteStart` probability scan across `sem1` and `sem2`,
  replaced full insertion sort with exact partial selection of `kFlip`/`kFlip2`
  indices, added a 0-ULP `sqrt` lookup table (`g_sem_sqrt_lut[8193]`), cached
  follower weights (`fw_exp`), and registered both semantic key rings with the
  hugepage allocator.
* **Build (`makefile`):** Compiled `tf1_engine.cpp` and `model.cpp` at `-Os`
  while keeping hot `src/tf1/opt/*.cpp` kernels at `-O3`.

## 4. Self-Extracting x86-CM Packer & Compact Build Flags

* **`tools_src/packer/` (`boot_models.h`, `build_packer.sh`, `cm_core.h`, `cm_params.h`, `x86t.h`):**
  Extended the x86-CM packer with jump-target flags and distance contexts,
  function/region contexts, big-endian 32-bit field transforms, adaptive mixer
  learning-rate decay, tuned context mask, and removal of
  `-fno-expensive-optimizations` in stage-2 compilation.
* **`makefile`:** Added `-falign-functions=1 -falign-loops=1`,
  `-Wl,-mllvm,-align-loops=1`, and `-Os` on non-TF1 units, reducing the final
  `comp9` binary to `3,511,503 B`.

## 5. Unsigned 8-Bit `ReLU^2` Quantization (`FX2_ACT_U8`), Retrained Weights & `BFSGA002` Weight Codec

* **`src/tf1/opt/qmat_dense.cpp`, `src/tf1/opt/qmat_sparse.cpp`:**
  Quantized non-negative `ReLU^2` `mlp.down` activations to unsigned `[0..254]`
  and swapped `_mm256_maddubs_epi16` operands (`av` unsigned x `t` signed 4-bit
  nibble, `FLUSH_PAIRS4=9`) with zero extra instructions.
* **`weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5`, `src/transformer.h`, `src/tf1/weights_io.h`, `src/tf1/weights_io_compressed.cpp`:**
  Replaced the `3,744,629 B` upstream weights container with the retrained and
  Brainfreeze polished `FX2_ACT_U8` container packed in the lossless 2-stream
  context-modeled `BFSGA002` format (`3,223,848 B`, FNV-1a
  `0xd9a7e2cfa83ce2c0`, SHA-256 `06e64067bbbf113f0c4b547074ed54b9373f228bb62f6a73b603cbeac83a5508`).

## 6. Open-Source Training & Export Pipeline

* **`train/`, `TRAINING.md`:** Added self-contained scripts to reproduce the
  100M BF16 Mega-Teacher, Top-32 logit cache, static 16-layer transformer QAT,
  `FX2_ACT_U8` Brainfreeze polish, and bounded-carry `FX2TFWP5` `.np2.c5` export.

---

# Changes against `cmix-neif-1.0`

The reference point is `cmix-neif-1.0`, the previous version of this entry,
submitted on 5 October 2026 and published at
<https://github.com/marwoelk/cmix-neif-1.0>. Its own changes against the fork
base `cmix-lex` by Ibrahim Marcouch, derived from `fx2-cmix` (Kaido Orav, Byron
Knoll), are listed in its `CHANGES.md`. This version keeps the architecture of
`cmix-neif-1.0` and changes it in the eight groups below.

Besides the groups below, the code carries numerous small changes (renamings,
simplifications, error handling and console messages, removal of unused code,
and small run-time and memory improvements) that are not listed one by one;
group 8 gives the size of the program with all of them.

This file is the modification notice required by section 5a of the GNU
General Public License for the changes against `cmix-neif-1.0`. Sections 3 and
4 of `README.md` carry the same material with the measurements, the individual
items and the reasons; `NOTICE.md` names the borrowed parts and their authors.

## 1. SEMCACHE

A semantic cache over the states of the transformer. Where the transformer
gives its most probable next byte a probability below 0.99, a key of 128
values taken from the input of the MLP of its last layer is looked up in a
memory of about 16.8 M earlier states, indexed by 16 hash tables; the bytes
that followed the 32 most similar states, together with followed neighbours of
earlier lookups, give a distribution of the next byte. It feeds the mixers,
four inputs of BITLSTM and an end stage in front of the coder. The memory is
filled from coded bytes only and takes about 2.2 GB, which the page pool of
the PPMd model gives up.

## 2. Census transform

The machine-written census pages are split into the parts of their template,
their values and the text that deviates. Template choices and values move into
a census metadata block behind the metadata block, where a number model codes
each value against an estimate of an online ridge regression per kind of
place; the page keeps only the deviating text and the names. The transformer
receives what the decompressor knows from the block as fed rows. The census
pages take 21.7 MB of the coder stream instead of 79.1 MB, the block 9.3 MB.

## 3. Transformer

* The architecture and the training recipe of Vladimir Malinovskii's
  `cmix-neif-beehive`: attention residuals, one key and value head shared by
  all query heads, value embeddings in the attention layers, an MLP width of
  1024, a head that mixes the logits of the PPMd prior into the output, weight
  rows of 2, 3 or 4 bits and quantization-aware training with a size term as
  the cool-down. The new parts
  of its inference engine are ported. The weights start from those of
  `cmix-neif-beehive` and were trained further on the coder stream of this
  version, at the attention window of 2048 of `cmix-neif-1.0`
  (`cmix-neif-beehive`: 1536).
* A fast-weight head after Ryan Landay's `ex-girlfriend 1.0`: a second
  distribution of the transformer from fast weights on the MLP blocks 12 to
  15, learned online while coding, as a further expert of the mixer.
* Container formats with entropy coding of the weights and with the order of
  interchangeable groups of neurons coded into the choice of their permutation.
* The rows fed after digit runs and the special paths for ISBN check digits
  are removed; the transformer reads the preprocessed stream as it is.
* Rows whose output nobody reads are computed as blocks, the depth mixture runs
  as an online softmax, and the dense kernels prefetch further ahead.

## 4. Stream form: text start and reversible text rules

* Behind the two metadata blocks the text begins with three articles. The
  first holds the dictionary in code form; the decompressor takes its
  dictionary from it, so the archive carries no separate dictionary block. The
  second holds the names of the contributors, which part B of the metadata
  block replaces by a mark (new or repeated name), with the day of each
  revision and the kind of mark fed as known bytes; anonymous addresses and a
  few names stay in part B. The third is a pseudo-article with the texts of the census template,
  each once, and the words of the states and kinds of place. The PPMd model is warmed up with the dictionary
  codes in front of the first article and with the word stems at its end.
* Three reversible rules on the page text: an indefinite article is written as
  the code of `a` where a rule on the following word gives the right form, and
  as the code of `an` where it does not; repetitions of the page
  title in interlanguage links, in the first bold text and in the sort keys of
  category links become a short mark; a link whose shown text follows from its
  target keeps only the target and a mark.
* A correct ISBN-10 check digit leaves the stream and is recomputed by the
  decompressor.
* Behind the redirect block, an edit comment that repeats an earlier comment of
  the same contributor becomes the number of that comment.
* Computed values (unit conversions, pairs of infobox fields, years) are fed to
  the transformer as blocks.
* The pieces of the link context are chosen by fixed rules and carry the title
  of their source page; a block mark stands in front of the title.
* Partial-word codes of the dictionary transform only as prefixes from 7
  letters on.
* After Ryan Landay's `ex-girlfriend 1.0`, the revision ids below 17,000,000
  are coded as remainders against an interpolation over the page id, and the
  timestamp forecast follows the slope of the last records above the fixed rank.

## 5. BITLSTM

Three weight sets, one with 16 cells for the metadata blocks, where BITLSTM
was off before, and two with 32 cells instead of 16 for the text up to the
calendar block and for the rest, each trained offline on a graphics card and
none of them learning while coding; the program has no backward pass. New
inputs from SEMCACHE and from the transformer (the fast-weight logit and the
path state and confidence of its most probable byte); the one-hot of the bit
position takes the true position of the bit in its byte.

## 6. Mixer, context models and PPMd

* The small online byte LSTM, its additional inputs and its PPMd prior are
  removed.
* A Bayesian mixture of four experts with a fixed share as an additional term
  of the final mixer, and a mixture of the SSE output with the mixer output.
* 24 additional rows of the final mixer by the state of the most probable byte
  of the transformer; the confidence of the transformer as context of one
  layer-0 mixer, adapted from `cmix-neif-beehive`.
* New mixer learning rates, a longer schedule, normalised inputs of the
  layer-0 mixers, a lower floor for the transformer probability and a lower
  input clamp; a floor stage with a 32-bit probability behind BITLSTM;
  the threshold of adaptive depth lowered from 8 to 7.
* The grammar automaton marks seven further kinds of fixed bits.
* The PPMd model restarts at the end of the metadata block and at the end of
  the census metadata block, and its paging layer with it; the page pool starts
  at 1 GiB; the tables of SEMCACHE are made resident at the first byte of the
  stream.

## 7. Speed

The time saved by the census transform, by the removal of the small byte LSTM,
by the faster kernels of SEMCACHE and by the block form of unread transformer
rows pays for SEMCACHE, the larger transformer and the fast-weight head.

## 8. Packaging

* A new packer for the self-extracting stub. Its first stage is a small context
  mixer over byte masks of the last bytes in place of an order-1 coder. Its
  second stage adds per context the run and byte history after paq8px, a mixer
  and a mixer layer selected by the role of the byte and the opcodes, and a
  model of jump targets. On the same program it is 18,665 B of `S` smaller than
  the packer of `cmix-neif-1.0`.
* The packed program, the compressor part of `comp9` plus the decompressor at
  the head of `archive9`, is 395,323 B against 348,267 B in `cmix-neif-1.0`,
  with all additions of this version and numerous small changes that make the
  code smaller (among them messages that print a code `E<n>` listed in
  `ERRORS.md`, an order of the functions in the link, and the removal of unused
  code, of constant slots of the text model and of the fallback path of the
  PPMd model on a full model area).
* The dictionary hints and the article-order residual are coded by a small
  context-mixing coder of their own.
* `comp9` started without arguments compresses `enwik9` into `archive9`, so
  `comp9.args` is empty.

## Result

| | bytes |
|---|---:|
| `archive9` of this entry, self-extracting | 89,346,392 |
| `comp9` of this entry, the compressor | 4,042,564 |
| `comp9.args` of this entry | 0 |
| **`S` = `comp9` + `archive9` + `comp9.args`** | **93,388,956** |
| for comparison, `cmix-neif-1.0` | 95,914,051 |

## What was adopted from other entries

Named here so that it is visible without reading the register; `NOTICE.md`
lists the items with licences.

New in this version:

* from **Vladimir Malinovskii** (`cmix-neif-beehive`): the architecture and
  the training recipe of the transformer, the new parts of its inference
  engine, the prefetch depth of the dense kernels, the confidence of the
  transformer as mixer context, the training scripts on which the trainer of
  this entry is built, and the weights from which the training of the shipped
  weights started;
* from **Ryan Landay** (`ex-girlfriend 1.0`): the fast-weight head, the
  interpolation of revision ids over the page id and the timestamp forecast
  from the slope of the last records, adapted from his code;
* from **paq8px** v217 (the run map by **Zoltán Gotthardt**): the run and byte
  history per context in the packer, written anew;
* indirect contexts over the instruction in the packer, like the indirect
  context model of **Matt Mahoney's** paq8f, written anew;
* from **Matt Mahoney's** `lpaq1`: the squash and stretch functions, the
  arithmetic coder and the counter rate of the coder of the hints and the order
  residual, and the squash table in the sign rule of the census region;
* from fdlibm (**Sun Microsystems**), with the pipelined evaluation of
  **Naohiko Shimizu**, through glibc 2.39: `log1p`;
* the generator xorshift64* (**Sebastiano Vigna**, on **George Marsaglia**'s
  xorshift, with a multiplier from the tables of **Pierre L'Ecuyer**) for the
  fixed random projections of SEMCACHE, and its multiplier in the context hash
  of the packer;
* the golden-ratio constant of multiplicative hashing as described by **D. E.
  Knuth**, and in new places the multiplier of the MurmurHash3 finalizer
  (**Austin Appleby**) and the FNV primes (**Glenn Fowler, Landon Curt Noll,
  Kiem-Phong Vo**), as hash constants;
* from the literature: attention residuals (**Kimi Team**), evaluated as an
  online softmax (**M. Milakov, N. Gimelshein**), multi-query
  attention (**Noam Shazeer**), value embeddings (**Braden Koszarsky**,
  Modded-NanoGPT), the factorial number system of a permutation
  (**C.-A. Laisant**) and the bits-back argument (**G. E. Hinton, D. van
  Camp**) in the container of the weights, nearest-neighbour language models
  (**Khandelwal et al.**), the continuous cache and its unbounded form (**Grave
  et al.**), SimHash (**M. Charikar**), multi-probe hashing (**Q. Lv et al.**),
  AdaGrad (**J. Duchi, E. Hazan, Y. Singer**), the fixed share (**M. Herbster,
  M. K. Warmuth**), ridge regression (**A. E. Hoerl, R. W. Kennard**) in the
  number coder of the census transform, and context models over byte masks in
  a small stub as in Crinkler (**Aske Simon Christensen, Rune L. H. Stubbe**),
  like in oneKpaq
  (**Teemu Suutari**).

Kept from `cmix-neif-1.0`: the transformer inference engine of **Vladimir
Ivanov** (`fx2-cmix-transformer`); BITLSTM and the zero-state masking of
**David Freelan** (`cmix-obias`); adaptive depth, indel recovery, the
end-to-end mixer gradient, the word-label model and four further items of
**James Byrne** (`zmix 1.0`); the second match channel and the last step of
the learning-rate schedule of **Halvor Yttredal** (`fx-deepmix`); the items of
**Rohit Dwivedula**, **Layth Lakhani**, **Seth Lupo** and **mpais**; and the
earlier work listed in the `CHANGES.md` of `cmix-neif-1.0`.

With the small byte LSTM its PPMd prior (**David Freelan**), its
block-diagonal recurrence (**Xeloraa**), its eight-wide `tanh` with the Cephes
polynomial (**Stephen L. Moshier**) and the xxHash32 steps of its pair and
triple hashes (**Yann Collet**) were removed and are no longer used. The feed of its prediction into
the text model (the wiring of **Kaido Orav** in the form of **Halvor
Yttredal's** `fx-deepmix`) is still in the code and now carries a constant.

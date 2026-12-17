#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""BFSGA002 lossless weight-container encoder/repacker for FX2TFWP5 (.np2.c5) containers.

Encodes a standard FX2TFWP5 container (produced by train/export_np2.py) into the
shipped BFSGA002 format decoded by src/tf1/weights_io_compressed.cpp:
  1. Stream-A non-npkey ENC_BF16C (low-1 bit == 0, 7-bit lo) and ENC_F32HC
     (low-3 bits == 0, 5-bit lo) exact zero-mantissa strip.
  2. Stream-A ENC_INT4W magnitudes: role(4) x width_bucket(24) x odd_rate(3)
     adaptive context tree (lim=2047).
  3. Stream-A ENC_INT4W signs: 7-feature integer Gram + paired-matrix ridge
     sign predictor (beta[0..6] stored as int8) feeding 8 x 33 context trees.
  4. Stream-B and Lehmer bits-back carry: preserved byte-identical from input FX2TFWP5.

Usage:
  python3 train/repack_bfsga002.py IN.np2.c5 OUT.bfsga002.c5
  python3 train/repack_bfsga002.py <repo_root> IN.np2.c5 OUT.bfsga002.c5
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path
import numpy as np


def role_of(name: str) -> int:
    if ".mlp.up." in name:
        return 0
    if ".mlp.down." in name:
        return 1
    if ".attention." in name:
        return 2
    return 3


def main() -> None:
    if len(sys.argv) == 3:
        root = Path(__file__).resolve().parent.parent
        in_path = Path(sys.argv[1])
        out_path = Path(sys.argv[2])
    elif len(sys.argv) == 4:
        root = Path(sys.argv[1])
        in_path = Path(sys.argv[2])
        out_path = Path(sys.argv[3])
    else:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)

    sys.path.insert(0, str(root / "training/tf/3_train/export/np2"))
    import np2_container as np2

    w = np2.wc
    old = in_path.read_bytes()
    assert old[:8] == b"FX2TFWP5", f"Expected FX2TFWP5 magic, got {old[:8]!r}"
    es = np2.read_container(in_path)
    count, cut, old_a, carry = struct.unpack_from("<4I", old, 8)
    kinds = np2.encodings(es, True)
    flags = {g.key: g.flag for g in np2.np_groups(es, True, True)}
    byname = {e.name: e.a for e in es}
    side, model, template = np2.new_state()
    mag, sign = w.BinEncoder(), w.BinEncoder()
    mt = [w._count_tree(3) for _ in range(4 * 24 * 3)]
    st = [w._count_tree(1) for _ in range(8 * 33)]
    zt = w._count_tree(1)
    params = bytearray()

    def sign_features(e):
        a = e.m2().astype(np.int32)
        peer = np.zeros_like(a)
        pairs = [
            (".mlp.down.", ".mlp.up.", True),
            ("attention.key_projection", "attention.query_projection", False),
            ("attention.value_projection", "attention.key_projection", False),
        ]
        for src, dst, transpose in pairs:
            if src in e.name:
                v = byname.get(e.name.replace(src, dst))
                if v is not None:
                    v = v.T if transpose else v
                    if v.shape == a.shape:
                        peer = v.astype(np.int32)

        if a.shape[0] < a.shape[1]:
            a, peer = a.T, peer.T
        d = a.shape[1]
        gram = np.zeros((d, d), dtype=np.int32)
        col = np.zeros(d, dtype=np.int32)
        pair_col = col.copy()

        for r in range(0, len(a), 32):
            x, p = a[r : r + 32], peer[r : r + 32]
            row = np.zeros((len(x), 1), dtype=np.int32)
            pair_row = row.copy()
            for j in range(0, d, 8):
                s = slice(j, j + 8)
                y, b = x[:, s], p[:, s]
                raw = [
                    8 * (x[:, :j] @ gram[:j, s]) // (r + 64),
                    64 * col[s] // (r + 32),
                    64 * row // (j + 32),
                    b * 8,
                    b * (4 * pair_col[s] // (r + 32)),
                    b * (4 * pair_row // (j + 32)),
                    np.full_like(b, 16),
                ]
                clipped = [np.clip(v, -256, 256) for v in raw]
                f = np.stack(np.broadcast_arrays(*clipped), axis=-1)
                yield y.ravel(), f.reshape(-1, 7)
                row += y.sum(axis=1, keepdims=True, dtype=np.int32)
                pair_row += (y * b).sum(axis=1, keepdims=True, dtype=np.int32)
            gram += x.T @ x
            col += x.sum(axis=0, dtype=np.int32)
            pair_col += (x * p).sum(axis=0, dtype=np.int32)

    for i, e in enumerate(es[:cut]):
        kind = kinds[i]
        fl = flags.get(i, 0)
        cn = np2.code_head(side, model, template, e, kind | fl)
        if kind != w.ENC_INT4W:
            if (not (fl & 0x60)) and kind in (w.ENC_BF16C, w.ENC_F32HC):
                if kind == w.ENC_F32HC:
                    s = model.f32hc_set(cn)
                    cols = e.cols()
                    last = w.F32HC_COLS - 1
                    vals = (e.a.view(np.uint32).reshape(-1) >> 16).tolist()
                    for idx_v, v in enumerate(vals):
                        assert (v & 7) == 0, f"F32HC non-zero low3 in {e.name}"
                        hi = v >> 8
                        j = idx_v % cols
                        side.encode_ctree(s[j if j < last else last], 8, hi, w.CNT_LIMIT_F32HC)
                        side.encode_tree(model.f32_lo_tree(hi), 5, (v & 0xFF) >> 3)
                else:
                    s = model.bf16c_set(cn)
                    for v in e.a.reshape(-1).tolist():
                        assert (v & 1) == 0, f"BF16C non-zero low1 in {e.name}"
                        hi = v >> 8
                        side.encode_tree(s[0], 8, hi)
                        side.encode_tree(model.bf16c_lo_tree(s, hi), 7, (v & 0xFF) >> 1)
            else:
                np2.code_values(side, model, e, kind, cn)
            continue

        a = np.abs(e.m2().astype(np.int32))
        assert int(a.max()) <= 7, f"Int4 magnitude > 7 in {e.name}"
        live = a.any(axis=1)
        for zero in ~live:
            mag.encode_ctree(zt, 1, int(zero), 1023)
        role = role_of(e.name)
        cols = a.shape[1]
        cs = [0] * cols
        co = [0] * cols
        total = seen = 0
        for r, row in enumerate(a[live]):
            rs = 0
            ro = 0
            for j, v in enumerate(row.tolist()):
                k = w._width_bucket(total, seen, rs, j, cs[j], r)
                ro_r = (ro * 64) // (j + 16)
                co_r = (co[j] * 64) // (r + 16)
                s_odd = ro_r + co_r
                ob = 0 if s_odd < 4 else (1 if s_odd < 16 else 2)
                ctx = (role * 24 + k) * 3 + ob
                mag.encode_ctree(mt[ctx], 3, 4 * (v % 2) + v // 2, 2047)
                rs += v
                cs[j] += v
                total += v
                seen += 1
                if v & 1:
                    ro += 1
                    co[j] += 1

        vals, feats = zip(*sign_features(e))
        vals, feats = np.concatenate(vals), np.concatenate(feats)
        keep = vals != 0
        vals, feats = vals[keep], feats[keep]
        fit = (feats.astype(float) / 32) * (np.abs(vals[:, None]) / 3)
        beta = np.linalg.solve(
            fit.T @ fit + 50 * np.eye(7), 4 * fit.T @ ((vals > 0) - 0.5)
        )
        beta = np.clip(np.rint(64 * beta), -127, 127).astype(np.int32)
        params.extend(beta.astype(np.int8).tobytes())
        pred = np.clip((feats @ beta) * np.abs(vals) // 768, -16, 16)
        ctx = 33 * np.abs(vals) + pred + 16
        for k, positive in zip(ctx.tolist(), (vals > 0).tolist()):
            sign.encode_ctree(st[k], 1, positive, 4095)

    a, m, s = side.finish()[1:], mag.finish(), sign.finish()
    header = b"BFSGA002" + struct.pack("<6I", count, cut, len(a), carry, len(m), len(s))
    out = header + a + m + s + params + old[24 + old_a :]
    out_path.write_bytes(out)
    # Compute FNV-1a 64-bit hash of the container (matching src/tf1/weights_io_compressed.cpp)
    fnv = 14695981039346656037
    for b in out:
        fnv = ((fnv ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    print(
        f"BFSGA002 in={len(old):,} B -> out={len(out):,} B "
        f"(delta={len(out) - len(old):+,d} B/copy, {2 * (len(out) - len(old)):+,d} B in S)"
    )
    print(f"SHA256={hashlib.sha256(out).hexdigest()} FNV1A64=0x{fnv:016x}")


if __name__ == "__main__":
    main()

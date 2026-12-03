#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""FX2TFWP5 (.np2.c5) container writer with bounded Lehmer bits-back carry.

Wraps the repository's training/tf/3_train/export/np2/np2_container.py encoder
so that the Lehmer permutation carry K is bounded by min(capacity, len(B) - 2)
and optionally emits a JSON sidecar via NP2_CARRY_REPORT. The wire format and
C++ decoder (src/tf1/weights_io_compressed.cpp) are completely unchanged.

Usage:
  python3 -I train/export_np2.py np IN.v5 OUT.np2.c5 k fw np2 dead
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STOCK_NP2 = REPO_ROOT / "training/tf/3_train/export/np2/np2_container.py"


def _load_patched_np2():
    if not STOCK_NP2.is_file():
        raise FileNotFoundError(f"Expected upstream NP2 exporter at {STOCK_NP2}")
    spec = importlib.util.spec_from_file_location("stock_np2_container", str(STOCK_NP2))
    assert spec is not None and spec.loader is not None
    stock = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock
    spec.loader.exec_module(stock)

    old = inspect.getsource(stock.encode_np)
    needle = (
        "    K = capacity_bytes(gs)\n"
        "    if len(B) < K + 2:\n"
        '        die("stream B too short for K")'
    )
    replacement = (
        "    capacity = capacity_bytes(gs)\n"
        "    if len(B) < 2:\n"
        '        die("stream B too short for a cache and tail byte")\n'
        "    K = min(capacity, len(B) - 2)\n"
        "    LAST_CARRY.clear()\n"
        "    LAST_CARRY.update(\n"
        "        capacity_K=capacity, used_K=K, B_bytes=len(B),\n"
        "        lost_carry_B=capacity - K, nA=len(ia),\n"
        "        B_tensors=[es[i].name for i in ib],\n"
        "    )"
    )
    assert old.count(needle) == 1, "Unexpected encode_np signature in upstream np2_container.py"
    stock.LAST_CARRY = {}
    exec(compile(old.replace(needle, replacement), f"{__file__}:encode_np", "exec"), stock.__dict__)
    return stock


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0)
    mod = _load_patched_np2()
    mod.main()
    report_path = os.environ.get("NP2_CARRY_REPORT")
    if report_path:
        Path(report_path).write_text(json.dumps(mod.LAST_CARRY, indent=2) + "\n", encoding="utf-8")

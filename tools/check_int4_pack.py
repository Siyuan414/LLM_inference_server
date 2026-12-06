#!/usr/bin/env python3
"""check_int4_pack.py — export_weights.pack_mma_tiled vs the w4::locate formula.

The kernel and the C++ test place element (r, k) with w4::locate; the exporter
uses a tensor reshape/permute for speed. This packs a random matrix both ways
and requires identical words, so the two cannot drift apart.

    python tools/check_int4_pack.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_weights import pack_mma_tiled  # noqa: E402


def locate(r, k, inn):
    mtile, rr = r // 16, r % 16
    g, rowhalf = rr % 8, rr // 8
    kq, kr, kk = k // 64, (k // 16) % 4, k % 16
    khalf, t, e = kk // 8, (kk % 8) // 2, kk % 2
    word = ((mtile * (inn // 64) + kq) * 32 + 4 * g + t) * 4 + kr
    shift = 4 * ((rowhalf + 2 * khalf) + 4 * e)
    return word, shift


def main():
    rng = np.random.default_rng(0)
    for out, inn in [(16, 128), (48, 256), (208, 384)]:
        q = rng.integers(0, 16, size=(out, inn))
        ref = np.zeros(out * inn // 8, dtype=np.uint64)
        r, k = np.meshgrid(np.arange(out), np.arange(inn), indexing="ij")
        word, shift = locate(r, k, inn)
        np.add.at(ref, word.ravel(), (q.astype(np.uint64) << shift.astype(np.uint64)).ravel())
        got = pack_mma_tiled(torch.from_numpy(q)).astype(np.uint64)
        ok = np.array_equal(ref, got)
        print(f"  {out}x{inn}: {'ok' if ok else 'MISMATCH'}")
        if not ok:
            return 1
    print("pack_mma_tiled == w4::locate")
    return 0


if __name__ == "__main__":
    sys.exit(main())

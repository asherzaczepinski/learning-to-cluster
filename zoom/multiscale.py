"""Test data where clusters live at very different scales.

A single pass sees the whole dataset at one zoom level; after normalizing,
a few tiny tight groups next to a huge structure shrink to a single dot.
That's where zooming in should help.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
from data import _prim, _rot, classic, normalize  # noqa: E402


def multiscale(n, r, n_tiny=None, ratio=None, return_tiny=False):
    """2-4 tiny tight groups (a 'galaxy') plus 2-3 big structures far away."""
    n_tiny = n_tiny or int(r.integers(2, 5))
    ratio = ratio or r.uniform(8, 30)  # how much bigger the big structures are
    parts = []
    tiny_n = int(n * 0.45)
    sizes = np.full(n_tiny, tiny_n // n_tiny)
    c0 = r.uniform(-1, 1, 2)
    for i, s in enumerate(sizes):
        ang = 2 * np.pi * i / n_tiny + r.uniform(-0.3, 0.3)
        kind = r.choice(["blob", "blob", "aniso", "arc"])
        parts.append(_prim(kind, int(s), r) * 0.25 + c0 + 1.6 * np.array([np.cos(ang), np.sin(ang)]))
    rest = n - sizes.sum()
    n_big = int(r.integers(2, 4))
    bs = np.full(n_big, rest // n_big)
    bs[0] += rest - bs.sum()
    for j, s in enumerate(bs):
        if r.random() < 0.3 and s >= 40:
            # a pair of moons counts as two clusters
            mm, ml = classic(int(s), r, "moons")
            parts.append(("moons", mm * ratio / 2.2 + r.uniform(-1, 1, 2) * ratio * 2.2, ml))
            continue
        kind = r.choice(["blob", "aniso", "arc", "ring", "wave"])
        ang = r.uniform(0, 2 * np.pi)
        far = ratio * (2.0 + 1.4 * j)
        parts.append(_prim(kind, int(s), r) * ratio + far * np.array([np.cos(ang), np.sin(ang)]))
    xs, ys, nxt = [], [], 0
    for p in parts:
        if isinstance(p, tuple):
            _, x, lab = p
            xs.append(x)
            ys.append(lab + nxt)
            nxt += 2
        else:
            xs.append(p)
            ys.append(np.full(len(p), nxt))
            nxt += 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    perm = r.permutation(len(x))
    if return_tiny:
        return normalize(x[perm]).astype(np.float32), y[perm], n_tiny
    return normalize(x[perm]).astype(np.float32), y[perm]

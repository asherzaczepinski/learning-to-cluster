"""Clusterability-test training data in 2-16 dimensions (for zoom-in on
multi-dimensional data).

Same principle as prior2 (shape-neutral): "one cluster" and "several clusters"
are built from the same pieces, so only GAPS tell them apart.
  single: a prior2 single cluster tilted into a random plane of D-dim space (+ small
          noise in the other directions, maybe bent there), OR a native D-dim single
          cluster (Gaussian with random covariance, uniform ball, heavy-tailed)
  multi:  2-5 such pieces pulled apart with a gap in D dims, OR well-separated
          Gaussians (>= 3.5 sd), OR a prior2 multi-cluster scene tilted into D dims
Zero-padded to 16 features, randomly rotated.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from hd import DMAX, _orth, _warp  # noqa: E402
from prior2 import multi as multi2, single as single2  # noqa: E402

DIMS = [2, 2, 3, 4, 5, 6, 8, 10, 12, 16]


def _lift(x2, D, r):
    x2 = (x2 - x2.mean(0)) / (x2.std() + 1e-9)
    if D == 2:
        return x2
    x = x2 @ _orth(D, 2, r).T + r.normal(0, r.uniform(0.02, 0.2), (len(x2), D))
    return _warp(x, r, 0.2) if r.random() < 0.5 else x


def single_hd(n, r, D):
    u = r.random()
    if D == 2 or u < 0.55:
        return _lift(single2(n, r), D, r)
    if u < 0.8:
        A = r.normal(size=(D, D)) / np.sqrt(D) + np.eye(D) * r.uniform(0.2, 0.8)
        return r.normal(size=(n, D)) @ A.T
    if u < 0.9:
        z = r.normal(size=(n, D))
        return z / np.linalg.norm(z, axis=1, keepdims=True) * r.uniform(0, 1, (n, 1)) ** (1 / D)
    return r.standard_t(r.uniform(2.5, 6), (n, D)) * 0.6


def _place(pieces, D, r):
    placed = []
    for p in pieces:
        p = (p - p.mean(0)) / (np.sqrt(((p - p.mean(0)) ** 2).sum(1)).mean() + 1e-9)
        gap = r.uniform(0.4, 1.5)
        spread = 1.5 + 1.2 * len(pieces)
        for _ in range(200):
            c = r.normal(size=D) * spread / np.sqrt(max(D / 2, 1))
            q = p + c
            if all(np.min(np.linalg.norm(q[::4, None] - o[None, ::4], axis=-1)) > gap for o in placed):
                break
            spread *= 1.03
        placed.append(q)
    return placed


def multi_hd(n, r, D):
    u = r.random()
    if D == 2 or u < 0.35:
        return _lift(multi2(n, r)[0], D, r)
    if u < 0.75:
        k = int(r.integers(2, 6))
        sizes = np.full(k, n // k)
        sizes[0] += n - sizes.sum()
        return np.concatenate(_place([single_hd(int(s), r, D) for s in sizes], D, r))
    m = int(np.clip(round(r.uniform(0.2, 0.8) * n), 10, n - 10))
    v = r.normal(size=D)
    v = v / np.linalg.norm(v) * r.uniform(3.5, 8)
    return np.concatenate([r.normal(size=(m, D)), r.normal(size=(n - m, D)) * r.uniform(0.6, 1.4) + v])


def sample(n, r, D=None):
    D = D or int(r.choice(DIMS))
    t = int(r.random() < 0.5)
    x = multi_hd(n, r, D) if t else single_hd(n, r, D)
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((n, DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    return out[r.permutation(n)], np.zeros(n, int), t  # per-point labels unused (no pair loss)


def batch(bs, n, r):
    D = int(r.choice(DIMS))
    xs, ys, ts = zip(*(sample(n, r, D) for _ in range(bs)))
    return np.stack(xs), np.stack(ys), np.array(ts, np.float32)

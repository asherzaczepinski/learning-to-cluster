"""The universal training mix: every kind of clustering puzzle we have, in 2 to
16 dimensions. One model learns all of them.

2-D scenario kinds (also lifted into higher dimensions):
  scene        separated shapes (blobs, arcs, rings, lines, spiral arms, waves)
  classic      moons / concentric rings / interlocking spirals
  many         8-30 small clusters
  overlap      overlapping Gaussians, each its own cluster
  multiscale   tiny tight groups next to huge structures
  density      clusters with very different densities and sizes
  unbalanced   one huge cluster next to tiny ones
  nested       clusters of clusters (labels at the fine level)
  chains       long thin connected filaments
  single       ONE cluster of any shape (so "just one group" is a valid answer)
  + optional background noise / far outliers on any of them
High-D only:
  hd_blobs     Gaussians with random shapes in D dims
  hidden       clusters separated only along LOW-variance directions while
               high-variance nuisance directions hide them from 2-D views
Every dataset: random rotation, normalized, zero-padded to 16 features.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "clusterability"))
sys.path.insert(0, os.path.join(HERE, "..", "zoom"))
from data import _prim, _rot, _sizes, add_noise, classic, gmm_overlap, many_blobs, scene  # noqa: E402
from hd import DMAX, _orth, _warp, blobs as hd_blobs  # noqa: E402

DIMS = [2, 2, 2, 2, 3, 4, 5, 6, 8, 10, 12, 16]


def _multiscale(n, r):
    from multiscale import multiscale  # zoom/multiscale.py

    x, y = multiscale(n, r)
    return x.astype(float), y


def _density(n, r):
    k = int(r.integers(2, 6))
    sizes = _sizes(k, n, r)
    xs, ys = [], []
    centers = []
    for i, s in enumerate(sizes):
        spread = r.choice([0.15, 0.4, 1.0, 2.0])
        for _ in range(60):
            c = r.uniform(-8, 8, 2)
            if all(np.linalg.norm(c - q) > 3.5 * max(spread, 1.0) + 1.5 for q in centers):
                break
        centers.append(c)
        xs.append(r.normal(0, spread, (s, 2)) + c)
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def _unbalanced(n, r):
    k = int(r.integers(2, 6))
    w = np.r_[r.uniform(0.5, 0.8), r.dirichlet(np.ones(k - 1)) * 0.0]
    w[1:] = (1 - w[0]) * r.dirichlet(np.ones(k - 1))
    sizes = np.maximum(8, (w * n).astype(int))
    sizes[0] += n - sizes.sum()
    xs, ys, centers = [], [], []
    for i, s in enumerate(sizes):
        for _ in range(60):
            c = r.uniform(-6, 6, 2)
            if all(np.linalg.norm(c - q) > 3.2 for q in centers):
                break
        centers.append(c)
        xs.append(_prim(r.choice(["blob", "aniso"]), int(s), r) * (1.3 if i == 0 else 0.6) + c)
        ys.append(np.full(int(s), i))
    return np.concatenate(xs), np.concatenate(ys)


def _nested(n, r):
    """2-4 super-groups far apart, each made of 2-4 tight sub-clusters (labels = sub-clusters)."""
    g = int(r.integers(2, 5))
    xs, ys, nxt = [], [], 0
    per = n // g
    for j in range(g):
        k = int(r.integers(2, 5))
        cen = r.uniform(-1, 1, 2) * 12
        ss = _sizes(k, per, r)
        for i, s in enumerate(ss):
            ang = 2 * np.pi * i / k + r.uniform(-0.3, 0.3)
            xs.append(r.normal(0, 0.35, (s, 2)) + cen + 1.8 * np.array([np.cos(ang), np.sin(ang)]))
            ys.append(np.full(s, nxt))
            nxt += 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) < n:
        e = n - len(x)
        x, y = np.concatenate([x, x[-e:] + r.normal(0, 0.02, (e, 2))]), np.concatenate([y, y[-e:]])
    return x, y


def _chains(n, r):
    k = int(r.integers(2, 5))
    sizes = _sizes(k, n, r)
    xs, ys = [], []
    for i, s in enumerate(sizes):
        t = np.sort(r.uniform(0, 1, s))
        pts = np.cumsum(r.normal(0, 1, (6, 2)), 0)
        path = np.array([np.interp(t, np.linspace(0, 1, 6), pts[:, d]) for d in range(2)]).T
        xs.append(path * 1.2 + np.array([i * 5.0, r.uniform(-1, 1)]) + r.normal(0, 0.06, (s, 2)))
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def _single(n, r):
    from prior2 import single  # clusterability/prior2.py: 11 single-cluster families + warps

    return single(n, r), np.zeros(n, int)


TWO_D = {
    "scene": lambda n, r: scene(n, r),
    "classic": lambda n, r: classic(n, r),
    "many": many_blobs,
    "overlap": gmm_overlap,
    "multiscale": _multiscale,
    "density": _density,
    "unbalanced": _unbalanced,
    "nested": _nested,
    "chains": _chains,
    "single": _single,
}
WEIGHTS_2D = {"scene": 3, "classic": 2, "many": 2, "overlap": 2, "multiscale": 2, "density": 2, "unbalanced": 1, "nested": 1, "chains": 1, "single": 1.5}


def _hidden_lowvar(n, r, D):
    """Clusters separated along a few directions, while other directions carry
    BIG nuisance variance, so a 2-D squash (PCA) keeps the nuisance, not the clusters."""
    k = int(r.integers(2, 5))
    d_sep = int(min(D - 1, r.integers(2, 4)))
    Q = _orth(D, D, r)
    sep_dirs, nuis_dirs = Q[:, :d_sep], Q[:, d_sep:]
    sizes = _sizes(k, n, r)
    codes = r.normal(0, 1, (k, d_sep))
    codes = codes / np.linalg.norm(codes, axis=1, keepdims=True) * r.uniform(2.2, 3.2)
    xs, ys = [], []
    for i, s in enumerate(sizes):
        z = r.normal(0, 0.5, (s, d_sep)) + codes[i]
        nuis = r.normal(0, 1, (s, D - d_sep)) * r.uniform(2.5, 4.0)  # large spread, no structure
        xs.append(z @ sep_dirs.T + nuis @ nuis_dirs.T)
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def sample(n, r, D=None, kind=None):
    D = D or int(r.choice(DIMS))
    if kind is None:
        if D > 2 and r.random() < 0.35:
            kind = "hd_blobs" if r.random() < 0.5 else "hidden"
        else:
            ks, ws = zip(*WEIGHTS_2D.items())
            kind = r.choice(ks, p=np.array(ws) / sum(ws))
    if kind == "hd_blobs":
        x, y = hd_blobs(n, r, D)
    elif kind == "hidden":
        x, y = _hidden_lowvar(n, r, max(D, 3))
        D = x.shape[1]
    else:
        x, y = TWO_D[kind](n, r)
        x, y = x[:n], y[:n]
        if kind not in ("single", "multiscale") and r.random() < 0.25:
            x, y = add_noise(x, y, r, r.uniform(0.02, 0.15))
        x = x @ _rot(r.uniform(0, 2 * np.pi)).T
        if D > 2:  # tilt the 2-D picture into a random plane of D-dim space, maybe bend it there
            x = (x - x.mean(0)) / (x.std() + 1e-9)
            x = x @ _orth(D, 2, r).T + r.normal(0, r.uniform(0.02, 0.2), (len(x), D))
            if r.random() < 0.5:
                x = _warp(x, r, 0.2)
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    p = r.permutation(len(x))
    return out[p], y[p], kind, D


def batch(bs, n, r):
    D = int(r.choice(DIMS))
    xs, ys = [], []
    for _ in range(bs):
        x, y, _, _ = sample(n, r, D)
        xs.append(x)
        ys.append(y)
    return np.stack(xs), np.stack(ys)

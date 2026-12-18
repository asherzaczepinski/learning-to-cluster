"""Clustering puzzles in 2 to 16 dimensions (Asher's "higher dimensions" idea).

Every dataset is zero-padded to DMAX = 16 features and randomly rotated, so one
model handles any number of features up to 16 (bigger data: reduce with PCA).

Kinds of puzzles:
  blobs      K Gaussian clusters with random shapes (covariances) in D dims
  embedded   2-D shapes (moons, rings, spirals, arcs, scenes) tilted into a
             random 2-D plane of D-dim space, bent by a smooth warp, plus small
             noise in the other directions
  hidden     clusters that OVERLAP in every 2-D view but separate in a few
             directions (only visible when you look in higher dimensions)
  many       8-20 small blobs
"""

import numpy as np

from data import _sizes, classic, scene

DMAX = 16


def _orth(D, k, r):
    q, _ = np.linalg.qr(r.normal(size=(D, D)))
    return q[:, :k]


def _warp(x, r, s=0.3):
    D = x.shape[1]
    sd = x.std() + 1e-9
    for _ in range(int(r.integers(1, 3))):
        W = r.normal(0, 1 / sd, (D, D)) / np.sqrt(D)
        A = r.normal(0, s * sd, (D, D)) / np.sqrt(D)
        x = x + np.tanh(x @ W.T + r.normal(size=D)) @ A.T
    return x


def blobs(n, r, D, k=None):
    k = k or int(r.integers(1, 9))
    sizes = _sizes(k, n, r)
    sep = r.uniform(3.0, 6.0)
    centers = []
    while len(centers) < k:
        c = r.normal(size=D) * sep * np.sqrt(k) / np.sqrt(D) * 1.6
        if all(np.linalg.norm(c - q) > sep for q in centers) or len(centers) == 0:
            centers.append(c)
    xs, ys = [], []
    for i, (c, s) in enumerate(zip(centers, sizes)):
        A = r.normal(size=(D, D)) / np.sqrt(D) * r.uniform(0.5, 1.2) + np.eye(D) * r.uniform(0.3, 0.8)
        xs.append(r.normal(size=(s, D)) @ A.T + c)
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def embedded(n, r, D):
    x2, y = classic(n, r) if r.random() < 0.5 else scene(n, r, k=int(r.integers(2, 7)))
    x2 = (x2 - x2.mean(0)) / (x2.std() + 1e-9)
    P = _orth(D, 2, r)
    x = x2 @ P.T + r.normal(0, r.uniform(0.02, 0.15), (n, D))
    if r.random() < 0.5:
        x = _warp(x, r, 0.2)
    return x, y


def hidden(n, r, D):
    """K clusters separated only along d_sep = 3-5 random directions, each by a
    small amount, so that every 2-D view shows overlapping clouds."""
    k = int(r.integers(2, 6))
    d_sep = int(min(D, r.integers(3, 6)))
    S = _orth(D, d_sep, r)
    sizes = _sizes(k, n, r)
    xs, ys = [], []
    codes = []
    while len(codes) < k:  # cluster centers on corners of a small hypercube
        c = r.choice([-1.0, 1.0], d_sep)
        if not any(np.array_equal(c, q) for q in codes):
            codes.append(c)
    for i, (c, s) in enumerate(zip(codes, sizes)):
        x = r.normal(size=(s, D)) + (c * r.uniform(1.6, 2.4)) @ S.T
        xs.append(x)
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def many(n, r, D):
    return blobs(n, r, D, k=int(r.integers(8, 21)))


KINDS = {"blobs": blobs, "embedded": embedded, "hidden": hidden, "many": many}


def task_hd(n, r, D=None, kind=None):
    D = D or int(r.choice([2, 3, 4, 5, 6, 8, 10, 12, 16]))
    kind = kind or r.choice(["blobs", "blobs", "embedded", "embedded", "hidden", "many"])
    if kind == "hidden" and D < 3:
        kind = "blobs"
    x, y = KINDS[kind](n, r, D)
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    xp = np.zeros((n, DMAX), np.float32)
    xp[:, :D] = x @ _orth(D, D, r)  # random rotation inside its own D dims
    p = r.permutation(n)
    return xp[p], y[p]


def batch_hd(bs, n, r):
    D = int(r.choice([2, 3, 4, 5, 6, 8, 10, 12, 16]))  # same D across a batch
    xs, ys = zip(*(task_hd(n, r, D) for _ in range(bs)))
    return np.stack(xs), np.stack(ys)

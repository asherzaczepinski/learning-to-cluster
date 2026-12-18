"""Turn real OpenML datasets into clustering practice puzzles (class = cluster).

A puzzle: pick a dataset, pick 2-10 of its classes, sample a few hundred points,
reduce to D features with PCA (D from 2..16, never more than the dataset has),
normalize, zero-pad to 16. Labels = classes (the "component" convention).

15% of the datasets are held out (never trained on) to measure whether learning
from real data generalizes to OTHER real data. None of the test benchmarks are in the
pool (excluded by name in fetch.py).
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DMAX = 16
DIMS = [2, 2, 2, 3, 4, 5, 6, 8, 10, 12, 16]


def load_pool(split="train"):
    files = sorted(f for f in os.listdir(os.path.join(HERE, "cache")) if f.endswith(".npz"))
    rng = np.random.default_rng(12345)
    held = set(rng.choice(len(files), max(1, int(0.15 * len(files))), replace=False).tolist())
    pool = []
    for i, f in enumerate(files):
        if (i in held) != (split == "heldout"):
            continue
        d = np.load(os.path.join(HERE, "cache", f), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int)
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        if X.shape[1] > 64:  # pre-reduce very wide datasets
            u, s, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
            X = u[:, :64] * s[:64]
        counts = np.bincount(y)
        ok = np.where(counts >= 15)[0]
        if len(ok) < 2:
            continue
        pool.append((str(d["name"]), X.astype(np.float32), y))
    return pool


def puzzle(n, r, pool, D=None):
    name, X, y = pool[r.integers(len(pool))]
    counts = np.bincount(y)
    ok = np.where(counts >= 15)[0]
    k = int(r.integers(2, min(10, len(ok)) + 1))
    cls = r.choice(ok, k, replace=False)
    w = r.dirichlet(np.full(k, 2.0))
    sizes = np.maximum(10, (w * n).astype(int))
    idx = []
    for c, s in zip(cls, sizes):
        pts = np.where(y == c)[0]
        idx.append(r.choice(pts, min(s, len(pts)), replace=False))
    idx = np.concatenate(idx)[:n]
    if len(idx) < n:  # top up from the chosen classes
        extra = np.where(np.isin(y, cls))[0]
        idx = np.concatenate([idx, r.choice(extra, n - len(idx), replace=True)])
    xs, ys = X[idx].astype(np.float64), y[idx]
    D = int(min(D or r.choice(DIMS), xs.shape[1]))
    xs = xs - xs.mean(0)
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    xs = u[:, :D] * s[:D]
    xs = (xs - xs.mean(0)) / (xs.std() + 1e-9)
    out = np.zeros((n, DMAX), np.float32)
    out[:, :D] = xs
    _, lab = np.unique(ys, return_inverse=True)
    p = r.permutation(n)
    return out[p], lab[p], D

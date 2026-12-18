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


def is_clean(x, lab, k=8, purity_min=0.85, conn_min=0.85):
    """Do these labels look like CLUSTERS (in the space the model sees)?
    1. neighbors agree: on average >= purity_min of each point's k nearest neighbors share its label
       (rejects overlapping classes);
    2. each label is one piece: in a within-label nearest-neighbor graph, the largest connected piece
       holds >= conn_min of the label's points (rejects a class made of several separate blobs)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1:]
    if (lab[idx] == lab[:, None]).mean() < purity_min:
        return False
    for c in np.unique(lab):
        pts = x[lab == c]
        if len(pts) < 8:
            continue
        kk = min(6, len(pts) - 1)
        j = NearestNeighbors(n_neighbors=kk + 1).fit(pts).kneighbors(pts, return_distance=False)[:, 1:]
        g = coo_matrix((np.ones(j.size), (np.repeat(np.arange(len(pts)), kk), j.ravel())), shape=(len(pts),) * 2)
        _, comp = connected_components(g, directed=False)
        if np.bincount(comp).max() < conn_min * len(pts):
            return False
    return True


def clean_puzzle(n, r, pool, D=None, tries=60):
    """A real puzzle whose labels pass is_clean (retry with other datasets / classes / dims). None if none found."""
    for _ in range(tries):
        x, lab, d = puzzle(n, r, pool, D)
        if is_clean(x[:, :d], lab):
            return x, lab, d
    return None


def repair(x, lab, k=6, min_piece=8):
    """Make class labels follow the COMPONENT convention: a class that falls apart into separate
    pieces (in a within-class nearest-neighbor graph) becomes one cluster per big piece; stray
    points in tiny pieces become noise (-1)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import NearestNeighbors

    out = np.full(len(lab), -1)
    nxt = 0
    for c in np.unique(lab):
        ii = np.where(lab == c)[0]
        if len(ii) < min_piece:
            continue
        kk = min(k, len(ii) - 1)
        j = NearestNeighbors(n_neighbors=kk + 1).fit(x[ii]).kneighbors(x[ii], return_distance=False)[:, 1:]
        g = coo_matrix((np.ones(j.size), (np.repeat(np.arange(len(ii)), kk), j.ravel())), shape=(len(ii),) * 2)
        _, comp = connected_components(g, directed=False)
        for p in np.unique(comp):
            if (comp == p).sum() >= max(min_piece, 0.05 * len(ii)):
                out[ii[comp == p]] = nxt
                nxt += 1
    return out


def repaired_puzzle(n, r, pool, D=None, tries=60, purity_min=0.85, noise_max=0.10):
    """A real puzzle with repaired labels that pass the neighbor-agreement check (and <= noise_max
    noise, >= 2 clusters). None if nothing passes in `tries` attempts."""
    from sklearn.neighbors import NearestNeighbors

    for _ in range(tries):
        x, lab, d = puzzle(n, r, pool, D)
        y = repair(x[:, :d], lab)
        keep = y >= 0
        if keep.mean() < 1 - noise_max or len(np.unique(y[keep])) < 2:
            continue
        idx = NearestNeighbors(n_neighbors=9).fit(x[keep, :d]).kneighbors(x[keep, :d], return_distance=False)[:, 1:]
        yk = y[keep]
        if (yk[idx] == yk[:, None]).mean() >= purity_min:
            return x, y, d
    return None


def quality_weights(pool):
    """Sampling weights over pool datasets from quality.json (share of each dataset's puzzles that
    pass the repaired-labels check). Datasets that never pass get weight 0. Uniform if no file."""
    import json

    path = os.path.join(HERE, "quality.json")
    if not os.path.exists(path):
        return None
    q = json.load(open(path))
    import collections
    import re

    base = [re.split(r"_seed_\d", name)[0].lower() for name, _, _ in pool]  # resampled copies of one dataset
    cnt = collections.Counter(base)
    w = np.array([q.get(name, 0.0) / cnt[b] for (name, _, _), b in zip(pool, base)])  # each original counts once
    return w / w.sum() if w.sum() > 0 else None

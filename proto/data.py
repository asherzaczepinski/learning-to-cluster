"""Random clustering puzzles with known answers.

Each puzzle is a 2-D point cloud built from K "shapes" (blobs, arcs, rings,
lines, spiral arms, waves), sometimes arranged in the famous hard layouts
(concentric rings, interleaved moons, interlocking spirals), sometimes with
background noise. Every point carries the id of the shape that made it, or -1
for noise. The model sees only the coordinates and must recover the grouping.
"""

import numpy as np

PRIMS = ["blob", "blob", "aniso", "arc", "ring", "line", "spiral", "wave"]


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _prim(kind, n, r):
    """n points of one shape, roughly unit size, centered near the origin."""
    if kind == "blob":
        return r.normal(0, r.uniform(0.25, 0.6), (n, 2))
    if kind == "aniso":
        p = r.normal(0, 1, (n, 2)) * np.array([r.uniform(0.4, 1.0), r.uniform(0.06, 0.25)])
        return p @ _rot(r.uniform(0, np.pi)).T
    if kind in ("arc", "ring"):
        span = 2 * np.pi if kind == "ring" else r.uniform(0.6, 1.5) * np.pi
        t = r.uniform(0, span, n) + r.uniform(0, 2 * np.pi)
        rad = 1 + r.normal(0, r.uniform(0.02, 0.1), n)
        return np.c_[np.cos(t), np.sin(t)] * rad[:, None]
    if kind == "line":
        x = r.uniform(-1, 1, n)
        return np.c_[x, r.normal(0, r.uniform(0.02, 0.08), n)] @ _rot(r.uniform(0, np.pi)).T
    if kind == "spiral":
        t = np.sqrt(r.uniform(0.04, 1, n))
        th = t * r.uniform(2.5, 4.5) + r.uniform(0, 2 * np.pi)
        return np.c_[np.cos(th), np.sin(th)] * t[:, None] + r.normal(0, 0.03, (n, 2))
    if kind == "wave":
        x = r.uniform(-1, 1, n)
        y = 0.3 * np.sin(r.uniform(2, 5) * x + r.uniform(0, 6)) + r.normal(0, 0.04, n)
        return np.c_[x, y] @ _rot(r.uniform(0, np.pi)).T
    raise ValueError(kind)


def _sizes(k, n, r, min_pts=8):
    w = r.dirichlet(np.full(k, 2.0))
    s = np.maximum(min_pts, np.floor(w * n)).astype(int)
    while s.sum() > n:
        s[np.argmax(s)] -= 1
    s[np.argmax(s)] += n - s.sum()
    return s


def scene(n, r, k=None):
    """A random scene of k shapes scattered in the plane."""
    if k is None:
        k = int(r.choice(np.arange(1, 9), p=[0.07, 0.17, 0.17, 0.15, 0.13, 0.12, 0.10, 0.09]))
    sizes = _sizes(k, n, r)
    spread = 1.4 * np.sqrt(k) + 0.6
    pts, lab, centers = [], [], []
    for c in range(k):
        for _ in range(30):  # loosely avoid piling shapes exactly on top of each other
            ctr = r.uniform(-spread, spread, 2)
            if all(np.linalg.norm(ctr - q) > 1.3 for q in centers):
                break
        centers.append(ctr)
        p = _prim(r.choice(PRIMS), sizes[c], r) * r.uniform(0.5, 1.3) + ctr
        pts.append(p)
        lab.append(np.full(sizes[c], c))
    return np.concatenate(pts), np.concatenate(lab)


def classic(n, r, kind=None):
    """The layouts that break k-means: rings, moons, spirals."""
    kind = kind or r.choice(["rings", "moons", "spirals"])
    if kind == "rings":
        k = int(r.integers(2, 4))
        sizes = _sizes(k, n, r)
        radii = np.cumsum(r.uniform(0.7, 1.2, k))
        pts = [_prim("ring", s, r) * rad for s, rad in zip(sizes, radii)]
    elif kind == "moons":
        k = 2
        sizes = _sizes(k, n, r)
        t0 = r.uniform(0, np.pi, sizes[0])
        t1 = r.uniform(0, np.pi, sizes[1])
        sd = r.uniform(0.04, 0.12)
        a = np.c_[np.cos(t0), np.sin(t0)] + r.normal(0, sd, (sizes[0], 2))
        b = np.c_[1 - np.cos(t1), 0.5 - np.sin(t1)] + r.normal(0, sd, (sizes[1], 2))
        pts = [a, b]
    else:
        k = int(r.integers(2, 4))
        sizes = _sizes(k, n, r)
        turns = r.uniform(2.5, 4.0)
        pts = []
        for c, s in enumerate(sizes):
            t = np.sqrt(r.uniform(0.05, 1, s))
            th = t * turns + 2 * np.pi * c / k
            pts.append(np.c_[np.cos(th), np.sin(th)] * t[:, None] + r.normal(0, 0.025, (s, 2)))
    lab = np.concatenate([np.full(len(p), c) for c, p in enumerate(pts)])
    return np.concatenate(pts) @ _rot(r.uniform(0, 2 * np.pi)).T, lab


def unseen(n, r):
    """Shapes the model never trains on: filled squares, triangle outlines, crosses."""
    k = int(r.integers(2, 6))
    sizes = _sizes(k, n, r)
    spread = 1.4 * np.sqrt(k) + 0.6
    pts, centers = [], []
    for s in sizes:
        for _ in range(30):
            ctr = r.uniform(-spread, spread, 2)
            if all(np.linalg.norm(ctr - q) > 1.6 for q in centers):
                break
        centers.append(ctr)
        kind = r.choice(["square", "triangle", "cross"])
        if kind == "square":
            p = r.uniform(-0.5, 0.5, (s, 2))
        elif kind == "triangle":
            v = np.array([[0, 0.7], [-0.6, -0.4], [0.6, -0.4]])
            e = r.integers(0, 3, s)
            t = r.uniform(0, 1, s)[:, None]
            p = v[e] * (1 - t) + v[(e + 1) % 3] * t + r.normal(0, 0.02, (s, 2))
        else:
            arm = r.integers(0, 2, s)
            x = r.uniform(-0.7, 0.7, s)
            y = r.normal(0, 0.06, s)
            p = np.where(arm[:, None] == 0, np.c_[x, y], np.c_[y, x])
        pts.append(p @ _rot(r.uniform(0, np.pi)).T + ctr)
    lab = np.concatenate([np.full(s, c) for c, s in enumerate(sizes)])
    return np.concatenate(pts), lab


def add_noise(x, y, r, frac):
    m = int(round(frac * len(x)))
    if m == 0:
        return x, y
    lo, hi = x.min(0), x.max(0)
    pad = 0.1 * (hi - lo)
    z = r.uniform(lo - pad, hi + pad, (m, 2))
    return np.concatenate([x[: len(x) - m], z]), np.concatenate([y[: len(y) - m], np.full(m, -1)])


def normalize(x):
    x = x - x.mean(0)
    return x / (x.std() + 1e-8)


def many_blobs(n, r):
    """8 to 30 small clusters (blobs / stretched blobs), like the SIPU A- and S-sets."""
    k = int(r.integers(8, 31))
    sizes = _sizes(k, n, r, min_pts=max(6, n // (3 * k)))
    grid = int(np.ceil(np.sqrt(k)))
    cells = r.permutation(grid * grid)[:k]
    pts, lab = [], []
    for c, (cell, s) in enumerate(zip(cells, sizes)):
        ctr = np.array([cell % grid, cell // grid], float) * 2.2 + r.uniform(-0.45, 0.45, 2)
        kind = "blob" if r.random() < 0.6 else "aniso"
        pts.append(_prim(kind, s, r) * r.uniform(0.45, 0.9) + ctr)
        lab.append(np.full(s, c))
    return np.concatenate(pts), np.concatenate(lab)


def gmm_overlap(n, r):
    """2-10 Gaussians that may OVERLAP; each Gaussian is its own cluster (the
    convention in most clustering benchmarks)."""
    k = int(r.integers(2, 11))
    sizes = _sizes(k, n, r)
    sep = r.uniform(2.0, 5.0)  # center spacing in standard deviations
    centers = [np.zeros(2)]
    while len(centers) < k:
        c = r.uniform(-1, 1, 2) * sep * np.sqrt(k)
        if all(np.linalg.norm(c - q) > sep for q in centers):
            centers.append(c)
    pts, lab = [], []
    for c, (ctr, s) in enumerate(zip(centers, sizes)):
        A = r.normal(0, 1, (2, 2)) * 0.5 + np.eye(2)
        pts.append(r.normal(0, 1, (s, 2)) @ A.T + ctr)
        lab.append(np.full(s, c))
    return np.concatenate(pts), np.concatenate(lab)


def task(n, r, mode="train"):
    """One puzzle: (points [n,2] float32, labels [n] int, -1 = noise)."""
    if mode == "train2":  # wider mix: many clusters and overlapping Gaussians too
        u = r.random()
        mode = "train" if u < 0.45 else "many" if u < 0.72 else "gmm"
        if mode == "many":
            x, y = many_blobs(n, r)
        elif mode == "gmm":
            x, y = gmm_overlap(n, r)
        if mode != "train":
            if r.random() < 0.2:
                x, y = add_noise(x, y, r, r.uniform(0.02, 0.1))
            x = x @ _rot(r.uniform(0, 2 * np.pi)).T
            p = r.permutation(n)
            return normalize(x[p]).astype(np.float32), y[p]
    if mode == "train":
        x, y = classic(n, r) if r.random() < 0.3 else scene(n, r)
        if r.random() < 0.3:
            x, y = add_noise(x, y, r, r.uniform(0.02, 0.15))
        x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    elif mode == "scenes":
        x, y = scene(n, r)
    elif mode in ("rings", "moons", "spirals"):
        x, y = classic(n, r, mode)
    elif mode == "noisy":
        x, y = scene(n, r)
        x, y = add_noise(x, y, r, 0.1)
    elif mode == "unseen":
        x, y = unseen(n, r)
    elif mode == "one":
        x, y = scene(n, r, k=1)
    else:
        raise ValueError(mode)
    p = r.permutation(n)
    return normalize(x[p]).astype(np.float32), y[p]


def batch(bs, n, r, mode="train"):
    xs, ys = zip(*(task(n, r, mode) for _ in range(bs)))
    return np.stack(xs), np.stack(ys)

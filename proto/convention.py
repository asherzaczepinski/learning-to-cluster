"""The "definition switch": training data for two conventions of what a cluster is.

  c = 0  GAP convention: a cluster is a region separated by empty space.
         Touching shapes are ONE cluster.
  c = 1  COMPONENT convention (most real benchmarks): regions that touch or overlap
         but look different (different shape / density / orientation) are SEPARATE.

Both conventions share the whole universal mix (they agree on everything with clear
gaps, on single clusters, etc.). They differ on the new "touching" puzzles.
New puzzle kinds:
  touching   2-4 uniform shapes (diamonds, squares, disks, ellipses, triangles) of
             different sizes/densities placed so they touch or slightly overlap
  tiny_many  20-50 tiny clusters of 5-15 points each (like big benchmarks subsampled)
"""

import numpy as np

from data import _rot, _sizes
from hd import DMAX, _orth, _warp
from universal import DIMS, sample as uni_sample


def _uniform_shape(kind, n, r):
    if kind == "diamond":
        z = r.uniform(-1, 1, (n * 3, 2))
        z = z[np.abs(z).sum(1) <= 1][:n]
    elif kind == "square":
        z = r.uniform(-0.8, 0.8, (n, 2))
    elif kind == "disk":
        t, rho = r.uniform(0, 2 * np.pi, n), np.sqrt(r.uniform(0, 1, n))
        z = np.c_[np.cos(t), np.sin(t)] * rho[:, None]
    elif kind == "ellipse":
        t, rho = r.uniform(0, 2 * np.pi, n), np.sqrt(r.uniform(0, 1, n))
        z = np.c_[np.cos(t), 0.45 * np.sin(t)] * rho[:, None]
    else:  # triangle
        a, b = r.uniform(0, 1, n), r.uniform(0, 1, n)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        z = np.c_[a - 0.33, b - 0.33] * 1.6
    while len(z) < n:
        z = np.concatenate([z, z[: n - len(z)] + r.normal(0, 0.01, (min(len(z), n - len(z)), 2))])
    return z[:n] @ _rot(r.uniform(0, 2 * np.pi)).T


def touching(n, r):
    k = int(r.integers(2, 5))
    sizes = _sizes(k, n, r, min_pts=20)
    xs, ys, placed = [], [], []
    for i, s in enumerate(sizes):
        scale = r.uniform(0.6, 1.6)
        z = _uniform_shape(r.choice(["diamond", "square", "disk", "ellipse", "triangle"]), int(s), r) * scale
        if i == 0:
            off = np.zeros(2)
        else:  # slide toward an existing shape until they just touch (or overlap a little)
            j = r.integers(len(placed))
            ang = r.uniform(0, 2 * np.pi)
            d = np.array([np.cos(ang), np.sin(ang)])
            base = placed[j].mean(0)
            for dist in np.linspace(6, 0, 120):
                cand = z + base + d * dist
                gap = np.min(np.linalg.norm(cand[::3, None] - placed[j][None, ::3], axis=-1))
                if gap < r.uniform(0.0, 0.12):
                    break
            off = base + d * dist
        q = z + off
        placed.append(q)
        xs.append(q)
        ys.append(np.full(len(q), i))
    return np.concatenate(xs), np.concatenate(ys)


def tiny_many(n, r):
    k = int(r.integers(20, 51))
    per = max(5, min(15, n // k))
    k = min(k, n // per)
    g = int(np.ceil(np.sqrt(k)))
    cells = r.permutation(g * g)[:k]
    xs, ys = [], []
    for i, c in enumerate(cells):
        ctr = np.array([c % g, c // g], float) * 1.0 + r.uniform(-0.2, 0.2, 2)
        xs.append(r.normal(0, r.uniform(0.08, 0.16), (per, 2)) + ctr)
        ys.append(np.full(per, i))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) < n:  # top up with extra points in random clusters
        extra = r.integers(0, k, n - len(x))
        x = np.concatenate([x, np.array([xs[e][0] for e in extra]) + r.normal(0, 0.1, (len(extra), 2))])
        y = np.concatenate([y, extra])
    return x[:n], y[:n]


def interlocked(n, r, D):
    """2-3 rings linked like a chain in 3-D (like the FCPS chainlink set), then placed in D dims.
    Separate clusters under both conventions (there is a real gap between rings in 3-D)."""
    k = int(r.integers(2, 4))
    sizes = _sizes(k, n, r, min_pts=30)
    xs, ys = [], []
    for i, s in enumerate(sizes):
        t = r.uniform(0, 2 * np.pi, s)
        ring = np.c_[np.cos(t), np.sin(t), np.zeros(s)] + r.normal(0, r.uniform(0.03, 0.1), (s, 3))
        if i % 2 == 1:  # rotate every other ring 90 degrees about x and shift so the rings link
            ring = ring[:, [0, 2, 1]]
        xs.append(ring + np.array([i * 1.0, 0, 0]))
        ys.append(np.full(s, i))
    x = np.concatenate(xs)
    if D > 3:
        x = x @ _orth(D, 3, r).T + r.normal(0, 0.03, (len(x), D))
    return x[:, :D] if D >= 3 else x[:, :2], np.concatenate(ys)


def touching_hd(n, r, D):
    """2-4 balls in D dims that touch (like FCPS tetra). One cluster (c=0) or several (c=1)."""
    k = int(r.integers(2, 5))
    sizes = _sizes(k, n, r, min_pts=20)
    centers = [np.zeros(D)]
    while len(centers) < k:
        v = r.normal(size=D)
        v /= np.linalg.norm(v)
        centers.append(centers[r.integers(len(centers))] + v * r.uniform(1.7, 2.1))
    xs, ys = [], []
    for i, (c, s) in enumerate(zip(centers, sizes)):
        z = r.normal(size=(s, D))
        z = z / np.linalg.norm(z, axis=1, keepdims=True) * r.uniform(0, 1, (s, 1)) ** (1 / D)
        xs.append(z * r.uniform(0.8, 1.0) + c)
        ys.append(np.full(s, i))
    return np.concatenate(xs), np.concatenate(ys)


def _finish(x, y, D, r):
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    if D > 2:
        x = (x - x.mean(0)) / (x.std() + 1e-9)
        x = x @ _orth(D, 2, r).T + r.normal(0, r.uniform(0.02, 0.15), (len(x), D))
        if r.random() < 0.4:
            x = _warp(x, r, 0.2)
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    p = r.permutation(len(x))
    return out[p], y[p]


def sample(n, r, D, c):
    """-> (points [n,16], labels [n]) under convention c (0 = gap, 1 = component)."""
    u = r.random()
    if D >= 3 and u < 0.18:  # higher-D gaps found on real data: interlocked rings, touching balls
        if r.random() < 0.5:
            x, y = interlocked(n, r, D)
        else:
            x, y = touching_hd(n, r, D)
            if c == 0:
                y = np.zeros_like(y)
        x = (x - x.mean(0)) / (x.std() + 1e-9)
        out = np.zeros((len(x), DMAX), np.float32)
        out[:, :D] = x @ _orth(D, D, r)
        p = r.permutation(len(x))
        return out[p], y[p]
    if u < 0.22 + (0.18 if D >= 3 else 0):
        x, y = touching(n, r)
        if c == 0:
            y = np.zeros_like(y)  # gap convention: touching shapes are one cluster
        return _finish(x, y, D, r)
    if u < 0.32 + (0.18 if D >= 3 else 0):
        return _finish(*tiny_many(n, r), D, r)
    x, y, _, _ = uni_sample(n, r, D)
    return x, y


def batch(bs, n, r):
    D = int(r.choice(DIMS))
    c = int(r.random() < 0.5)
    xs, ys = zip(*(sample(n, r, D, c) for _ in range(bs)))
    return np.stack(xs), np.stack(ys), c


def gauss_mix(n, r, D):
    """Exploration (Dec 19): 2-8 Gaussians in D dims that may OVERLAP heavily, each its own cluster (real tabular
    classes look like this). Random anisotropic covariances, unequal sizes; centre spacing 1.8-5 sd."""
    k = int(r.integers(2, 9))
    sizes = _sizes(k, n, r)
    sep = r.uniform(1.8, 5.0)
    centers = [np.zeros(D)]
    for _ in range(2000):
        if len(centers) == k:
            break
        c = r.normal(size=D) * sep * np.sqrt(k) / np.sqrt(max(D, 2)) * 1.4
        if all(np.linalg.norm(c - q) > sep for q in centers):
            centers.append(c)
    while len(centers) < k:
        centers.append(r.normal(size=D) * sep * 2)
    xs, ys = [], []
    for i, (c, s) in enumerate(zip(centers, sizes)):
        A = r.normal(size=(D, D)) / np.sqrt(D) * r.uniform(0.2, 0.9) + np.eye(D) * r.uniform(0.4, 1.0)
        xs.append(r.normal(size=(s, D)) @ A.T + c)
        ys.append(np.full(s, i))
    x = np.concatenate(xs)
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    p = r.permutation(len(x))
    return out[p], np.concatenate(ys)[p]

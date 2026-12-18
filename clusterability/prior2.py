"""Prior v2: a much richer idea of "one cluster".

The first learned test only ever saw 7 single-cluster shapes, so it learned
"unfamiliar shape => clusters". Here a single cluster is ANY connected,
contiguous blob of points: many base densities (Gaussian, uniform, heavy-
tailed, skewed, core+halo, unimodal mixtures), filled or hollow random
outlines, random open curves with varying thickness and density, all pushed
through random smooth warps. (A smooth, continuous warp of a connected shape
is still connected, so it is still one cluster.)

Multi-cluster data is built from the SAME single-cluster generator: 2 to 5
pieces pulled apart with a clear gap. So the shape of a piece tells the model
nothing; only gaps between groups do.

HELDOUT2_NULLS are single clusters made by mechanisms this prior never uses.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
from data import _rot, classic, normalize, scene  # noqa: E402

# ---------- single-cluster building blocks ----------


def _base(kind, n, r):
    if kind == "gaussian":
        return r.normal(0, 1, (n, 2))
    if kind == "uniform_disk":
        t, rho = r.uniform(0, 2 * np.pi, n), np.sqrt(r.uniform(0, 1, n))
        return np.c_[np.cos(t), np.sin(t)] * rho[:, None] * 1.6
    if kind == "uniform_square":
        return r.uniform(-1.4, 1.4, (n, 2))
    if kind == "heavy":
        x = r.standard_t(r.uniform(2.0, 6.0), (n, 2)) * 0.7
        rad = np.linalg.norm(x, axis=1, keepdims=True)
        return x * np.minimum(1, 5 / np.maximum(rad, 1e-9))
    if kind == "laplace":
        return r.laplace(0, 0.8, (n, 2))
    if kind == "skew":
        return np.c_[r.lognormal(0, r.uniform(0.3, 0.8), n), r.normal(0, 0.6, n)]
    if kind == "core_halo":
        m = int(n * r.uniform(0.4, 0.8))
        return np.concatenate([r.normal(0, 0.4, (m, 2)), r.normal(0, r.uniform(1.2, 2.0), (n - m, 2))])
    if kind == "unimodal_mix":
        k = int(r.integers(2, 4))
        c = r.normal(0, 0.45, (k, 2))  # centers well inside one standard deviation: still one lump
        lab = r.integers(0, k, n)
        return c[lab] + r.normal(0, 1, (n, 2))
    if kind in ("star_filled", "star_hollow"):
        th = r.uniform(0, 2 * np.pi, n)
        rad = np.ones(n)
        for k in range(2, 6):
            rad += r.uniform(-0.25, 0.25) * np.cos(k * th + r.uniform(0, 6))
        rad = np.maximum(rad, 0.35)
        rho = rad * (np.sqrt(r.uniform(0, 1, n)) if kind == "star_filled" else 1 + r.normal(0, r.uniform(0.02, 0.08), n))
        return np.c_[np.cos(th), np.sin(th)] * rho[:, None] * 1.3
    if kind == "curve":
        t = r.beta(r.uniform(1.0, 2.2), r.uniform(1.0, 2.2), n)  # uneven density along the curve, but no gaps
        x = np.zeros((n, 2))
        for k in range(1, 4):
            a = r.normal(0, 1.2 / k**1.3, 2)
            x += np.c_[a[0] * np.cos(np.pi * k * t + r.uniform(0, 6)), a[1] * np.sin(np.pi * k * t + r.uniform(0, 6))]
        x += np.c_[3 * t, np.zeros(n)]
        thick = r.uniform(0.03, 0.2) * (1 + r.uniform(0, 1.5) * t)
        return x + r.normal(0, 1, (n, 2)) * thick[:, None]
    raise ValueError(kind)


FAMILIES = ["gaussian", "uniform_disk", "uniform_square", "heavy", "laplace", "skew", "core_halo", "unimodal_mix", "star_filled", "star_hollow", "curve"]


def _warp(x, r):
    """Random smooth bend: x + A tanh(W x + b), a couple of times, then a random stretch."""
    s = x.std() + 1e-9
    for _ in range(int(r.integers(1, 4))):
        W = r.normal(0, 1.0 / s, (2, 2))
        A = r.normal(0, 0.35 * s, (2, 2))
        x = x + np.tanh(x @ W.T + r.normal(0, 1, 2)) @ A.T
    return x @ np.diag([1, r.uniform(0.4, 1)]) @ _rot(r.uniform(0, np.pi)).T


def single(n, r, family=None, families=None):
    pool = families or FAMILIES
    fam = family or pool[r.integers(len(pool))]
    x = _base(fam, n, r)
    if r.random() < 0.6:
        x = _warp(x, r)
    return x


# ---------- multi-cluster: pieces from the same generator, pulled apart ----------


def _gap_place(pieces, r):
    """Place pieces so every pair has a clear empty gap between them."""
    placed = []
    for p in pieces:
        p = (p - p.mean(0)) / (np.sqrt((p - p.mean(0)) ** 2).mean() * 2 + 1e-9)
        gap = r.uniform(0.35, 1.5)
        spread = 1.5 + 1.2 * len(pieces)
        for _ in range(200):
            c = r.uniform(-spread, spread, 2)
            q = p + c
            if all(np.min(np.linalg.norm(q[::4, None] - o[None, ::4], axis=-1)) > gap for o in placed):
                break
            spread *= 1.03
        placed.append(q)
    return placed


def multi(n, r, families=None):
    k = int(r.integers(2, 6))
    w = r.dirichlet(np.full(k, 2.0))
    sizes = np.maximum(12, (w * n).astype(int))
    sizes[0] += n - sizes.sum()
    if sizes[0] < 12:
        sizes = np.full(k, n // k)
        sizes[0] += n - sizes.sum()
    pieces = _gap_place([single(int(s), r, families=families) for s in sizes], r)
    return np.concatenate(pieces), np.concatenate([np.full(len(p), i) for i, p in enumerate(pieces)])


def two_far_gaussians(n, r):
    m = int(np.clip(round(r.uniform(0.2, 0.8) * n), 10, n - 10))
    d = r.uniform(3.5, 8.0)
    x = np.concatenate([r.normal(0, 1, (m, 2)), r.normal(0, 1, (n - m, 2)) * r.uniform(0.6, 1.4) + np.array([d, 0])])
    return x, np.r_[np.zeros(m, int), np.ones(n - m, int)]


def sample(n, r, families=None):
    """One training dataset -> (points, per-point labels, has_structure).
    `families` restricts the single-cluster shapes (for leave-one-family-out)."""
    if r.random() < 0.5:
        x, y, t = single(n, r, families=families), np.zeros(n, int), 0
    else:
        u = r.random()
        if u < 0.55:
            x, y = multi(n, r, families=families)
        elif u < 0.7:
            x, y = two_far_gaussians(n, r)
        elif u < 0.85:
            x, y = classic(n, r)
        else:
            x, y = scene(n, r, k=int(r.integers(2, 7)))
        t = 1
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    p = r.permutation(n)
    return normalize(x[p]).astype(np.float32), y[p], t


# ---------- held-out single clusters: mechanisms the prior never uses ----------


def rose(n, r):
    k = int(r.choice([2, 3, 4]))
    th = r.uniform(0, 2 * np.pi, n)
    rad = np.cos(k * th) + r.normal(0, 0.04, n)
    return np.c_[np.cos(th), np.sin(th)] * rad[:, None]


def gasket(n, r):
    v = np.array([[0, 1.0], [-0.87, -0.5], [0.87, -0.5]])
    p, out = np.zeros(2), []
    for i in range(n + 20):
        p = (p + v[r.integers(3)]) / 2
        if i >= 20:
            out.append(p.copy())
    return np.array(out) + r.normal(0, 0.01, (n, 2))


def letter_s(n, r):
    t = r.uniform(0, 1, n)
    th = np.where(t < 0.5, np.pi * (0.5 + 3 * t), np.pi * (0.5 - 3 * (t - 0.5)))
    cy = np.where(t < 0.5, 0.5, -0.5)
    return np.c_[0.5 * np.cos(th), cy + 0.5 * np.sin(th)] + r.normal(0, 0.04, (n, 2))


def plateau_core(n, r):
    m = n // 2
    return np.concatenate([r.uniform(-1.5, 1.5, (m, 2)), r.normal(0, 0.25, (n - m, 2))])


def gradient_annulus(n, r):
    th = 2 * np.pi * r.beta(0.7, 1.6, n)
    rad = r.uniform(0.8, 1.2, n)
    return np.c_[np.cos(th), np.sin(th)] * rad[:, None]


def square_with_hole(n, r):
    pts = []
    while len(pts) < n:
        p = r.uniform(-1, 1, 2)
        if np.abs(p).max() > 0.5:
            pts.append(p)
    return np.array(pts)


def swiss_roll(n, r):
    t = 1.5 * np.pi * (1 + 2 * r.uniform(0, 1, n) ** 0.7)
    return np.c_[t * np.cos(t), t * np.sin(t)] / 10 + r.normal(0, 0.12, (n, 2))


def zigzag(n, r):
    t = r.uniform(0, 4, n)
    return np.c_[t, np.abs((t % 2) - 1)] + r.normal(0, 0.05, (n, 2))


HELDOUT2_NULLS = {
    "Rose curve": rose,
    "Sierpinski gasket": gasket,
    "Letter S": letter_s,
    "Core on a plateau": plateau_core,
    "Annulus, uneven density": gradient_annulus,
    "Square with a hole": square_with_hole,
    "Thick Swiss roll": swiss_roll,
    "Zigzag": zigzag,
}


def heldout2_multi(n, r):
    fams = list(HELDOUT2_NULLS.values())
    k = int(r.integers(2, 5))
    sizes = np.full(k, n // k)
    sizes[0] += n - sizes.sum()
    pieces = _gap_place([fams[r.integers(len(fams))](int(s), r) for s in sizes], r)
    return np.concatenate(pieces)

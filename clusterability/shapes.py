"""Datasets for the clusterability study.

NULL datasets contain exactly ONE cluster (no real grouping), in many shapes.
ALT datasets contain two or more clusters.

The null families are split in two:
  - TRAIN_NULLS: shapes the learned test is allowed to see during training
  - HELDOUT_NULLS: shapes it never sees (the honest test)
Classic tests are not trained at all, so every family is "unseen" for them.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
from data import _prim, _rot, classic, normalize, scene  # noqa: E402


def _single(kind):
    return lambda n, r: _prim(kind, n, r)


def uniform_square(n, r):
    return r.uniform(-1, 1, (n, 2)) * np.array([1, r.uniform(0.3, 1)])


def uniform_disk(n, r):
    t = r.uniform(0, 2 * np.pi, n)
    rad = np.sqrt(r.uniform(0, 1, n))
    return np.c_[np.cos(t), np.sin(t)] * rad[:, None]


def triangle_outline(n, r):
    v = np.array([[0, 1.0], [-0.87, -0.5], [0.87, -0.5]])
    e = r.integers(0, 3, n)
    t = r.uniform(0, 1, n)[:, None]
    return v[e] * (1 - t) + v[(e + 1) % 3] * t + r.normal(0, 0.03, (n, 2))


def student_t(n, r):
    return r.standard_t(2.5, (n, 2)) * 0.4


def skewed(n, r):
    return np.c_[r.lognormal(0, 0.6, n), r.normal(0, 0.5, n)]


def lshape(n, r):
    a = r.random(n) < 0.5
    x = np.where(a, r.uniform(0, 1, n), r.normal(0, 0.05, n))
    y = np.where(a, r.normal(0, 0.05, n), r.uniform(0, 1, n))
    return np.c_[x, y]


def density_arc(n, r):
    t = np.pi * r.beta(0.6, 2.5, n) * 1.6  # dense at one end, sparse at the other
    rad = 1 + r.normal(0, 0.06, n)
    return np.c_[np.cos(t), np.sin(t)] * rad[:, None]


def cross(n, r):
    arm = r.integers(0, 2, n)
    x = r.uniform(-1, 1, n)
    y = r.normal(0, 0.06, n)
    return np.where(arm[:, None] == 0, np.c_[x, y], np.c_[y, x])


TRAIN_NULLS = {
    "Gaussian blob": _single("blob"),
    "Stretched blob": _single("aniso"),
    "Arc": _single("arc"),
    "Ring": _single("ring"),
    "Line": _single("line"),
    "Wave": _single("wave"),
    "Spiral arm": _single("spiral"),
}
HELDOUT_NULLS = {
    "Uniform square": uniform_square,
    "Uniform disk": uniform_disk,
    "Triangle outline": triangle_outline,
    "Heavy-tailed (t)": student_t,
    "Skewed (log-normal)": skewed,
    "L-shape": lshape,
    "Cross": cross,
    "Uneven-density arc": density_arc,
}


def two_gaussians(delta):
    """Two equal round Gaussians (sd 1) whose centers are delta apart."""

    def f(n, r):
        m = n // 2
        a = r.normal(0, 1, (m, 2))
        b = r.normal(0, 1, (n - m, 2)) + np.array([delta, 0])
        return np.concatenate([a, b])

    return f


ALTS = {
    "Mixed scene, K=2..6": lambda n, r: scene(n, r, k=int(r.integers(2, 7)))[0],
    "Two moons": lambda n, r: classic(n, r, "moons")[0],
    "Concentric rings": lambda n, r: classic(n, r, "rings")[0],
    "Interlocking spirals": lambda n, r: classic(n, r, "spirals")[0],
}


def make(fn, n, r):
    """Generate, randomly rotate, shuffle and normalize (same as the model sees)."""
    x = fn(n, r) @ _rot(r.uniform(0, 2 * np.pi)).T
    return normalize(x[r.permutation(n)]).astype(np.float32)

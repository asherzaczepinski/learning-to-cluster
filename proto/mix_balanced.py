"""Balanced practice mix for the full experts model (Dec 20, Asher: "evenly distributed so it doesn't value one thing
it learned more than another"). Six families, one sixth each, each the home ground of a different expert:

  0 bells     overlapping Gaussian blobs, 2-20 groups, 8-16 dims                       (GMM expert)
  1 sphere    groups that differ by DIRECTION only, random lengths (like text/image embeddings)   (sphere expert)
  2 density   blobs of very different spreads + 0-15% background noise                 (shared-neighbour expert)
  3 tails     heavy-tailed blobs (Student t, 1.5-5 degrees of freedom)                 (graph expert)
  4 shapes    the old puzzles (rings, moons, spirals, ...)                              (shape transformer)
  5 real      real training-pool tables (train split), 2-20 classes                     (whoever is right)
Importing this module installs it as train_views.puzzle_batch.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_overlap as to  # noqa: E402
import train_views as tv  # noqa: E402
from convention import DMAX, _orth, _sizes  # noqa: E402

FAMILIES = ["bells", "sphere", "density", "tails", "shapes", "real"]
_POOL = None


def _pad(x, r):
    D = x.shape[1]
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    return out


def _centres(k, D, sep, r):
    c = [np.zeros(D)]
    for _ in range(4000):
        if len(c) == k:
            break
        v = r.normal(size=D) * sep * np.sqrt(k) / np.sqrt(D) * 1.4
        if all(np.linalg.norm(v - q) > sep for q in c):
            c.append(v)
    while len(c) < k:
        c.append(r.normal(size=D) * sep * 2)
    return c


def sphere(n, r, D, k):
    mus = r.normal(size=(k, D))
    mus /= np.linalg.norm(mus, axis=1, keepdims=True)
    s = r.uniform(0.3, 1.2) / np.sqrt(D)
    xs, ys = [], []
    for i, m in enumerate(_sizes(k, n, r)):
        v = mus[i] + r.normal(size=(m, D)) * s
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        xs.append(v * np.exp(r.normal(0, 0.5, (m, 1))))   # length carries no information
        ys.append(np.full(m, i))
    p = r.permutation(n)
    return _pad(np.concatenate(xs), r)[p], np.concatenate(ys)[p]


def density(n, r, D, k):
    frac = r.uniform(0, 0.15)
    nn_ = n - int(frac * n)
    c = _centres(k, D, r.uniform(2.0, 5.0), r)
    xs, ys = [], []
    for i, m in enumerate(_sizes(k, nn_, r)):
        xs.append(r.normal(size=(m, D)) * np.exp(r.normal(0, 0.8)) * 0.6 + c[i])
        ys.append(np.full(m, i))
    x = np.concatenate(xs)
    lo, hi = x.min(0), x.max(0)
    noise = r.uniform(lo, hi, (n - nn_, D))
    x = np.concatenate([x, noise])
    y = np.concatenate(ys + [np.full(n - nn_, -1)])
    p = r.permutation(n)
    return _pad(x, r)[p], y[p]


def tails(n, r, D, k):
    c = _centres(k, D, r.uniform(1.5, 4.5), r)
    df = r.uniform(1.5, 5.0)
    xs, ys = [], []
    for i, m in enumerate(_sizes(k, n, r)):
        A = r.normal(size=(D, D)) / np.sqrt(D) * r.uniform(0.2, 0.9) + np.eye(D) * r.uniform(0.4, 1.0)
        xs.append(np.clip(r.standard_t(df, (m, D)), -30, 30) @ A.T + c[i])
        ys.append(np.full(m, i))
    p = r.permutation(n)
    return _pad(np.concatenate(xs), r)[p], np.concatenate(ys)[p]


def family_batch(fam, bs, r):
    global _POOL
    if FAMILIES[fam] == "shapes":
        xp, yp, _, c = to.OLD_BATCH(bs, r)
        return xp, yp, xp, c
    D = int(r.choice([2, 4] + [8, 10, 12, 16] * 2)) if FAMILIES[fam] == "density" else int(r.choice([8, 10, 12, 12, 16, 16]))
    n = int(r.integers(256, 801))
    k = int(np.exp(r.uniform(np.log(2), np.log(20.99))))
    if FAMILIES[fam] == "real":
        if _POOL is None:
            from puzzles import load_pool

            _POOL = load_pool("train")
        got = []
        while len(got) < bs:
            try:
                got.append(to.real_puzzle(n, r, _POOL, D))
            except np.linalg.LinAlgError:
                pass
    else:
        gen = {"bells": to.many_blobs, "sphere": sphere, "density": density, "tails": tails}[FAMILIES[fam]]
        got = [gen(n, r, D, k) for _ in range(bs)]
    m = min(len(x) for x, _ in got)
    xp = np.stack([x[:m] for x, _ in got]).astype(np.float32)
    yp = np.stack([y[:m] for _, y in got])
    return xp, yp, xp, 1


def puzzle_batch(bs, r):
    return family_batch(int(r.integers(len(FAMILIES))), bs, r)


tv.puzzle_batch = puzzle_batch

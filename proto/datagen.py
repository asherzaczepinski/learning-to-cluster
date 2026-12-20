"""A puzzle generator steered by a DATA GENOME (Asher, Dec 20: "the data itself evolves to make better models").

Kinds of puzzle (the genome sets their shares):
  mix     - s1's own training mix (convention.sample: shapes, touching shapes, tiny clusters, ...; switch 0/1)
  gauss   - overlapping Gaussians, like real tabular classes (convention.gauss_mix; switch 1)
  many    - many small clusters (10 to many_kmax), the birch2 failure
  nested  - a dense core inside a sparser shell (+ sometimes a third blob), the "disk" failure
plus: which feature counts (D weights), a share of uniform background noise (labelled noise), and how much to stretch
the overlap of the Gaussians. Every puzzle comes back padded to 16 features and scaled like every other input.
"""

import numpy as np

from convention import gauss_mix, sample
from hd import DMAX, _orth

KINDS = ["mix", "gauss", "many", "nested"]
DCHOICES = [2, 3, 4, 6, 8, 12, 16]

BASE = {"kinds": {"mix": 1.0, "gauss": 0.0, "many": 0.0, "nested": 0.0},      # = s1's own recipe (the control)
        "dims": {2: 4.0, 3: 1.0, 4: 1.0, 6: 1.0, 8: 1.0, 12: 1.0, 16: 1.0},
        "noise": 0.0, "many_kmax": 30, "nested_ratio": 4.0}


def _finish(x, y, D, r):
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :D] = x @ _orth(D, D, r)
    p = r.permutation(len(x))
    return out[p], y[p]


def many(n, r, D, kmax):
    k = int(r.integers(10, max(11, kmax + 1)))
    sizes = np.maximum(3, (r.dirichlet(np.ones(k) * 2) * n).astype(int))
    sizes[0] += n - sizes.sum()
    sizes = np.maximum(sizes, 3)
    centers = r.uniform(-1, 1, size=(k, D)) * k ** (1 / max(D, 1))
    spread = r.uniform(0.04, 0.12) * k ** (1 / max(D, 1))
    xs = [r.normal(size=(s, D)) * spread * r.uniform(0.6, 1.4) + c for s, c in zip(sizes, centers)]
    y = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    return _finish(np.concatenate(xs)[:n], y[:n], D, r)


def nested(n, r, D, ratio):
    """Dense ball (radius 1) inside a shell (radius 1.15 to ~2.5) whose density is `ratio` times lower; maybe a blob."""
    third = r.random() < 0.4
    m3 = int(n * 0.2) if third else 0
    rin, rout = 1.0, r.uniform(1.8, 2.8)
    vol_in, vol_sh = rin ** D, rout ** D - (1.15 * rin) ** D
    share_in = 1 / (1 + vol_sh / (vol_in * ratio))
    n_in = max(10, int((n - m3) * share_in))
    n_sh = n - m3 - n_in

    def ball(m, a, b):
        u = r.normal(size=(m, D))
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
        rad = (r.uniform(a ** D, b ** D, size=m)) ** (1 / D)
        return u * rad[:, None]

    xs, ys = [ball(n_in, 0, rin), ball(n_sh, 1.15 * rin, rout)], [np.zeros(n_in, int), np.ones(n_sh, int)]
    if third:
        c = np.zeros(D)
        c[0] = rout + 1.5
        xs.append(r.normal(size=(m3, D)) * 0.4 + c), ys.append(np.full(m3, 2))
    return _finish(np.concatenate(xs), np.concatenate(ys), D, r)


def add_noise(x, y, frac, r):
    if frac <= 0:
        return x, y
    m = int(len(x) * frac)
    if m == 0:
        return x, y
    i = r.choice(len(x), m, replace=False)
    live = np.abs(x).sum(0) > 0
    lo, hi = x[:, live].min(0), x[:, live].max(0)
    x = x.copy()
    y = y.copy()
    x[np.ix_(i, np.where(live)[0])] = r.uniform(lo, hi, size=(m, live.sum()))
    y[i] = -1
    return x, y


def puzzle(n, r, g, D):
    w = np.array([g["kinds"][k] for k in KINDS], float)
    kind = KINDS[int(r.choice(len(KINDS), p=w / w.sum()))]
    if kind == "mix":
        c = int(r.random() < 0.5)
        x, y = sample(n, r, D, c)
    elif kind == "gauss":
        c = 1
        x, y = gauss_mix(n, r, D)
    elif kind == "many":
        c = 1
        x, y = many(n, r, D, int(g["many_kmax"]))
    else:
        c = 1
        x, y = nested(n, r, D, float(g["nested_ratio"]) * r.uniform(0.6, 1.5))
    x, y = add_noise(x, y, float(g["noise"]) * r.random(), r)
    return x, y, c


def batch(bs, r, g):
    dims = list(g["dims"])
    w = np.array([g["dims"][d] for d in dims], float)
    D = int(dims[int(r.choice(len(dims), p=w / w.sum()))])
    n = int(r.integers(128, 401))
    # one switch value per batch: draw it from the first puzzle's kind, then keep puzzles with the same switch
    xs, ys, cs = [], [], []
    while len(xs) < bs:
        x, y, c = puzzle(n, r, g, D)
        if cs and c != cs[0]:
            continue
        xs.append(x), ys.append(y), cs.append(c)
    m = min(len(x) for x in xs)
    out_x, out_y = [], []
    for x, y in zip(xs, ys):
        k = r.permutation(len(x))[:m]
        out_x.append(x[k]), out_y.append(y[k])
    return np.stack(out_x).astype(np.float32), np.stack(out_y), cs[0]

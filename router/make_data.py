"""Pre-compute training/test puzzles together with every expert's answer.

    ../.venv/bin/python make_data.py train 24000
    ../.venv/bin/python make_data.py test 60      # 60 per suite

Running 11 classic algorithms per puzzle is the slow part, so it's done once,
in parallel on all CPU cores, and saved to .npz files.
"""

import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import _prim, _rot, _sizes, classic, normalize, task  # noqa: E402
from experts import run_all  # noqa: E402

N = 200


def mixed(n, r):
    """One scene that needs DIFFERENT algorithms in different places:
    two moons (density-style) + round blobs of different spreads (k-means-style)
    + sometimes a ring around a blob."""
    parts = []
    m = classic(int(n * 0.36), r, "moons")
    parts.append((m[0] * 0.9, m[1]))
    nb = int(r.integers(1, 4))
    for _ in range(nb):
        parts.append((_prim("blob", int(n * 0.16), r) * r.uniform(0.4, 1.3), np.zeros(int(n * 0.16), int)))
    if r.random() < 0.5:
        k = n - sum(len(p[0]) for p in parts)
        ring = _prim("ring", k, r) * 1.1
        parts.append((ring, np.zeros(k, int)))
    else:
        k = n - sum(len(p[0]) for p in parts)
        parts.append((_prim("arc", k, r), np.zeros(k, int)))
    xs, ys, nxt, centers = [], [], 0, []
    spread = 2.2 + 0.6 * len(parts)
    for x, y in parts:
        for _ in range(60):
            c = r.uniform(-spread, spread, 2)
            if all(np.linalg.norm(c - q) > 3.0 for q in centers):
                break
        centers.append(c)
        xs.append(x @ _rot(r.uniform(0, 2 * np.pi)).T + c)
        ys.append(y + nxt)
        nxt = ys[-1].max() + 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    x, y = x[:n], y[:n]
    if len(x) < n:  # top up rounding gaps with the last part
        extra = n - len(x)
        x = np.concatenate([x, x[-extra:] + r.normal(0, 0.02, (extra, 2))])
        y = np.concatenate([y, y[-extra:]])
    p = r.permutation(n)
    return normalize(x[p]).astype(np.float32), y[p]


def mixed_hard(n, r):
    """Needs different algorithms in different places, and no single one can win:
    2-3 TOUCHING round blobs (k-means territory; density methods merge them),
    a pair of interleaved moons (density territory; k-means cuts them wrong),
    and sometimes a ring around a blob."""
    parts = []
    nb = int(r.integers(2, 4))
    sep = r.uniform(2.6, 3.4)  # touching but separable centers, in sd
    base = r.uniform(-1, 1, 2) * 2
    for j in range(nb):
        ang = 2 * np.pi * j / nb + r.uniform(-0.3, 0.3)
        m = int(n * 0.14)
        parts.append((r.normal(0, 1, (m, 2)) * 0.5 + base + sep * 0.5 * np.array([np.cos(ang), np.sin(ang)]), np.zeros(m, int)))
    mm, ml = classic(int(n * 0.34), r, "moons")
    parts.append((mm * 1.6, ml))
    k = n - sum(len(p[0]) for p in parts)
    if r.random() < 0.5:
        a = k // 2
        th = r.uniform(0, 2 * np.pi, k - a)
        ring = np.c_[np.cos(th), np.sin(th)] * 2.2 + r.normal(0, 0.08, (k - a, 2))
        parts.append((np.concatenate([r.normal(0, 0.35, (a, 2)), ring]), np.r_[np.zeros(a, int), np.ones(k - a, int)]))
    else:
        parts.append((_prim("blob", k, r) * 0.8, np.zeros(k, int)))
    xs, ys, nxt = [], [], 0
    offsets = [np.zeros(2), np.array([7.0, 0.5]), np.array([3.5, 6.5])]
    for (x, y), off in zip([(np.concatenate([p[0] for p in parts[:nb]]), np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts[:nb])]))] + parts[nb:], offsets):
        xs.append(x + off)
        ys.append(y + nxt)
        nxt = ys[-1].max() + 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    x, y = x[:n], y[:n]
    if len(x) < n:
        extra = n - len(x)
        x = np.concatenate([x, x[-extra:] + r.normal(0, 0.02, (extra, 2))])
        y = np.concatenate([y, y[-extra:]])
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    p = r.permutation(n)
    return normalize(x[p]).astype(np.float32), y[p]


def mixed_unseen(n, r):
    """Mixed scene built from pieces the router never trained on together:
    2-3 touching STRETCHED blobs at different angles, a pair of interlocking
    spirals, and a uniform square, with different spacing and scales."""
    parts = []
    nb = int(r.integers(2, 4))
    m = int(n * 0.13)
    base_ang = r.uniform(0, np.pi)
    for j in range(nb):
        a = r.normal(0, 1, (m, 2)) * np.array([0.9, 0.25])
        a = a @ _rot(base_ang + r.uniform(-0.4, 0.4)).T + np.array([0, (j - nb / 2) * r.uniform(0.75, 1.0)])
        parts.append((a, np.full(m, j)))
    blobs = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    sp, sl = classic(int(n * 0.36), r, "spirals")
    sq_n = n - len(blobs[0]) - len(sp)
    sq = (r.uniform(-0.8, 0.8, (sq_n, 2)), np.zeros(sq_n, int))
    groups = [blobs, (sp * 1.8, sl), sq]
    spacing = r.uniform(5.5, 8.0)
    offsets = [np.zeros(2), np.array([spacing, 0.3]), np.array([spacing / 2, spacing * 0.9])]
    order = r.permutation(3)
    xs, ys, nxt = [], [], 0
    for gi, off in zip(order, offsets):
        x, y = groups[gi]
        xs.append(x + off)
        ys.append(y + nxt)
        nxt = ys[-1].max() + 1
    x, y = np.concatenate(xs)[:n], np.concatenate(ys)[:n]
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    p = r.permutation(len(x))
    return normalize(x[p]).astype(np.float32), y[p]


def _region(kind, n, r):
    """One region of a varied mixed scene -> (points, labels 0..k-1)."""
    if kind == "touching_round":
        nb = int(r.integers(2, 4))
        m = n // nb
        sep = r.uniform(2.4, 3.4)
        xs = [r.normal(0, 0.5, (m, 2)) + sep * 0.5 * np.array([np.cos(2 * np.pi * j / nb), np.sin(2 * np.pi * j / nb)]) for j in range(nb)]
        return np.concatenate(xs), np.concatenate([np.full(m, j) for j in range(nb)])
    if kind == "moons":
        x, y = classic(n, r, "moons")
        return x * 1.6, y
    if kind == "ring_core":
        a = n // 2
        th = r.uniform(0, 2 * np.pi, n - a)
        ring = np.c_[np.cos(th), np.sin(th)] * r.uniform(1.8, 2.6) + r.normal(0, 0.08, (n - a, 2))
        return np.concatenate([r.normal(0, 0.35, (a, 2)), ring]), np.r_[np.zeros(a, int), np.ones(n - a, int)]
    if kind == "many_small":
        k = int(r.integers(4, 8))
        m = n // k
        c = r.uniform(-1.6, 1.6, (k, 2))
        return np.concatenate([r.normal(0, 0.12, (m, 2)) + c[j] for j in range(k)]), np.concatenate([np.full(m, j) for j in range(k)])
    if kind == "arcs":
        k = int(r.integers(2, 4))
        m = n // k
        xs = [_prim("arc", m, r) * (0.8 + 0.7 * j) for j in range(k)]  # nested arcs at different radii
        return np.concatenate(xs), np.concatenate([np.full(m, j) for j in range(k)])
    if kind == "waves":
        m = n // 2
        a = _prim("wave", m, r)
        return np.concatenate([a, a[:, ::-1] * 0 + a + np.array([0, r.uniform(0.6, 0.9)])]), np.r_[np.zeros(m, int), np.ones(m, int)]
    if kind == "big_blob":
        return r.normal(0, 0.8, (n, 2)), np.zeros(n, int)
    raise ValueError(kind)


TRAIN_REGIONS = ["touching_round", "moons", "ring_core", "many_small", "arcs", "waves", "big_blob"]


def mixed_varied(n, r):
    """2-4 regions, each a random kind (never the held-out test pieces:
    stretched touching blobs, spiral pairs, uniform squares), random scale/spacing."""
    k = int(r.integers(2, 5))
    sizes = np.full(k, n // k)
    sizes[0] += n - sizes.sum()
    xs, ys, nxt, centers = [], [], 0, []
    spread = 3.5 + 2.0 * k
    for s in sizes:
        x, y = _region(TRAIN_REGIONS[r.integers(len(TRAIN_REGIONS))], int(s), r)
        x = x @ _rot(r.uniform(0, 2 * np.pi)).T * r.uniform(0.7, 1.4)
        for _ in range(80):
            c = r.uniform(-spread, spread, 2)
            if all(np.linalg.norm(c - q) > r.uniform(5.0, 7.0) for q in centers):
                break
        centers.append(c)
        xs.append(x + c)
        ys.append(y + nxt)
        nxt = ys[-1].max() + 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) < n:
        e = n - len(x)
        x = np.concatenate([x, x[-e:] + r.normal(0, 0.02, (e, 2))])
        y = np.concatenate([y, y[-e:]])
    p = r.permutation(n)
    return normalize(x[p][:n]).astype(np.float32), y[p][:n]


def one(args):
    seed, mode = args
    r = np.random.default_rng(seed)
    if mode == "train_varied":
        u = r.random()
        x, y = mixed_varied(N, r) if u < 0.6 else mixed_hard(N, r) if u < 0.75 else task(N, r, "train")
        return x, y, run_all(x)
    if mode == "train":
        u = r.random()
        x, y = mixed(N, r) if u < 0.2 else mixed_hard(N, r) if u < 0.45 else task(N, r, "train")
    elif mode == "mixed":
        x, y = mixed(N, r)
    elif mode == "mixed_hard":
        x, y = mixed_hard(N, r)
    elif mode == "mixed_unseen":
        x, y = mixed_unseen(N, r)
    else:
        x, y = task(N, r, mode)
    return x, y, run_all(x)


def build(mode, count, base):
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(one, [(base + i, mode) for i in range(count)], chunksize=32)
    X, Y, E = (np.stack(z) for z in zip(*res))
    return X, Y.astype(np.int16), E


if __name__ == "__main__":
    what = sys.argv[1]
    count = int(sys.argv[2])
    if what in ("train", "train_varied"):
        X, Y, E = build(what, count, 1_000_000 if what == "train" else 3_000_000)
        out = sys.argv[3] if len(sys.argv) > 3 else "train.npz"
        np.savez_compressed(os.path.join(HERE, out), X=X, Y=Y, E=E)
        print("saved", out, X.shape, E.shape)
    elif what == "unseen":
        X, Y, E = build("mixed_unseen", count, 7_000_000)
        np.savez_compressed(os.path.join(HERE, "test_unseen.npz"), mixed_unseen_X=X, mixed_unseen_Y=Y, mixed_unseen_E=E)
        print("saved test_unseen.npz", X.shape)
    else:
        suites = ["mixed_hard", "mixed", "scenes", "noisy", "moons", "rings", "spirals", "unseen"]
        out = {}
        for s_i, s in enumerate(suites):
            X, Y, E = build(s, count, 5_000_000 + 10_000 * s_i)
            out[f"{s}_X"], out[f"{s}_Y"], out[f"{s}_E"] = X, Y, E
            print("suite", s, X.shape, flush=True)
        name = sys.argv[3] if len(sys.argv) > 3 else "test.npz"
        np.savez_compressed(os.path.join(HERE, name), **out)
        print("saved", name)

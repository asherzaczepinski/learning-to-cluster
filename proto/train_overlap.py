"""Fine-tune the main model (ckpt_vbig_control_q2.pt) on a new practice mix (Dec 20, after the collapse check).

The collapse check (collapse_log.txt) showed the model puts 80-100% of real embedding points into 1-2 groups: it
learned "a group has empty space around it", and real classes overlap. New mix, same model, same training loop as
train_views.py --control:
  50%  overlapping Gaussian blobs, 8-16 dims, 5-20 groups, uneven sizes, centre spacing 0.8-3.5 sd (heavy overlap)
  30%  the old puzzles (shapes + 15% Gaussians), so the shape skill is kept
  20%  real training-pool tables (realpool, train split only), 2-20 classes, 8-16 dims
The control model needs no full-data view, so only the labelled sample is generated.

    python train_overlap.py --init ckpt_vbig_control_q2.pt --out ckpt_overlap.pt --minutes 240 --control
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
import train_views as tv  # noqa: E402
from convention import DMAX, _orth, _sizes  # noqa: E402

OLD_BATCH = tv.puzzle_batch
_POOL = None


def many_blobs(n, r, D, k):
    sizes = _sizes(k, n, r)
    sep = r.uniform(0.8, 3.5)
    centers = [np.zeros(D)]
    for _ in range(4000):
        if len(centers) == k:
            break
        c = r.normal(size=D) * sep * np.sqrt(k) / np.sqrt(D) * 1.4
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


def real_puzzle(n, r, pool, D):
    name, X, y = pool[r.integers(len(pool))]
    ok = np.where(np.bincount(y) >= 15)[0]
    k = int(r.integers(2, min(20, len(ok)) + 1))
    cls = r.choice(ok, k, replace=False)
    sizes = np.maximum(8, (r.dirichlet(np.full(k, 2.0)) * n).astype(int))
    idx = np.concatenate([r.choice(np.where(y == c)[0], min(s, int((y == c).sum())), replace=False) for c, s in zip(cls, sizes)])
    if len(idx) < n:
        idx = np.concatenate([idx, r.choice(np.where(np.isin(y, cls))[0], n - len(idx), replace=True)])
    idx = r.permutation(idx)[:n]
    xs = np.nan_to_num(X[idx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    xs = xs - xs.mean(0)
    D = int(min(D, xs.shape[1]))
    u, s, _ = np.linalg.svd(xs, full_matrices=False)
    xs = u[:, :D] * s[:D]
    xs = (xs - xs.mean(0)) / (xs.std() + 1e-9)
    out = np.zeros((n, DMAX), np.float32)
    out[:, :D] = xs
    return out, np.unique(y[idx], return_inverse=True)[1]


def puzzle_batch(bs, r):
    global _POOL
    u = r.random()
    if u < 0.3:
        xp, yp, _, c = OLD_BATCH(bs, r)
        return xp, yp, xp, c
    D = int(r.choice([8, 10, 12, 12, 16, 16]))
    n = int(r.integers(256, 801))
    if u < 0.8:
        k = int(np.exp(r.uniform(np.log(5), np.log(20.99))))
        got = [many_blobs(n, r, D, k) for _ in range(bs)]
    else:
        if _POOL is None:
            from puzzles import load_pool

            _POOL = load_pool("train")
        got = []
        while len(got) < bs:   # a few pool tables have bad values (SVD fails): skip that draw
            try:
                got.append(real_puzzle(n, r, _POOL, D))
            except np.linalg.LinAlgError:
                pass
    m = min(len(x) for x, _ in got)
    xp = np.stack([x[:m] for x, _ in got])
    yp = np.stack([y[:m] for _, y in got])
    return xp, yp, xp, 1


tv.puzzle_batch = puzzle_batch

if __name__ == "__main__":
    tv.main()

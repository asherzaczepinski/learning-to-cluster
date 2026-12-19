"""Exploration (NOT pre-registered; nothing here is a claim). Cache the model's TTA pair/noise probabilities
for development data, so decoders can be tried instantly.

Groups: dev (the 71 dev datasets, final/subsamples_dev.npz) and gmix (fresh synthetic Gaussian mixtures,
made here: 2-6 clusters, unequal sizes, random covariances, varying overlap, D in 2/3/5/10/16).
The final test groups are NOT used for exploration.

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python cache.py <ckpt> <tta> [groups...]
"""

import json
import os
import sys

import torch  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final"))
sys.path.insert(0, os.path.join(ROOT, "proto"))


def make_gmix(seed=20261219, n_sets=60):
    r = np.random.default_rng(seed)
    meta, arrays = [], {}
    for i in range(n_sets):
        D = int(r.choice([2, 3, 5, 10, 16]))
        k = int(r.integers(2, 7))
        sep = r.uniform(1.5, 5.0)  # centre spread in units of cluster sd: small = heavy overlap
        n = 400
        w = r.dirichlet(np.ones(k) * 2)
        w = np.maximum(w, 0.05)
        w /= w.sum()
        C = r.normal(size=(k, D)) * sep
        As = []
        for c in range(k):
            A = np.eye(D) + 0.5 * r.normal(size=(D, D)) * r.uniform(0, 1)
            As.append(A * r.uniform(0.5, 1.5))
        for j in range(3):  # 3 "subsamples" = 3 independent draws of the same mixture, like the real protocol
            y = r.choice(k, n, p=w)
            y[:k] = np.arange(k)
            x = np.zeros((n, D))
            for c in range(k):
                m = y == c
                x[m] = C[c] + r.normal(size=(m.sum(), D)) @ As[c].T
            arrays[f"x{i}_{j}"] = (x - x.mean(0)) / (x.std() + 1e-12)
            arrays[f"y{i}_{j}"] = y.copy()
        meta.append({"file": f"gmix{i}", "name": f"gmix{i} k{k} sep{sep:.1f} ({D}-D)", "D": D, "n": n})
    np.savez_compressed(os.path.join(ROOT, "final", "subsamples_gmix.npz"), meta=json.dumps(meta), **arrays)


def main():
    ckpt, tta = sys.argv[1], int(sys.argv[2])
    groups = sys.argv[3:] or ["dev", "gmix"]
    if "gmix" in groups and not os.path.exists(os.path.join(ROOT, "final", "subsamples_gmix.npz")):
        make_gmix()
    from run import Ours, load

    o = Ours(ckpt, tta)
    for g in groups:
        out = {}
        for i, (m, subs) in enumerate(load(g)):
            for j, (x, y) in enumerate(subs):
                P, nz = o.probs(x)
                out[f"P{i}_{j}"] = P.astype(np.float16)
                out[f"n{i}_{j}"] = nz.astype(np.float16)
        tag = os.path.basename(ckpt).replace(".pt", "")
        np.savez_compressed(os.path.join(HERE, f"cache_{g}_{tag}_t{tta}.npz"), **out)
        print("cached", g, tag, tta, flush=True)


if __name__ == "__main__":
    main()

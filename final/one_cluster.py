"""Capability test: can a method say "there is only ONE cluster here"?

Most clusterers always return >= 2 groups (TabClustPFN predicts K in 2..10; k-means/spectral need K) or
split a single blob. Two kinds of data, fresh seeds, never used before:
  ONE:  a single cluster -- synthetic single shapes in 2/3/5/10/16-D (Gaussian, uniform ball, heavy-tailed,
        curved 2-D shapes tilted into D-D), and REAL single classes: one class of a held-out OpenML dataset
        that passes the "one connected piece" check (realpool/puzzles.py), never trained on;
  MANY: clearly separated clusters (2-8 Gaussian blobs with gaps), so a method cannot win by always saying 1.
Score: share of ONE datasets called one cluster (noise points ignored), share of MANY datasets called >= 2,
and their average (balanced accuracy).

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python one_cluster.py
"""

import json
import os
import sys

import torch  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "realpool", "final"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from run import Ours  # noqa: E402

N = 300


def single_synth(r, D):
    kind = r.integers(4)
    if kind == 0:
        x = r.normal(size=(N, D)) @ (np.eye(D) + 0.6 * r.normal(size=(D, D)))
    elif kind == 1:
        v = r.normal(size=(N, D))
        x = v / np.linalg.norm(v, axis=1, keepdims=True) * r.random((N, 1)) ** (1 / D)
    elif kind == 2:
        x = r.standard_t(3, size=(N, D))
    else:  # a curved 2-D shape (banana / arc), tilted into D-D with a little noise
        t = r.uniform(-1.2, 1.2, N)
        z = np.c_[t, 0.6 * t**2 + r.normal(0, 0.18, N)]
        Q = np.linalg.qr(r.normal(size=(D, D)))[0][:, :2] if D > 2 else np.eye(2)
        x = z @ Q.T + (r.normal(0, 0.05, (N, D)) if D > 2 else 0)
    return x


def many_synth(r, D):
    k = int(r.integers(2, 9))
    c = r.normal(size=(k, D)) * 6
    while min(np.linalg.norm(c[i] - c[j]) for i in range(k) for j in range(i)) < 5:
        c = r.normal(size=(k, D)) * 6
    y = r.integers(k, size=N)
    y[:k] = np.arange(k)
    return c[y] + r.normal(size=(N, D))


def real_singles(r, want=60):
    from puzzles import is_clean, load_pool

    pool = load_pool("heldout")
    out = []
    tries = 0
    while len(out) < want and tries < 5000:
        tries += 1
        name, X, y = pool[r.integers(len(pool))]
        cls = r.choice(np.unique(y))
        pts = X[y == cls]
        if len(pts) < 150:
            continue
        pts = pts[r.choice(len(pts), min(N, len(pts)), replace=False)]
        D = int(min(r.choice([2, 3, 5, 10, 16]), pts.shape[1]))
        p = pts - pts.mean(0)
        u, s, _ = np.linalg.svd(p, full_matrices=False)
        x = u[:, :D] * s[:D]
        if is_clean(x, np.zeros(len(x), int)):  # one connected piece in the space the methods see
            out.append((f"{name} class {cls}", x))
    return out


def n_clusters(lab):
    lab = np.asarray(lab)
    return len(set(lab[lab >= 0].tolist()))


def main():
    from sklearn.cluster import HDBSCAN
    from sklearn.mixture import GaussianMixture

    def gmm_bic_k(x):
        best, kb = np.inf, 1
        for k in range(1, 11):
            try:
                b = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x).bic(x)
            except ValueError:
                continue
            if b < best:
                best, kb = b, k
        return kb

    models = json.loads(os.environ.get("MODELS", '{"Switch s1": ["ckpt_conv_s1.pt", 1]}'))
    ours = {lab: Ours(ck, tta) for lab, (ck, tta) in models.items()}
    meth = {lab: (lambda o: lambda x: n_clusters(o.auto(x)))(o) for lab, o in ours.items()}
    meth["HDBSCAN (default)"] = lambda x: n_clusters(HDBSCAN(min_cluster_size=10).fit_predict(x))
    meth["GMM + BIC"] = gmm_bic_k
    r = np.random.default_rng(20261218)
    one = [("synthetic", single_synth(r, D)) for D in (2, 3, 5, 10, 16) for _ in range(24)]
    one += [("real", x) for _, x in real_singles(r)]
    many = [many_synth(r, D) for D in (2, 3, 5, 10, 16) for _ in range(24)]

    def z(x):
        return (x - x.mean(0)) / (x.std() + 1e-12)

    res = {}
    for m, f in meth.items():
        ks = [f(z(x)) for _, x in one]
        syn = np.mean([k <= 1 for (src, _), k in zip(one, ks) if src == "synthetic"])
        real = np.mean([k <= 1 for (src, _), k in zip(one, ks) if src == "real"])
        mk = np.mean([f(z(x)) >= 2 for x in many])
        res[m] = {"one: synthetic": float(syn), "one: real": float(real), "many: says >= 2": float(mk), "balanced": float((np.mean([syn, real]) + mk) / 2)}
        print(m, res[m], flush=True)
    res["_counts"] = {"one synthetic": sum(s == "synthetic" for s, _ in one), "one real": sum(s == "real" for s, _ in one), "many": len(many)}
    res["_note"] = "TabClustPFN predicts K in 2..10 and Cluster-PFN/k-means/spectral/Genie need or assume K >= 2: they cannot say one."
    json.dump(res, open(os.path.join(HERE, "one_cluster.json"), "w"), indent=1)
    L = ["| Method | Single cluster, synthetic | Single cluster, real | Several clusters: says >= 2 | Balanced |", "|---|---:|---:|---:|---:|"]
    for m, v in res.items():
        if not m.startswith("_"):
            L.append(f"| {m} | {v['one: synthetic']:.0%} | {v['one: real']:.0%} | {v['many: says >= 2']:.0%} | {v['balanced']:.0%} |")
    open(os.path.join(HERE, "one_cluster.md"), "w").write("\n".join(L) + f"\n\n{res['_counts']}; {res['_note']}\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

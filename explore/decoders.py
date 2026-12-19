"""Exploration: different ways to turn the cached pair probabilities P into clusters.

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python decoders.py <cache tag, e.g. ckpt_conv_s1_t8>
"""

import json
import os
import sys
import warnings

import torch  # noqa: F401
import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final"))
from run import load  # noqa: E402


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], np.asarray(lab)[k])


def avglink(P, t=0.5, linkage="average", noise=None):
    lab = np.full(len(P), -1)
    keep = np.arange(len(P)) if noise is None else np.where(~noise)[0]
    if len(keep) < 2:
        lab[keep] = 0
        return lab
    D = 1 - (P[np.ix_(keep, keep)] + P[np.ix_(keep, keep)].T) / 2
    np.fill_diagonal(D, 0)
    lab[keep] = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=linkage, distance_threshold=1 - t).fit_predict(D)
    return lab


def cut_k(P, k):
    if k < 2:
        return np.zeros(len(P), int)
    D = 1 - (P + P.T) / 2
    np.fill_diagonal(D, 0)
    return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)


def W_of(P):
    """log-odds weights: + for 'same', - for 'different'."""
    Q = np.clip((P + P.T) / 2, 1e-4, 1 - 1e-4)
    W = np.log(Q / (1 - Q))
    np.fill_diagonal(W, 0)
    return W


def score(W, lab):
    """pairwise log-likelihood (up to a constant) of a partition under P: sum of W over same-cluster pairs."""
    lab = np.asarray(lab).copy()
    lab[lab < 0] = np.arange(-1, -1 - (lab < 0).sum(), -1)  # noise points = singletons
    S = lab[:, None] == lab[None]
    return float(W[S].sum())


def refine(W, lab, sweeps=5):
    """local moves: put each point in the cluster (or a new one) that raises the score most."""
    lab = np.asarray(lab).copy()
    lab[lab < 0] = lab.max() + 1 + np.arange((lab < 0).sum())
    lab = np.unique(lab, return_inverse=True)[1]
    for _ in range(sweeps):
        moved = 0
        K = lab.max() + 1
        M = np.zeros((len(lab), K + 1))
        M[:, :K] = W @ np.eye(K)[lab]  # gain of point i joining cluster c (sum of W to c's members)
        for i in np.random.default_rng(0).permutation(len(lab)):
            g = W[i] @ (lab[:, None] == np.arange(lab.max() + 2)[None])
            g[lab[i]] -= W[i, i]
            g[-1] = 0.0  # a new singleton cluster
            c = int(np.argmax(g))
            if c != lab[i] and g[c] > g[lab[i]] + 1e-9:
                lab[i] = c
                moved += 1
        lab = np.unique(lab, return_inverse=True)[1]
        if not moved:
            break
    return lab


def gmm_bic(x, kmax=10):
    best, lab = np.inf, np.zeros(len(x), int)
    for k in range(1, kmax + 1):
        try:
            g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x)
        except ValueError:
            continue
        b = g.bic(x)
        if b < best:
            best, lab = b, g.predict(x)
    return lab


def candidates(x, P, nz):
    c = {f"avg t={t}": avglink(P, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7)}
    for k in range(1, 11):
        c[f"cut k={k}"] = cut_k(P, k)
    c["HDBSCAN"] = HDBSCAN(min_cluster_size=10).fit_predict(x)
    for k in range(2, 9):
        c[f"gmm k={k}"] = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x).predict(x) if len(x) > k else np.zeros(len(x), int)
        c[f"km k={k}"] = KMeans(k, n_init=4, random_state=0).fit_predict(x)
    return c


def main():
    tag = sys.argv[1]
    res = {}
    for g in ("dev", "gmix"):
        cache = np.load(os.path.join(HERE, f"cache_{g}_{tag}.npz"))
        rows = {}
        for i, (m, subs) in enumerate(load(g)):
            rec = {}
            for j, (x, y) in enumerate(subs):
                P, nz = cache[f"P{i}_{j}"].astype(float), cache[f"n{i}_{j}"].astype(float)
                W = W_of(P)
                base = avglink(P, 0.5, noise=nz > 0.5)
                out = {"base (avg 0.5 + noise)": base, "avg 0.5, no noise": avglink(P, 0.5)}
                for lk in ("complete", "single"):
                    out[f"{lk} 0.5"] = avglink(P, 0.5, lk)
                cand = candidates(x, P, nz)
                out.update({k: v for k, v in cand.items() if k.startswith("avg t=")})
                out["refine(base)"] = refine(W, base)
                best = max(cand, key=lambda k: score(W, cand[k]))
                out["P-judge: best of all candidates"] = cand[best]
                out["P-judge then refine"] = refine(W, cand[best])
                ours = {k: v for k, v in cand.items() if k.startswith(("avg", "cut"))}
                out["P-judge: own cuts only"] = ours[max(ours, key=lambda k: score(W, ours[k]))]
                out["HDBSCAN"] = cand["HDBSCAN"]
                out["GMM + BIC"] = gmm_bic(x)
                for k, v in out.items():
                    rec.setdefault(k, []).append(ari(y, v))
            rows[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
            print(g, i, flush=True) if i % 20 == 0 else None
        names = sorted(rows)
        meths = list(rows[names[0]])
        if g == "dev":
            two = [n for n in names if n.endswith("(2-D)")]
            hi = [n for n in names if not n.endswith("(2-D)")]
            sc = {k: (np.mean([rows[n][k] for n in two]), np.mean([rows[n][k] for n in hi])) for k in meths}
            res[g] = {k: {"score": (a + b) / 2, "2-D": a, "hi-D": b} for k, (a, b) in sc.items()}
        else:
            res[g] = {k: {"score": float(np.mean([rows[n][k] for n in names]))} for k in meths}
        json.dump(rows, open(os.path.join(HERE, f"rows_{g}_{tag}.json"), "w"), indent=1)
    meths = list(res["dev"])
    print(f"\n{'decoder':<36}{'dev':>7}{'2-D':>7}{'hi-D':>7}{'gmix':>7}")
    for k in sorted(meths, key=lambda k: -res["dev"][k]["score"]):
        d = res["dev"][k]
        print(f"{k:<36}{d['score']:7.3f}{d['2-D']:7.3f}{d['hi-D']:7.3f}{res['gmix'][k]['score']:7.3f}")
    json.dump(res, open(os.path.join(HERE, f"decoders_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

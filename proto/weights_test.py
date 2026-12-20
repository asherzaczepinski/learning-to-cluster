"""Asher (Dec 20): shift the ensemble's vote split for EACH dataset. Start from a guess and step to better splits.

Uses evolve.py's cache (every model's pair probabilities on every dev sample, 400 points, 8 rotated views).
Search = coordinate descent on the vote weights (each step tries doubling, halving or dropping one model's share,
keeps the best), 3 passes, starting from the second test's split (big 50%, the six s1-family models 50%).
Two scores to climb:
  ORACLE     - true accuracy (uses the answer key: the ceiling, what a perfect chooser could reach)
  STABILITY  - no answer key: cluster two independent 400-point samples with the same split, spread each to all
               points, and score how much the two labelings agree (a good grouping does not change with the sample)
Reported on every dev dataset: fixed split, stability-descended split, oracle-descended split.

    python weights_test.py
"""

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "results", "evolve_cache")
_META = None


def _init(meta):
    global _META
    _META = meta


def labels(z, w, x):
    """weighted pair probabilities of one cached sample -> labels of ALL points (nearest sampled point)."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.neighbors import KNeighborsClassifier

    tot = sum(w.values())
    P = sum(v * z[f"{m}|8#P"].astype(np.float32) for m, v in w.items() if v > 0) / tot
    N = sum(v * z[f"{m}|8#N"].astype(np.float32) for m, v in w.items() if v > 0) / tot
    i = z["idx"]
    keep = np.where(N < 0.5)[0]
    lab = np.full(len(i), -1)
    if len(keep) == 1:
        lab[keep] = 0
    elif len(keep) > 1:
        D = 1 - (P[np.ix_(keep, keep)] + P[np.ix_(keep, keep)].T) / 2
        np.fill_diagonal(D, 0)
        lab[keep] = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.5).fit_predict(D)
    k = lab >= 0
    return KNeighborsClassifier(1).fit(x[i][k], lab[k]).predict(x) if k.any() else np.zeros(len(x), int)


def one(name):
    from sklearn.metrics import adjusted_rand_score

    e = _META["datasets"][name]
    pool = _META["pool"]
    x = np.load(os.path.join(CACHE, e["x"]))
    y = np.array(e["y"])
    zs = [np.load(os.path.join(CACHE, e["samples"][f"400_{s}"])) for s in (0, 1)]
    m = y >= 0

    def evaluate(w):
        labs = [labels(z, w, x) for z in zs]
        acc = float(np.mean([adjusted_rand_score(y[m], lb[m]) for lb in labs])) if m.any() else 0.0
        stab = float(adjusted_rand_score(labs[0], labs[1]))
        return acc, stab

    fam6 = ["s1", "gauss", "ab_control", "ens1", "ens2", "ens3"]
    start = {mm: (0.5 if mm == "big" else (0.5 / 6 if mm in fam6 else 0.0)) for mm in pool}
    out = {"fixed split": evaluate(start)[0]}
    for target in ("stability", "oracle"):
        w, best = dict(start), evaluate(start)
        score = lambda r: r[1] if target == "stability" else r[0]  # noqa: E731
        for _ in range(3):
            improved = False
            for mm in pool:
                for cand in ({**w, mm: w[mm] * 2 if w[mm] > 0 else 0.25}, {**w, mm: w[mm] / 2}, {**w, mm: 0.0}):
                    if sum(cand.values()) <= 0:
                        continue
                    r = evaluate(cand)
                    if score(r) > score(best) + 1e-9:
                        w, best, improved = cand, r, True
            if not improved:
                break
        out[f"{target}-descended split"] = best[0]
        out[f"{target} weights"] = {k: round(v / sum(w.values()), 3) for k, v in w.items() if v > 0}
    return name, out


def main():
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    with Pool(20, initializer=_init, initargs=(meta,)) as p:
        res = dict(p.map(one, list(meta["datasets"])))
    keys = ["fixed split", "stability-descended split", "oracle-descended split"]
    L = ["# Asher: shift the ensemble's vote split per dataset (DEV data, 400 points, 8 views, cached answers)", "",
         f"Pool: {', '.join(meta['pool'])}. Start: big 50% + six s1-family models 50% (the second test's split).",
         "Coordinate descent, 3 passes. Stability = agreement between two independent samples (no answer key).", "",
         "| Split | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    d2 = np.array([v["stability-descended split"] - v["fixed split"] for n, v in res.items() if n.endswith("(2-D)")])
    dh = np.array([v["stability-descended split"] - v["fixed split"] for n, v in res.items() if not n.endswith("(2-D)")])
    bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
    L.append(f"\nStability-descended minus fixed: {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    open(os.path.join(HERE, "results", "weights_test.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "weights_test.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

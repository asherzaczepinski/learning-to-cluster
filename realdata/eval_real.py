"""Real benchmark: Gagolewski's clustering benchmark battery (2-D sets).
M. Gagolewski, "A framework for benchmarking clustering algorithms", SoftwareX 2022,
https://clustering-benchmarks.gagolewski.com (data: github.com/gagolews/clustering-data-v1).

Each dataset is subsampled to 400 points (3 different random subsamples; every
method sees the same ones) because the models trained on up to ~400 points.
Label 0 in the files means noise; ARI is computed on non-noise points.

    ../.venv/bin/python eval_real.py
"""

import gzip
import json
import os
import sys
import warnings

import torch  # noqa: F401  (load before scipy/sklearn: avoids a macOS OpenMP crash)
import numpy as np
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoom"))
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from eval_zoom import dip_split  # noqa: E402
from zoom import Zoomer  # noqa: E402

warnings.filterwarnings("ignore")
N, SUBS = 400, 3


def load_all():
    out = {}
    d = os.path.join(HERE, "data")
    for f in sorted(os.listdir(d)):
        if not f.endswith(".data.gz"):
            continue
        name = f[: -len(".data.gz")]
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, name + ".labels0.gz")), dtype=int)
        if x.shape[1] != 2:
            continue
        out[name] = (x, y - 1)  # 0 (noise) -> -1, clusters -> 0..k-1
    return out


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def main(v2=False):
    import copy

    data = load_all()
    print(f"{len(data)} two-dimensional datasets", flush=True)
    fr = json.load(open(os.path.join(HERE, "..", "zoom", "results", "fragments.json")))
    Z = Zoomer()
    Zc = copy.copy(Z)
    Zc.tau_sure = fr["fragment_calibrated_sure_threshold"]
    if v2:
        Z2 = Zoomer(clusterer="ckpt2.pt")
        Z2.tau_sure = fr["fragment_calibrated_sure_threshold"]

    def spectral(x, k):
        if k < 2:
            return np.zeros(len(x), int)
        return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x)

    M = {}
    if v2:
        M["One pass, clusterer v2"] = lambda x, k: Z2.flat(x)
        M["Zoom-in, clusterer v2, split only"] = lambda x, k: Z2.cluster(x, merge=False)[0]
        M["Zoom-in, clusterer v2, split + merge"] = lambda x, k: Z2.cluster(x)[0]
    M |= {
        "Zoom-in (piece-calibrated)": lambda x, k: Zc.cluster(x)[0],
        "Zoom-in (original threshold)": lambda x, k: Z.cluster(x)[0],
        "One pass (transformer)": lambda x, k: Z.flat(x),
        "HDBSCAN": lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x),
        "DipMeans-style splitting": lambda x, k: dip_split(x),
        "k-means (given true K)": lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x),
        "Spectral (given true K)": spectral,
    }
    res = {m: {} for m in M}
    for name, (x, y) in data.items():
        r = np.random.default_rng(sum(map(ord, name)))
        for m in M:
            res[m][name] = []
        for _ in range(SUBS):
            idx = r.choice(len(x), min(N, len(x)), replace=False)
            xs = ((x[idx] - x[idx].mean(0)) / (x[idx].std() + 1e-12)).astype(np.float32)
            ys = y[idx]
            k = len(set(ys[ys >= 0].tolist()))
            for m, f in M.items():
                res[m][name].append(ari(ys, f(xs, k)))
        print(f"{name:32s} " + "  ".join(f"{np.mean(res[m][name]):.2f}" for m in M), flush=True)

    names = list(data)
    mean = {m: float(np.mean([np.mean(res[m][n]) for n in names])) for m in M}
    wins = {m: 0 for m in M}
    real = [m for m in M if "given" not in m]  # methods that must find K themselves
    for n in names:
        best = max(np.mean(res[m][n]) for m in real)
        for m in real:
            if np.mean(res[m][n]) >= best - 1e-9:
                wins[m] += 1
    tag = "_v2" if v2 else ""
    json.dump({"per_dataset": {m: {n: float(np.mean(v)) for n, v in d.items()} for m, d in res.items()}, "mean": mean, "wins": wins}, open(os.path.join(HERE, f"results{tag}.json"), "w"), indent=1)
    L = [f"# Real benchmark: {len(names)} two-dimensional datasets (Gagolewski battery), {SUBS} subsamples of {N} points, mean ARI", ""]
    L += ["| Method | Mean ARI | Datasets where it is best (among methods that find K themselves) |", "|---|---:|---:|"]
    for m in M:
        L.append(f"| {m} | **{mean[m]:.3f}** | {wins[m] if m in real else 'n/a (given K)'} |")
    L += ["", "## Per dataset", "", "| Dataset | " + " | ".join(M) + " |", "|---|" + "---:|" * len(M)]
    for n in names:
        L.append(f"| {n.replace('__', '/')} | " + " | ".join(f"{np.mean(res[m][n]):.2f}" for m in M) + " |")
    open(os.path.join(HERE, f"results{tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main(v2="--v2" in sys.argv)

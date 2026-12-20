"""Asher's 6th idea (Dec 20): cluster each dimension on its own, then combine across dimensions (which bumps occur
together), after a transform that lines the groups up with the axes. Quick test, NO training, DEV data only.

  1. transform: raw features / PCA (whitened) / ICA (FastICA after whitening: the most non-Gaussian, bumpy axes)
  2. per axis: smooth the histogram, cut at valleys deeper than RATIO x the lower neighbouring peak
  3. combine: a point's code = its bump on every axis; codes with >= MIN_FRAC of the points are clusters, points
     in rarer codes join the nearest point of a big code (in the transformed space)
Compared with the grid model, s1 + TTA on 400 points + nearest neighbour and HDBSCAN (results/eval_grid.json, same
datasets, all points). Runs on the rented box's CPU at low priority.

    nice -n 19 python perfeature.py
"""

import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_grid import full_sets  # noqa: E402  (puts final/ on the path)
from run import ari  # noqa: E402

BINS = 256


def bumps(v, ratio, smooth):
    """1-D clustering of one axis: histogram -> Gaussian smoothing -> cut at deep valleys. -> bump id per point."""
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi - lo < 1e-9:
        return np.zeros(len(v), int)
    h, edges = np.histogram(np.clip(v, lo, hi), BINS, (lo, hi))
    k = np.arange(-4 * smooth, 4 * smooth + 1)
    g = np.exp(-k ** 2 / (2 * smooth ** 2))
    d = np.convolve(h, g / g.sum(), "same")
    cuts, i = [], 1
    peaks = [j for j in range(1, BINS - 1) if d[j] >= d[j - 1] and d[j] > d[j + 1]]
    for a, b in zip(peaks[:-1], peaks[1:]):  # deepest valley between each pair of neighbouring peaks
        j = a + int(np.argmin(d[a:b + 1]))
        if d[j] < ratio * min(d[a], d[b]):
            cuts.append(edges[j] + (edges[1] - edges[0]) / 2)
    return np.searchsorted(np.array(cuts), v) if cuts else np.zeros(len(v), int)


def transform(x, kind, r):
    if kind == "raw" or x.shape[1] == 1:
        return x
    from sklearn.decomposition import PCA, FastICA

    if kind == "pca":
        return PCA(whiten=True, random_state=0).fit_transform(x)
    sub = x[r.choice(len(x), min(len(x), 20000), replace=False)]
    ica = FastICA(whiten="unit-variance", random_state=0, max_iter=400).fit(sub)
    return ica.transform(x)


def per_feature(x, kind, ratio, smooth, min_frac, r):
    from sklearn.neighbors import KNeighborsClassifier

    z = transform(x, kind, r)
    codes = np.stack([bumps(z[:, j], ratio, smooth) for j in range(z.shape[1])], 1)
    _, lab, cnt = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    lab = lab.ravel()
    big = cnt[lab] >= max(10, min_frac * len(x))
    if big.all() or not big.any():
        return lab if big.any() else np.zeros(len(x), int)
    keep = np.where(big)[0]
    if len(keep) > 20000:
        keep = r.choice(keep, 20000, replace=False)
    out = lab.copy()
    out[~big] = KNeighborsClassifier(1).fit(z[keep], lab[keep]).predict(z[~big])
    return out


def main():
    ref = json.load(open(os.path.join(HERE, "results", "eval_grid.json")))["full"]
    settings = [(k, ratio, smooth) for k in ("raw", "pca", "ica") for ratio in (0.5, 0.75) for smooth in (3, 6)]
    out = {}
    for name, x, y, r in full_sets():
        rec = {"n": len(x), "grid (all dims)": ref[name]["grid"], "s1 + TTA, 400 + NN": ref[name]["s1 + TTA, 400 pts + nearest neighbour"],
               "HDBSCAN": ref[name]["HDBSCAN (all points)"]}
        for k, ratio, smooth in settings:
            try:
                rec[f"{k} / valley {ratio} / smooth {smooth}"] = ari(y, per_feature(x, k, ratio, smooth, 0.01, np.random.default_rng(0)))
            except Exception as e:  # noqa: BLE001  (ICA can fail to converge on degenerate data)
                print(f"   {name} {k}: {e!r}", flush=True)
                rec[f"{k} / valley {ratio} / smooth {smooth}"] = 0.0
        out[name] = rec
        best = max((q for q in rec if "/" in q), key=lambda q: rec[q])
        print(f"{name:<36} n {len(x):6d}  s1+NN {rec['s1 + TTA, 400 + NN']:.2f}  HDBSCAN {rec['HDBSCAN']:.2f}  best per-feature {rec[best]:.2f} ({best})", flush=True)
    keys = ["grid (all dims)", "s1 + TTA, 400 + NN", "HDBSCAN"] + [f"{k} / valley {ratio} / smooth {smooth}" for k, ratio, smooth in settings]
    L = ["# Asher's per-feature idea, quick test (no training): DEV data, all points", "",
         "Transform (raw / PCA whitened / ICA), then cut each axis's smoothed histogram at valleys deeper than the given",
         "ratio of the lower neighbouring peak; a point's code = its bump on every axis; codes with >= 1% of points are",
         "clusters, the rest join the nearest big-code point. Dev score = mean of the 2-D and higher-D averages.", "",
         "| Method | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for q in keys:
        a = np.mean([v[q] for k, v in out.items() if k.endswith("(2-D)")])
        b = np.mean([v[q] for k, v in out.items() if not k.endswith("(2-D)")])
        L.append(f"| {q} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    open(os.path.join(HERE, "results", "eval_perfeature.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", "eval_perfeature.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""Does Asher's grid model work? Dev datasets, two views (runs on the rented GPU, not the Mac).

1. Same protocol as every table (3 subsamples of 400 points): grid model vs s1 + TTA (from final/raw_dev_ours.json).
2. FULL datasets (all points, capped at 50,000): grid model on everything vs s1 + TTA on a 400-point subsample with
   labels passed to the other points by nearest neighbour (the usual way to scale a point model) vs HDBSCAN on all
   points. ARI on all non-noise points, and seconds per dataset.

    python eval_grid.py ckpt_grid.pt [tag]   # tag (default "grid") names results/eval_<tag>.md/json
"""

import json
import os
import sys
import time
import warnings

import torch
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final"))
sys.path.insert(0, HERE)
from run import Ours, ari, load, load_file  # noqa: E402
from grid import GridClusterer  # noqa: E402


def full_sets(cap=50000):
    from sklearn.decomposition import PCA

    folder = os.path.join(ROOT, "realdata", "data")
    seen = set()
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".data.gz"):
            continue
        x, y, name = load_file(os.path.join(folder, f))
        if name in seen or (y >= 0).sum() == 0:
            continue
        seen.add(name)
        ok = np.isfinite(x).all(1)
        x, y = x[ok], y[ok]
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > 16:
                x = PCA(16).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, f)))
        if len(x) > cap:
            i = r.choice(len(x), cap, replace=False)
            x, y = x[i], y[i]
        yield f"{name} ({x.shape[1]}-D)", (x - x.mean(0)) / (x.std() + 1e-12), y, r


def score(rows, key):
    a = np.mean([v[key] for n, v in rows.items() if n.endswith("(2-D)")])
    b = np.mean([v[key] for n, v in rows.items() if not n.endswith("(2-D)")])
    return (a + b) / 2, a, b


def main():
    from sklearn.cluster import HDBSCAN
    from sklearn.neighbors import KNeighborsClassifier

    g = GridClusterer(sys.argv[1] if len(sys.argv) > 1 else "ckpt_grid.pt")
    s1 = Ours("ckpt_conv_s1.pt", 8)
    out = {"protocol": {}, "full": {}}
    raw = json.load(open(os.path.join(ROOT, "final", "raw_dev_ours.json")))
    for m, subs in load("dev"):
        out["protocol"][m["name"]] = {"grid": float(np.mean([ari(y, g.auto(x)) for x, y in subs])),
                                      "s1 + TTA": raw[m["name"]]["s1 +TTA (auto K)"]}
    for name, x, y, r in full_sets():
        rec = {"n": len(x)}
        t = time.time()
        rec["grid"] = ari(y, g.auto(x))
        rec["t grid"] = time.time() - t
        t = time.time()
        i = r.choice(len(x), min(400, len(x)), replace=False)
        lab = s1.auto(x[i])
        keep = lab >= 0
        if keep.sum() > 0:
            full = KNeighborsClassifier(1).fit(x[i][keep], lab[keep]).predict(x)
        else:
            full = np.zeros(len(x), int)
        rec["s1 + TTA, 400 pts + nearest neighbour"] = ari(y, full)
        rec["t s1"] = time.time() - t
        t = time.time()
        rec["HDBSCAN (all points)"] = ari(y, HDBSCAN(min_cluster_size=10).fit_predict(x))
        rec["t HDBSCAN"] = time.time() - t
        out["full"][name] = rec
        print(f"{name:<40} n {len(x):6d}  grid {rec['grid']:.2f} ({rec['t grid']:.1f}s)  s1 {rec['s1 + TTA, 400 pts + nearest neighbour']:.2f}  HDBSCAN {rec['HDBSCAN (all points)']:.2f} ({rec['t HDBSCAN']:.1f}s)", flush=True)
    L = ["# Grid model (Asher's density squares/cubes) on the dev datasets", ""]
    for part, keys in (("protocol", ["grid", "s1 + TTA"]), ("full", ["grid", "s1 + TTA, 400 pts + nearest neighbour", "HDBSCAN (all points)"])):
        L += [f"## {part}", "", "| Method | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
        for k in keys:
            d, a, b = score(out[part], k)
            L.append(f"| {k} | {d:.3f} | {a:.3f} | {b:.3f} |")
        L.append("")
    tg = np.mean([v["t grid"] for v in out["full"].values()])
    th = np.mean([v["t HDBSCAN"] for v in out["full"].values()])
    L.append(f"Mean seconds per full dataset: grid {tg:.2f}, HDBSCAN {th:.2f}")
    tag = sys.argv[2] if len(sys.argv) > 2 else "grid"
    open(os.path.join(HERE, "results", f"eval_{tag}.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", f"eval_{tag}.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

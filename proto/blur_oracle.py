"""Asher's simplest idea (Dec 20): a transformer picks how blurry to make the data, the blurred data becomes a heat map,
groups = its hills. The hill-finding part is mean shift (every point climbs to the top of its hill). Before training
anything: how good could it be with the PERFECT blur? DEV data only, no model involved.

For each dev dataset, 3 random samples of 400 points (as in every dev table), nearest neighbour for the rest:
mean shift at 6 fixed blur widths, at the standard rule of thumb (sklearn estimate_bandwidth), and the best width per
dataset (oracle = what a perfect blur-chooser would get). References: s1 + TTA on 400 points + NN and HDBSCAN
(results/eval_grid.json, same datasets).

    python blur_oracle.py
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
WIDTHS = (0.15, 0.25, 0.4, 0.6, 0.9, 1.3)   # in units of the data's overall standard deviation (data are standardized)


def one(args):
    from sklearn.cluster import MeanShift, estimate_bandwidth
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import KNeighborsClassifier

    name, x, y = args
    m = y >= 0
    out = {w: [] for w in WIDTHS}
    out["rule"] = []
    for seed in range(3):
        i = np.random.default_rng([seed, len(x)]).choice(len(x), min(400, len(x)), replace=False)
        xs = x[i]
        for w in list(WIDTHS) + ["rule"]:
            h = estimate_bandwidth(xs, quantile=0.2, random_state=0) if w == "rule" else w * np.sqrt(x.shape[1])
            try:
                lab = MeanShift(bandwidth=max(h, 1e-3), bin_seeding=False).fit_predict(xs)
            except ValueError:
                lab = np.zeros(len(xs), int)
            full = KNeighborsClassifier(1).fit(xs, lab).predict(x)
            out[w].append(float(adjusted_rand_score(y[m], full[m])) if m.any() else 0.0)
    return name, {str(k): float(np.mean(v)) for k, v in out.items()}


def main():
    from eval_grid import full_sets

    ref = json.load(open(os.path.join(HERE, "results", "eval_grid.json")))["full"]
    sets = [(n, x, y) for n, x, y, r in full_sets()]
    with Pool(int(os.environ.get("PROCS", 16))) as p:
        res = dict(p.map(one, sets))
    for n in res:
        res[n]["oracle (best width)"] = max(res[n][str(w)] for w in WIDTHS)
        res[n]["s1 + TTA, 400 + NN"] = ref[n]["s1 + TTA, 400 pts + nearest neighbour"]
        res[n]["HDBSCAN"] = ref[n]["HDBSCAN (all points)"]
    keys = ["s1 + TTA, 400 + NN", "HDBSCAN", "rule"] + [str(w) for w in WIDTHS] + ["oracle (best width)"]
    L = ["# Asher's blur -> heat map -> hills idea: how good with the PERFECT blur? (mean shift, DEV data, no training)", "",
         "Width = blur in units of the data's spread x sqrt(features). 'rule' = sklearn estimate_bandwidth (quantile 0.2).",
         "Oracle = the best of the 6 widths chosen per dataset (what a perfect blur-chooser could reach).", "",
         "| Method | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        label = {"rule": "mean shift, rule-of-thumb blur", "oracle (best width)": "**mean shift, PERFECT blur (oracle)**"}.get(k, k if not k[0].isdigit() else f"mean shift, blur {k}")
        L.append(f"| {label} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    best = {}
    for n, v in res.items():
        w = max(WIDTHS, key=lambda q: v[str(q)])
        best[w] = best.get(w, 0) + 1
    L.append("\nBest width per dataset: " + ", ".join(f"{w}: {best.get(w, 0)}" for w in WIDTHS))
    open(os.path.join(HERE, "results", "blur_oracle.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "blur_oracle.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

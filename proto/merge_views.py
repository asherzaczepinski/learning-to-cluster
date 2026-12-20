"""Merge the dev scores of the views model (box 1) and its control + baselines (box 2) into one table.
No model runs here (safe on the Mac).

    python merge_views.py results/eval_vbig.json results/eval_vbig_control.json
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = {}
    for p in sys.argv[1:]:
        for name, rec in json.load(open(p)).items():
            out.setdefault(name, {}).update(rec)
    models = [k for k in next(iter(out.values())) if k != "n"]
    L = ["# Asher's views model (on the big model) vs the same training without views: DEV datasets", "",
         "Full data (up to 50,000 points), the model sees a random sample of n points (3 samples), nearest neighbour for",
         "the rest. Control = the big model trained on exactly the same puzzles for the same time, no views.", "",
         "| Model | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for m in models:
        a = np.mean([v[m] for k, v in out.items() if k.endswith("(2-D)")])
        b = np.mean([v[m] for k, v in out.items() if not k.endswith("(2-D)")])
        L.append(f"| {m} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for t in ("2 h", "4 h", "6 h", "8 h"):
        va, ca = f"VIEWS, {t}", f"control, {t}"
        if va not in models or ca not in models:
            continue
        d2 = np.array([v[va] - v[ca] for k, v in out.items() if k.endswith("(2-D)")])
        dh = np.array([v[va] - v[ca] for k, v in out.items() if not k.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        bh = [rb.choice(dh, len(dh)).mean() for _ in range(4000)]
        L += ["", f"Views minus control at {t}: dev score {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, "
              f"{np.percentile(bs, 97.5):+.3f}]; higher-D {dh.mean():+.3f} [{np.percentile(bh, 2.5):+.3f}, {np.percentile(bh, 97.5):+.3f}];"
              f" 2-D {d2.mean():+.3f} (bootstrap over datasets; exploratory, dev data)"]
    open(os.path.join(HERE, "results", "eval_views_model.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""Asher's idea (Dec 19): look at high-D data from several low-D angles, cluster each view, let them decide together.

Test 1, no training: the existing grid model on several 2-D views of each DEV dataset with 3+ features. Each view gives
"same group" probabilities between its squares; 600 anchor points shared by all views read off their squares' pair
probabilities, the views are combined by a fixed rule, the anchors are grouped (average linkage at 1/2, as everywhere),
and every point takes its nearest anchor's group in the full space. Compared with the grid model on all dimensions and
s1 + TTA on 400 points + nearest neighbour (both from results/eval_grid.json, same datasets). Runs on the rented GPU.

    python views.py [ckpt_grid.pt]
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_grid import full_sets  # noqa: E402
from grid import GridClusterer, forward, tokens  # noqa: E402
from model import decode  # noqa: E402
from run import ari  # noqa: E402  (final/, put on the path by eval_grid)

N_ANCHOR = 600


def views(x, r, kind):
    """List of (n, 2) projections. 'pca1': top-2 principal axes. 'pca': every pair of the top-4 axes.
    'pca+rand': those plus 6 random 2-D projections of the full data. Each view is rescaled like any input."""
    xc = x - x.mean(0)
    _, s, vt = np.linalg.svd(xc[r.choice(len(x), min(len(x), 5000), replace=False)], full_matrices=False)
    pcs = xc @ vt[:4].T
    out = [pcs[:, [0, 1]]]
    if kind in ("pca", "pca+rand"):
        out = [pcs[:, [i, j]] for i in range(min(4, pcs.shape[1])) for j in range(i + 1, min(4, pcs.shape[1]))]
    if kind == "pca+rand":
        for _ in range(6):
            q, _ = np.linalg.qr(r.normal(size=(x.shape[1], 2)))
            out.append(xc @ q)
    return out


@torch.no_grad()
def view_probs(g, v, anchors, g_slices):
    """Pair probabilities between anchors and their noise probabilities, as seen in one 2-D view."""
    v = (v - v.mean(0)) / (v.std() + 1e-9)
    cid, tok, ex, _ = tokens(v, g_slices, g.max_cells)
    lg, nl = forward(g.m, torch.from_numpy(tok[None]).to(g.dev), torch.from_numpy(ex[None]).to(g.dev), None, 1)
    P = torch.sigmoid(lg[0]).float().cpu().numpy()
    np.fill_diagonal(P, 1.0)  # two points in the same square are together in this view
    a = cid[anchors]
    return P[np.ix_(a, a)], torch.sigmoid(nl[0]).float().cpu().numpy()[a]


def combine(Ps, rule):
    S = np.stack(Ps)
    if rule == "mean":  # same group if the views agree on average
        return S.mean(0)
    if rule == "min":  # separate if ANY view separates them
        return S.min(0)
    if rule == "q25":  # separate if a quarter of the views separate them
        return np.quantile(S, 0.25, axis=0)
    raise ValueError(rule)


def main():
    from sklearn.neighbors import KNeighborsClassifier

    g = GridClusterer(sys.argv[1] if len(sys.argv) > 1 else "ckpt_grid.pt")
    ref = json.load(open(os.path.join(HERE, "results", "eval_grid.json")))["full"]
    methods = [(k, rule, gs) for k in ("pca1", "pca", "pca+rand") for rule in (("mean",) if k == "pca1" else ("mean", "min", "q25"))
               for gs in (32, 16)]  # 16 slices = a blurrier picture (bigger squares)
    out = {}
    for name, x, y, r in full_sets():
        if name.endswith("(2-D)"):
            continue
        rec = {"n": len(x), "grid (all dims)": ref[name]["grid"], "s1 + TTA, 400 + NN": ref[name]["s1 + TTA, 400 pts + nearest neighbour"]}
        anchors = r.choice(len(x), min(N_ANCHOR, len(x)), replace=False)
        for kind in ("pca1", "pca", "pca+rand"):
            vs = views(x, np.random.default_rng(0), kind)
            for gs in (32, 16):
                t = time.time()
                got = [view_probs(g, v, anchors, gs) for v in vs]
                for rule in (("mean",) if kind == "pca1" else ("mean", "min", "q25")):
                    P = combine([p for p, _ in got], rule)
                    noise = np.mean([n for _, n in got], 0) > 0.5
                    lab = decode(P, noise)
                    keep = lab >= 0
                    full = KNeighborsClassifier(1).fit(x[anchors][keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                    rec[f"{kind} / {rule} / {gs}"] = ari(y, full)
                rec[f"t {kind} / {gs}"] = time.time() - t
        out[name] = rec
        best = max((k for k in rec if "/" in k and not k.startswith("t ")), key=lambda k: rec[k])
        print(f"{name:<36} n {len(x):6d}  grid-all {rec['grid (all dims)']:.2f}  s1+NN {rec['s1 + TTA, 400 + NN']:.2f}  "
              f"pca1 {rec['pca1 / mean / 32']:.2f}  best view combo {rec[best]:.2f} ({best})", flush=True)
    keys = ["grid (all dims)", "s1 + TTA, 400 + NN"] + [f"{k} / {rule} / {gs}" for k, rule, gs in methods]
    L = ["# Asher's views idea, test 1 (no training): grid model on several 2-D views, DEV data with 3+ features", "",
         f"{len(out)} dev datasets. Mean ARI on all points (full data, capped at 50,000). Views: pca1 = top-2 principal axes;",
         "pca = all 6 pairs of the top-4 axes; pca+rand = those + 6 random 2-D projections. Rule: how the views' pair",
         "probabilities are combined (mean; min = split if any view splits; q25 = split if a quarter of views split).",
         "Slices: 32 per axis, or 16 (blurrier).", "", "| Method | mean ARI | wins vs grid (all dims) |", "|---|---:|---:|"]
    for k in keys:
        m = np.mean([v[k] for v in out.values()])
        w = sum(v[k] > v["grid (all dims)"] + 1e-9 for v in out.values())
        L.append(f"| {k} | {m:.3f} | {w}/{len(out)} |")
    open(os.path.join(HERE, "results", "eval_views.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", "eval_views.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

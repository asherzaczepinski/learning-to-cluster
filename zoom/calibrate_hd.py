"""Calibrate the 2-16-D clusterability test for zoom-in on multi-dimensional data.

merge threshold: max over dimensions of the 95th percentile score on clean single clusters
sure threshold:  99th percentile on true single-cluster FRAGMENTS produced by the coarse pass
                 of the given clusterer on multi-cluster data in 2-16 dims (selection-bias fix)

    ../.venv/bin/python calibrate_hd.py ckpt_universal.pt
"""
import json, os, sys
import torch  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "proto")); sys.path.insert(0, os.path.join(ROOT, "clusterability"))
from prior_hd import single_hd
from universal import sample
from zoom import MIN_POINTS, Zoomer
clu = sys.argv[1] if len(sys.argv) > 1 else "ckpt_universal.pt"
Z = Zoomer(clusterer=clu, test="struct_hd.pt", thresholds="thresholds.json")  # temporary thresholds, replaced below
r = np.random.default_rng(4242)
merge = 0.0
for D in (2, 3, 5, 10, 16):
    xs = np.stack([np.pad(((x := single_hd(250, r, D)) - x.mean(0)) / (x.std() + 1e-9), ((0, 0), (0, 16 - D))).astype(np.float32) for _ in range(300)])
    merge = max(merge, float(np.quantile(Z.p_struct_batch(xs), 0.95)))
scores = []
for i in range(600):
    D = [2, 3, 5, 10, 16][i % 5]
    x, y, _, d = sample(300, r, D)
    x = x[:, :d]
    lab = Z.flat(x)
    for c in np.unique(lab[lab >= 0]):
        idx = lab == c
        t = y[idx]; t = t[t >= 0]
        if idx.sum() >= MIN_POINTS and len(t) and np.bincount(t).max() / len(t) >= 0.95:
            scores.append(Z.p_struct(x[idx]))
out = {"merge": merge, "sure": float(np.quantile(scores, 0.99)), "fragments": len(scores), "clusterer": clu}
json.dump(out, open(os.path.join(HERE, "thresholds_hd.json"), "w"), indent=1)
print(out)

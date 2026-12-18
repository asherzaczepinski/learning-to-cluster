"""Zoom-in on multi-dimensional data (universal clusterer + 2-16-D clusterability test).

Paired comparison (same data), bootstrap 95% CIs, zoom-in minus one pass:
  multi-scale scenes lifted into 3, 5, 10 dims; nested clusters in 3, 5, 10 dims;
  plus ordinary high-D data (Gaussian blobs, hidden clusters) to check zoom doesn't hurt.

    ../.venv/bin/python eval_zoom_hd.py ckpt_universal.pt
"""
import json, os, sys, warnings
import torch  # noqa: F401
import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "proto")); sys.path.insert(0, os.path.join(ROOT, "clusterability"))
from hd import _orth
from multiscale import multiscale
from paired import boot_ci
from universal import sample
from zoom import Zoomer
warnings.filterwarnings("ignore")
clu = sys.argv[1] if len(sys.argv) > 1 else "ckpt_universal.pt"
Z = Zoomer(clusterer=clu, test="struct_hd.pt", thresholds="thresholds_hd.json")


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def lifted_multiscale(r, D):
    x2, y = multiscale(300, r)
    x = x2 @ _orth(D, 2, r).T + r.normal(0, 0.01, (len(x2), D))
    return x, y


suites = {}
for D in (3, 5, 10):
    suites[f"multi-scale, {D}-D"] = lambda r, D=D: lifted_multiscale(r, D)
    suites[f"nested, {D}-D"] = lambda r, D=D: (lambda s: (s[0][:, :s[3]], s[1]))(sample(300, r, D, "nested"))
for D in (5, 10):
    suites[f"Gaussian blobs, {D}-D"] = lambda r, D=D: (lambda s: (s[0][:, :s[3]], s[1]))(sample(300, r, D, "hd_blobs"))
    suites[f"hidden clusters, {D}-D"] = lambda r, D=D: (lambda s: (s[0][:, :s[3]], s[1]))(sample(300, r, D, "hidden"))
M = {
    "Zoom-in": lambda x, k: Z.cluster(x.astype(np.float32), merge=False)[0],
    "One pass": lambda x, k: Z.flat(x),
    "HDBSCAN": lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x),
    "k-means (given K)": lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x),
}
out, L = {}, ["# Zoom-in on multi-dimensional data (" + clu + ")", "",
              "| Data | Zoom-in | One pass | HDBSCAN | k-means (given K) | Zoom minus one pass [95% CI] |", "|---|---:|---:|---:|---:|---:|"]
for i, (name, gen) in enumerate(suites.items()):
    r = np.random.default_rng(77_000 + i)
    data = [gen(r) for _ in range(40)]
    sc = {m: np.array([ari(y, f(x, max(1, len(set(y[y >= 0].tolist()))))) for x, y in data]) for m, f in M.items()}
    d = boot_ci(sc["Zoom-in"] - sc["One pass"])
    out[name] = {m: float(v.mean()) for m, v in sc.items()} | {"diff": d}
    L.append(f"| {name} | {sc['Zoom-in'].mean():.3f} | {sc['One pass'].mean():.3f} | {sc['HDBSCAN'].mean():.3f} | {sc['k-means (given K)'].mean():.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]{' *' if d[1] > 0 else ''} |")
    print(L[-1], flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "zoom_hd.json"), "w"), indent=1)
open(os.path.join(HERE, "results", "zoom_hd.md"), "w").write("\n".join(L) + "\n\n* = zoom-in significantly better.\n")

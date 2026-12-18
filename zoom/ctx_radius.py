"""Quick check: does limiting context to nearby points (radius in group-spread units) fix multi-scale?"""
import copy, json, os, sys
import torch  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from eval_zoom import N, ari
from multiscale import multiscale
from paired import boot_ci
from zoom import Zoomer
sys.path.insert(0, os.path.join(HERE, "..", "proto")); from data import task
fr = json.load(open(os.path.join(HERE, "results", "fragments.json")))
B = Zoomer(clusterer="ckpt2.pt", context="ckpt_ctx.pt"); B.tau_sure = fr["fragment_calibrated_sure_threshold"]
A = copy.copy(B); A.ctx = None
L = ["| Data | Radius | With context | Without | Difference [95% CI] |", "|---|---:|---:|---:|---:|"]
for s, n in (("multiscale", 150), ("scenes", 60)):
    r = np.random.default_rng(55_000 if s == "multiscale" else 55_001)
    data = [multiscale(N, r) if s == "multiscale" else task(N, r, s) for _ in range(n)]
    base = np.array([ari(y, A.cluster(x, merge=False)[0]) for x, y in data])
    for rad in (1.5, 2.5, 4.0):
        B.ctx_radius = rad
        w = np.array([ari(y, B.cluster(x, merge=False)[0]) for x, y in data])
        d = boot_ci(w - base)
        L.append(f"| {s} | {rad} | {w.mean():.3f} | {base.mean():.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
        print(L[-1], flush=True)
open(os.path.join(HERE, "results", "ctx_radius.md"), "w").write("# Context limited to nearby points\n\n" + "\n".join(L) + "\n")

"""Does keeping the surroundings in view help zoom-in? (Asher's context idea)

Paired comparison (same data for every method), bootstrap 95% CIs:
  A. zoom-in, refine WITHOUT context   (clusterer v2)
  B. zoom-in, refine WITH context      (clusterer v2 for the coarse pass, context-aware model for refining)
  C. one pass (clusterer v2)
on synthetic suites and on the 56 real 2-D benchmark datasets.

    ../.venv/bin/python eval_ctx.py
"""

import copy
import json
import os
import sys
import warnings

import torch  # noqa: F401  (load before scipy/sklearn: avoids a macOS OpenMP crash)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "realdata"))
from eval_real import load_all  # noqa: E402
from eval_zoom import N, ari  # noqa: E402
from multiscale import multiscale  # noqa: E402
from paired import boot_ci  # noqa: E402
from zoom import Zoomer  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import task  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    fr = json.load(open(os.path.join(HERE, "results", "fragments.json")))
    B = Zoomer(clusterer="ckpt2.pt", context="ckpt_ctx.pt")
    B.tau_sure = fr["fragment_calibrated_sure_threshold"]
    A = copy.copy(B)
    A.ctx = None
    M = {"Zoom-in with context": lambda x: B.cluster(x, merge=False)[0], "Zoom-in without context": lambda x: A.cluster(x, merge=False)[0], "One pass": lambda x: B.flat(x)}
    out = {}
    suites = {"multiscale": 150, "scenes": 100, "unseen": 100, "noisy": 100}
    for si, (s, n) in enumerate(suites.items()):
        r = np.random.default_rng(55_000 + si)
        data = [multiscale(N, r) if s == "multiscale" else task(N, r, s) for _ in range(n)]
        sc = {m: np.array([ari(y, f(x)) for x, y in data]) for m, f in M.items()}
        out[s] = {m: float(v.mean()) for m, v in sc.items()}
        out[s]["ctx_minus_noctx"] = boot_ci(sc["Zoom-in with context"] - sc["Zoom-in without context"])
        print(s, out[s], flush=True)
    # real benchmark (same 3 x 400-point subsamples as eval_real.py)
    real = load_all()
    sc = {m: [] for m in M}
    for name, (x, y) in real.items():
        r = np.random.default_rng(sum(map(ord, name)))
        per = {m: [] for m in M}
        for _ in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = ((x[idx] - x[idx].mean(0)) / (x[idx].std() + 1e-12)).astype(np.float32)
            for m, f in M.items():
                per[m].append(ari(y[idx], f(xs)))
        for m in M:
            sc[m].append(np.mean(per[m]))
    sc = {m: np.array(v) for m, v in sc.items()}
    out["real (56 datasets)"] = {m: float(v.mean()) for m, v in sc.items()}
    out["real (56 datasets)"]["ctx_minus_noctx"] = boot_ci(sc["Zoom-in with context"] - sc["Zoom-in without context"])
    json.dump(out, open(os.path.join(HERE, "results", "ctx.json"), "w"), indent=1)
    L = ["# Context-aware zoom (paired; bootstrap 95% CI for 'with context' minus 'without')", "",
         "| Data | With context | Without context | One pass | Difference [95% CI] |", "|---|---:|---:|---:|---:|"]
    for s, v in out.items():
        d = v["ctx_minus_noctx"]
        L.append(f"| {s} | {v['Zoom-in with context']:.3f} | {v['Zoom-in without context']:.3f} | {v['One pass']:.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
    open(os.path.join(HERE, "results", "ctx.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

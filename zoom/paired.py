"""Is the learned split test really better than classic tests inside the zoom
loop? Paired comparison on many datasets with bootstrap 95% confidence intervals.

    ../.venv/bin/python paired.py [n_multiscale] [n_other]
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
from classic_deciders import DECIDERS  # noqa: E402
from eval_zoom import N, ari  # noqa: E402
from multiscale import multiscale  # noqa: E402
from zoom import Zoomer  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import task  # noqa: E402

warnings.filterwarnings("ignore")


def boot_ci(d, B=4000, seed=0):
    r = np.random.default_rng(seed)
    m = [r.choice(d, len(d)).mean() for _ in range(B)]
    return float(np.mean(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(n_ms=200, n_other=100):
    fr = json.load(open(os.path.join(HERE, "results", "fragments.json")))
    base = Zoomer()
    ours = copy.copy(base)
    ours.tau_sure = fr["fragment_calibrated_sure_threshold"]
    M = {"Learned test (piece-calibrated)": ours}
    for k, f in DECIDERS.items():
        z = copy.copy(base)
        z.decide = f
        M[k] = z
    suites = {"multiscale": n_ms, "unseen": n_other, "scenes": n_other, "noisy": n_other}
    out = {}
    for si, (s, n) in enumerate(suites.items()):
        r = np.random.default_rng(31_000 + si)
        data = [multiscale(N, r) if s == "multiscale" else task(N, r, s) for _ in range(n)]
        scores = {m: np.array([ari(y, z.cluster(x)[0]) for x, y in data]) for m, z in M.items()}
        scores["One pass (no zoom)"] = np.array([ari(y, base.flat(x)) for x, y in data])
        ref = scores["Learned test (piece-calibrated)"]
        out[s] = {m: {"mean": float(v.mean()), "diff_vs_learned": boot_ci(ref - v) if m != "Learned test (piece-calibrated)" else None} for m, v in scores.items()}
        print("done", s, flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "paired.json"), "w"), indent=1)
    L = ["# Paired comparison inside the zoom loop (same datasets for every method)", "",
         "Difference = learned test's ARI minus the other method's ARI, with a bootstrap 95% confidence interval. "
         "If the interval is entirely above 0, the learned test is better on that kind of data.", ""]
    for s, n in suites.items():
        L += [f"## {s} ({n} datasets)", "", "| Split rule | Mean ARI | Learned minus this [95% CI] |", "|---|---:|---:|"]
        for m, v in out[s].items():
            d = v["diff_vs_learned"]
            L.append(f"| {m} | {v['mean']:.3f} | " + ("(reference)" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]{' *' if d[1] > 0 else ''}") + " |")
        L.append("")
    L.append("\\* = the learned test is significantly better (interval above zero).")
    open(os.path.join(HERE, "results", "paired.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 200, int(a[1]) if len(a) > 1 else 100)

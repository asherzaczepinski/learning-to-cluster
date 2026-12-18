"""Zoom-in v2 benchmark: fragment calibration + classic-test ablation.

Same loop, same clusterer, same merge step; only the "should I split?" rule
changes. Also compares the original threshold with fragment-calibrated ones.

    ../.venv/bin/python eval_zoom2.py [reps]
"""

import json
import os
import sys
import warnings

import torch  # noqa: F401  (load before scipy/sklearn: avoids a macOS OpenMP crash)
import numpy as np
from sklearn.cluster import HDBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from classic_deciders import DECIDERS  # noqa: E402
from eval_zoom import N, SUITES, ari, dip_split, kcount  # noqa: E402
from multiscale import multiscale  # noqa: E402
from zoom import Zoomer  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import task  # noqa: E402

warnings.filterwarnings("ignore")


def main(reps=40):
    fr = json.load(open(os.path.join(HERE, "results", "fragments.json")))
    import copy

    base = Zoomer()  # load the networks once; variants share them

    def variant(tau=None, decide=None):
        z = copy.copy(base)
        if tau is not None:
            z.tau_sure = tau
        z.decide = decide
        return z

    M = {
        "Zoom-in, learned test, calibrated on pieces (99%)": variant(tau=fr["fragment_calibrated_sure_threshold"]),
        "Zoom-in, learned test, calibrated on pieces (95%)": variant(tau=fr["fragment_calibrated_5pct_threshold"]),
        "Zoom-in, learned test, original threshold": base,
        **{f"Zoom-in, {k}": variant(decide=f) for k, f in DECIDERS.items()},
    }
    fns = {k: (lambda z: (lambda x: z.cluster(x)[0]))(z) for k, z in M.items()}
    fns["One pass (transformer)"] = lambda x: base.flat(x)
    fns["HDBSCAN"] = lambda x: HDBSCAN(min_cluster_size=10).fit_predict(x)
    fns["Dip-test splitting with k-means (DipMeans-style)"] = lambda x: dip_split(x)
    rows = {m: {} for m in fns}
    kacc = {m: {} for m in fns}
    for si, (s, _) in enumerate(SUITES):
        r = np.random.default_rng(900 + si)  # fresh seeds, not the ones used before
        data = [multiscale(N, r) if s == "multiscale" else task(N, r, s) for _ in range(reps)]
        for name, f in fns.items():
            labs = [f(x) for x, _ in data]
            rows[name][s] = float(np.mean([ari(y, L) for (x, y), L in zip(data, labs)]))
            kacc[name][s] = float(np.mean([kcount(L, N) == len(set(y[y >= 0].tolist())) for (x, y), L in zip(data, labs)]))
        print("done", s, flush=True)
    r = np.random.default_rng(1999)
    ones = [task(N, r, "one") for _ in range(reps)]
    single = {name: float(np.mean([kcount(f(x), N) == 1 for x, _ in ones])) for name, f in fns.items()}
    json.dump({"rows": rows, "kacc": kacc, "single": single, "fragments": fr}, open(os.path.join(HERE, "results", "zoom2.json"), "w"), indent=1)
    L = [f"# Zoom-in v2: calibration on pieces + classic-test ablation ({reps} fresh datasets per column, mean ARI)", ""]
    L += [f"Selection-bias check: on {fr['fragments']:,} true single-cluster pieces cut out by the clusterer, the original 'sure' threshold "
          f"(1% on clean clusters) false-alarmed {fr['false_alarm_at_current_sure_threshold']:.1%}; the 5% threshold {fr['false_alarm_at_5pct_threshold']:.1%}.", ""]
    L += ["| Method | " + " | ".join(t for _, t in SUITES) + " | Avg | Right K (avg) | One blob says 1 |", "|---|" + "---:|" * (len(SUITES) + 3)]
    for m in fns:
        v = [rows[m][s] for s, _ in SUITES]
        L.append(f"| {m} | " + " | ".join(f"{a:.2f}" for a in v) + f" | **{np.mean(v):.2f}** | {np.mean([kacc[m][s] for s, _ in SUITES]):.0%} | {single[m]:.0%} |")
    open(os.path.join(HERE, "results", "zoom2.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)

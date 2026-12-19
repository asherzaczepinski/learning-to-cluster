"""Second pre-registered test (final2/PREREGISTRATION.md): run our models and the classical baselines on the frozen
testsets2 data. Runs on the rented GPU only.

    python run2.py prepare            # testsets2 -> final/subsamples_t2.npz (same protocol as every table)
    python run2.py ours [group]       # -> final2/raw_<group>_ours.json   (group defaults to t2; "dev" = smoke test)
TabClustPFN: SUBSAMPLES=final/subsamples_t2.npz RAW_TAG=t2 python baselines/run_baselines.py tabclustpfn
Analysis: python analyze2.py
"""

import json
import os
import sys
import time

import torch  # noqa: F401  (before sklearn)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("final", "proto"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from run import Ours, ari, classical, load, prepare, true_k  # noqa: E402
from model import decode  # noqa: E402

# Chosen by final2/DECISION_RULES.md on the dev set (final2/dev_decisions.md): equal weight for the big model and the
# average of the six s1-family models.
WINNER = "ckpt_big.pt|ckpt_conv_s1.pt+ckpt_gauss.pt+ckpt_ab_control.pt+ckpt_ens1.pt+ckpt_ens2.pt+ckpt_ens3.pt"


class Ens:
    """Pair/noise probabilities averaged within each "+" group, then across "|" groups with equal weight."""

    def __init__(self, spec, tta=8):
        self.groups = [[Ours(m, tta) for m in g.split("+")] for g in spec.split("|")]

    def probs(self, x):
        P, nz = 0.0, 0.0
        for g in self.groups:
            outs = [o.probs(x) for o in g]
            P = P + np.mean([a for a, _ in outs], 0) / len(self.groups)
            nz = nz + np.mean([b for _, b in outs], 0) / len(self.groups)
        return P, nz

    def auto(self, x):
        P, nz = self.probs(x)
        return decode(P, nz > 0.5)

    def given_k(self, x, k):
        from sklearn.cluster import AgglomerativeClustering

        if k < 2:
            return np.zeros(len(x), int)
        P, _ = self.probs(x)
        D = 1 - (P + P.T) / 2
        np.fill_diagonal(D, 0)
        return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)


def run_ours(group, limit=None):
    from grid import GridClusterer

    data = load(group)[:limit]
    auto, given, oracle = classical()
    ours = {"winner: big + ens-all + TTA": Ens(WINNER), "s1 + TTA": Ens("ckpt_conv_s1.pt")}
    grid = GridClusterer("ckpt_grid.pt")
    out, t0 = {}, time.time()
    for m, subs in data:
        rec = {}
        for xs, y in subs:
            k = true_k(y)
            for lab, o in ours.items():
                rec.setdefault(f"{lab} (auto K)", []).append(ari(y, o.auto(xs)))
                rec.setdefault(f"{lab} (given K)", []).append(ari(y, o.given_k(xs, k)))
            rec.setdefault("grid model, Asher's cubes (auto K)", []).append(ari(y, grid.auto(xs)))
            for lab, f in auto.items():
                rec.setdefault(lab, []).append(ari(y, f(xs)))
            for lab, f in given.items():
                rec.setdefault(lab, []).append(ari(y, f(xs, k)))
            rec.setdefault("HDBSCAN, best settings per dataset (oracle upper bound)", []).append(oracle(xs, y))
        out[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
        print(f"{time.time() - t0:7.0f}s {m['name']:<45} " + "  ".join(f"{k[:12]} {v:.2f}" for k, v in list(out[m['name']].items())[:5]), flush=True)
    path = os.path.join(HERE, f"raw_{group}_ours.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare("t2", os.path.join(HERE, "groups", "t2_all.txt"))
    elif cmd == "ours":
        g = sys.argv[2] if len(sys.argv) > 2 else "t2"
        run_ours(g, int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)

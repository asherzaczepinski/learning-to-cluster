"""Apply final2/DECISION_RULES.md on the dev set: dev score (TTA, auto K) and the one-cluster check for every
candidate, ensembles included ("|" separates equal-weight groups, "+" members averaged within a group).

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python dev_select.py
Then run proto/eval_convention.py (CONV_CKPT=<spec>) for the synthetic-regression rule.
"""

import json
import os
import subprocess
import sys

import torch  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("final", "proto", "explore"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from run import Ours, ari, load  # noqa: E402
from model import decode  # noqa: E402

ALL = "ckpt_conv_s1.pt+ckpt_gauss.pt+ckpt_ab_control.pt+ckpt_ens1.pt+ckpt_ens2.pt+ckpt_ens3.pt"
CANDS = {
    "s1": "ckpt_conv_s1.pt",
    "big": "ckpt_big.pt",
    "ens3-new": "ckpt_ens1.pt+ckpt_ens2.pt+ckpt_ens3.pt",
    "ens-all": ALL,
    "big + ens-all": "ckpt_big.pt|" + ALL,
}


def members(spec):
    return [m for g in spec.split("|") for m in g.split("+")]


def combine(spec, get):
    """get(ckpt) -> (P, nz); equal weight per group, mean within group."""
    P, nz = 0.0, 0.0
    groups = spec.split("|")
    for g in groups:
        outs = [get(m) for m in g.split("+")]
        P = P + np.mean([o[0] for o in outs], 0) / len(groups)
        nz = nz + np.mean([o[1] for o in outs], 0) / len(groups)
    return P, nz


def main():
    ckpts = sorted({m for s in CANDS.values() for m in members(s)})
    for ck in ckpts:  # cache TTA probabilities on dev (explore/cache.py), once per checkpoint
        tag = ck.replace(".pt", "")
        if not os.path.exists(os.path.join(ROOT, "explore", f"cache_dev_{tag}_t8.npz")):
            subprocess.run([sys.executable, "cache.py", ck, "8", "dev"], cwd=os.path.join(ROOT, "explore"), check=True)
    caches = {ck: np.load(os.path.join(ROOT, "explore", f"cache_dev_{ck.replace('.pt', '')}_t8.npz")) for ck in ckpts}
    data = load("dev")
    from quick_eval import single

    r = np.random.default_rng(777)
    ones = [single(r, D) for D in (2, 3, 5, 10, 16) for _ in range(8)]
    models = {ck: Ours(ck, 8) for ck in ckpts}
    one_probs = {ck: [models[ck].probs(x) for x in ones] for ck in ckpts}
    out = {}
    for name, spec in CANDS.items():
        rows = {}
        for i, (m, subs) in enumerate(data):
            v = []
            for j, (x, y) in enumerate(subs):
                P, nz = combine(spec, lambda ck: (caches[ck][f"P{i}_{j}"].astype(float), caches[ck][f"n{i}_{j}"].astype(float)))
                v.append(ari(y, decode(P, nz > 0.5)))
            rows[m["name"]] = float(np.mean(v))
        a = np.mean([v for n, v in rows.items() if n.endswith("(2-D)")])
        b = np.mean([v for n, v in rows.items() if not n.endswith("(2-D)")])
        one = []
        for k in range(len(ones)):
            P, nz = combine(spec, lambda ck: one_probs[ck][k])
            lab = decode(P, nz > 0.5)
            one.append(len(set(lab[lab >= 0].tolist())) <= 1)
        out[name] = {"dev": float((a + b) / 2), "2-D": float(a), "hi-D": float(b), "one-cluster": float(np.mean(one)), "spec": spec}
        print(f"{name:<16} dev {out[name]['dev']:.3f}  2-D {a:.3f}  hi-D {b:.3f}  one-cluster {np.mean(one):.0%}", flush=True)
    json.dump(out, open(os.path.join(HERE, "dev_scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

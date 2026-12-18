"""Fast evaluation of many trained tests (repeat seeds and leave-one-family-out).

    python eval_runs.py runs/*.pt

For each checkpoint:
  - calibrate on its OWN training families (5% per family, take the max)
  - false-alarm rate on: its excluded family (if any), the 8 never-seen shapes,
    and the v1 held-out shapes
  - detection rate on 2 Gaussians (d = 2, 3, 4), moons, rings, never-seen multi
Writes results/runs.json and results/runs.md (mean and spread across seeds).
"""

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import datasets  # noqa: E402
from prior2 import FAMILIES, HELDOUT2_NULLS, heldout2_multi, single  # noqa: E402
from shapes import ALTS, HELDOUT_NULLS, two_gaussians  # noqa: E402
from train_test import load  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
REPS = int(os.environ.get("REPS", 200))


@torch.no_grad()
def scores(net, xs):
    return np.concatenate([torch.sigmoid(net(torch.from_numpy(np.stack(xs[i : i + 100])).to(dev))[0]).float().cpu().numpy() for i in range(0, len(xs), 100)])


def evaluate(path):
    ck = torch.load(path, map_location="cpu")
    net = load(path, dev)
    exc = ck.get("exclude", "")
    fams = [f for f in FAMILIES if f != exc]
    tau = max(float(np.quantile(scores(net, datasets(lambda n, r, f=f: single(n, r, f), "cal2 " + f, 300, salt=3)), 0.95)) for f in fams)
    fa = lambda fn, name: float(np.mean(scores(net, datasets(fn, name, REPS, salt=4)) > tau))  # noqa: E731
    res = {"path": os.path.basename(path), "exclude": exc, "seed": ck.get("seed"), "tau": tau}
    if exc:
        res["FA on excluded family"] = fa(lambda n, r: single(n, r, exc), "exc " + exc)
    res["FA never-seen (avg of 8)"] = float(np.mean([fa(f, k) for k, f in HELDOUT2_NULLS.items()]))
    res["FA v1 held-out (avg of 8)"] = float(np.mean([fa(f, k) for k, f in HELDOUT_NULLS.items()]))
    for d in (2, 3, 4):
        res[f"Detect 2 Gaussians d={d}"] = fa(two_gaussians(d), f"g{d}")
    res["Detect moons"] = fa(ALTS["Two moons"], "moons")
    res["Detect rings"] = fa(ALTS["Concentric rings"], "rings")
    res["Detect never-seen multi"] = fa(heldout2_multi, "h2multi")
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    rows = [evaluate(p) for p in sys.argv[1:]]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, "results", "runs.json"), "w"), indent=1)
    keys = [k for k in rows[0] if k.startswith(("FA", "Detect"))]
    L = ["# Repeat seeds and leave-one-family-out", "", "| Run | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for r in rows:
        L.append(f"| {r['path']} | " + " | ".join(f"{r[k]:.1%}" if k in r else "" for k in keys) + " |")
    seeds = [r for r in rows if not r["exclude"]]
    if len(seeds) > 1:
        L.append("| **Seeds: mean ± sd** | " + " | ".join(f"**{np.mean([r[k] for r in seeds]):.1%} ± {np.std([r[k] for r in seeds]):.1%}**" if k in seeds[0] else "" for k in keys) + " |")
    lofo = [r for r in rows if r["exclude"]]
    if lofo:
        L += ["", f"Leave-one-family-out: false alarms on the family left out of training, averaged over {len(lofo)} runs: "
              f"**{np.mean([r['FA on excluded family'] for r in lofo]):.1%}** (worst {max(r['FA on excluded family'] for r in lofo):.1%}, "
              f"{max(lofo, key=lambda r: r['FA on excluded family'])['exclude']})."]
    open(os.path.join(HERE, "results", "runs.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

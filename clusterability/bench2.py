"""Benchmark the v2 learned test (rich prior) against v1 and the classic tests.

    ../.venv/bin/python bench2.py [reps]

Calibration: threshold = max over the v2 prior's 11 single-cluster families of
each family's 95th percentile score (so every TRAINING family stays at <= 5%).
Nothing below the line "held-out" is used in training or calibration.
"""

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import DELTAS, _classic_job, datasets, heldout_alt  # noqa: E402
from prior2 import FAMILIES, HELDOUT2_NULLS, heldout2_multi, single  # noqa: E402
from shapes import ALTS, HELDOUT_NULLS, TRAIN_NULLS, two_gaussians  # noqa: E402

warnings.filterwarnings("ignore")


def main(reps=100):
    import torch

    from train_test import load

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nets = {"Learned test v2 (rich prior)": load(os.path.join(HERE, "struct2.pt"), dev), "Learned test v1": load(os.path.join(HERE, "struct.pt"), dev)}
    old = json.load(open(os.path.join(HERE, "results", "bench.json")))

    @torch.no_grad()
    def scores(net, xs):
        return np.concatenate([torch.sigmoid(net(torch.from_numpy(np.stack(xs[i : i + 50])).to(dev))[0]).cpu().numpy() for i in range(0, len(xs), 50)])

    # calibration: v2 on its own training families; v1 keeps its old threshold
    cal = {f: scores(nets["Learned test v2 (rich prior)"], datasets(lambda n, r, f=f: single(n, r, f), "cal2 " + f, 400, salt=3)) for f in FAMILIES}
    per = {f: float(np.quantile(s, 0.95)) for f, s in cal.items()}
    tau = {"Learned test v2 (rich prior)": max(per.values()), "Learned test v1": old["tau_max"]}
    print("v2 threshold", tau["Learned test v2 (rich prior)"], "| per family:", {k: round(v, 3) for k, v in per.items()}, flush=True)

    nulls = {
        **{f"[v1 train] {k}": v for k, v in TRAIN_NULLS.items()},
        **{f"[v1 held-out] {k}": v for k, v in HELDOUT_NULLS.items()},
        **{f"[never seen by either] {k}": v for k, v in HELDOUT2_NULLS.items()},
    }
    alts = {
        **{f"2 Gaussians, d={d}": two_gaussians(d) for d in DELTAS},
        **ALTS,
        "Held-out shapes, K=2..4": heldout_alt,
        "Never-seen shapes, K=2..4": lambda n, r: heldout2_multi(n, r),
    }
    rows = {}
    todo = {}
    for k, fn in {**nulls, **alts}.items():
        old_key = k.replace("[v1 train]", "[train]").replace("[v1 held-out]", "[held-out]")
        xs = datasets(fn, old_key, reps, salt=2)  # same data as bench.py where names match
        rows[k] = {name: float(np.mean(scores(net, xs) > tau[name])) for name, net in nets.items()}
        if old_key in old["rows"] and old["reps"] == reps:
            rows[k].update({m: v for m, v in old["rows"][old_key].items() if not m.startswith("Learned")})
        else:
            todo[k] = xs
    print(f"classic tests needed for {len(todo)} new rows", flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name, res in pool.imap_unordered(_classic_job, todo.items()):
            rows[name].update(res)
            print("  done", name, flush=True)

    out = {"reps": reps, "tau": tau, "per_family_tau": per, "nulls": list(nulls), "alts": list(alts), "rows": rows}
    json.dump(out, open(os.path.join(HERE, "results", "bench2.json"), "w"), indent=1)
    methods = ["Learned test v2 (rich prior)", "Learned test v1", "Dip test (distances)", "Dip test (PCA)", "Gap statistic", "GMM + BIC", "Hopkins > 0.75"]
    L = [f"# Clusterability benchmark v2 ({reps} fresh datasets of 250 points per row)", ""]
    L += ["## False alarms on ONE-cluster data (lower is better; target about 5%)", ""]
    L += ["| One-cluster shape | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for k in nulls:
        L.append(f"| {k} | " + " | ".join(f"{rows[k][m]:.0%}" for m in methods) + " |")
    for lab, pre in (("v1 held-out", "[v1 held-out]"), ("never seen by either", "[never seen")):
        ks = [k for k in nulls if k.startswith(pre)]
        L.append(f"| **Average, {lab}** | " + " | ".join(f"**{np.mean([rows[k][m] for k in ks]):.0%}**" for m in methods) + " |")
        L.append(f"| **Worst, {lab}** | " + " | ".join(f"**{max(rows[k][m] for k in ks):.0%}**" for m in methods) + " |")
    L += ["", "## Detection rate on data WITH clusters (higher is better)", ""]
    L += ["| Multi-cluster data | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for k in alts:
        L.append(f"| {k} | " + " | ".join(f"{rows[k][m]:.0%}" for m in methods) + " |")
    open(os.path.join(HERE, "results", "bench2.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)

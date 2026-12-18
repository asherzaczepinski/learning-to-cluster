"""Head-to-head: learned clusterability test vs classic tests.

    ../.venv/bin/python bench.py [reps]

1. Calibrate the learned test: pick the score threshold so that on EVERY
   training null family at most 5% of fresh one-cluster datasets are flagged
   (the max over families of each family's 95th percentile). No held-out
   family is used for calibration.
2. On fresh data, measure for every method:
   - false-alarm rate on each one-cluster family (training and held-out shapes)
   - detection rate (power) on two Gaussians vs separation, and on multi-cluster sets
     including clusters built from held-out shapes.
Writes results/bench.json, results/bench.md and two figures.
"""

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from shapes import ALTS, HELDOUT_NULLS, TRAIN_NULLS, make, two_gaussians  # noqa: E402

warnings.filterwarnings("ignore")
N = 250
DELTAS = [0, 1, 2, 2.5, 3, 3.5, 4, 5, 6]


def heldout_alt(n, r):
    """2-4 clusters, each one a held-out shape, spread apart."""
    fams = list(HELDOUT_NULLS.values())
    k = int(r.integers(2, 5))
    sizes = np.full(k, n // k)
    sizes[0] += n - sizes.sum()
    pts, centers = [], []
    spread = 1.6 * np.sqrt(k) + 0.8
    for s in sizes:
        for _ in range(50):
            c = r.uniform(-spread, spread, 2)
            if all(np.linalg.norm(c - q) > 2.6 for q in centers):
                break
        centers.append(c)
        p = fams[r.integers(len(fams))](s, r)
        p = (p - p.mean(0)) / (np.abs(p - p.mean(0)).max() + 1e-9)
        pts.append(p * 0.9 + c)
    return np.concatenate(pts)


def families():
    nulls = {**{f"[train] {k}": v for k, v in TRAIN_NULLS.items()}, **{f"[held-out] {k}": v for k, v in HELDOUT_NULLS.items()}}
    alts = {**{f"2 Gaussians, d={d}": two_gaussians(d) for d in DELTAS}, **ALTS, "Held-out shapes, K=2..4": heldout_alt}
    return nulls, alts


def datasets(fn, name, reps, salt):
    r = np.random.default_rng(10_000 * salt + sum(map(ord, name)))
    return [make(fn, N, r) for _ in range(reps)]


def _classic_job(args):
    from classic_tests import TESTS

    name, xs = args
    return name, {t: float(np.mean([bool(f(x)) for x in xs])) for t, f in TESTS.items()}


def main(reps=100):
    import torch

    from train_test import load

    sys.path.insert(0, os.path.join(HERE, "..", "proto"))
    from model import decode

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = load(os.path.join(HERE, "struct.pt"), dev)

    @torch.no_grad()
    def scores(xs):
        out = []
        for i in range(0, len(xs), 50):
            out.append(torch.sigmoid(net(torch.from_numpy(np.stack(xs[i : i + 50])).to(dev))[0]).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def pair_k_gt1(xs):
        """The flat clusterer's own answer: does decoding its pair matrix give more than one cluster
        (counting clusters with at least 5% of the points)?"""
        res = []
        for x in xs:
            _, pair, nl = net(torch.from_numpy(x[None]).to(dev))
            P = torch.sigmoid(pair[0]).cpu().numpy()
            lab = decode(P, torch.sigmoid(nl[0]).cpu().numpy() > 0.5)
            _, cnt = np.unique(lab[lab >= 0], return_counts=True)
            res.append((cnt >= 0.05 * len(x)).sum() > 1)
        return float(np.mean(res))

    # 1. calibration on fresh training-family nulls only
    cal = {k: scores(datasets(v, k, 400, salt=1)) for k, v in TRAIN_NULLS.items()}
    tau_max = float(max(np.quantile(s, 0.95) for s in cal.values()))
    tau_pool = float(np.quantile(np.concatenate(list(cal.values())), 0.95))
    print(f"threshold (per-family 5%): {tau_max:.4f}   (pooled 5%): {tau_pool:.4f}", flush=True)

    # 2. evaluation on fresh data
    nulls, alts = families()
    allf = {**nulls, **alts}
    t0 = time.time()
    data = {k: datasets(v, k, reps, salt=2) for k, v in allf.items()}
    rows = {}
    for k, xs in data.items():
        s = scores(xs)
        rows[k] = {
            "Learned test": float(np.mean(s > tau_max)),
            "Learned test (pooled cal.)": float(np.mean(s > tau_pool)),
            "Learned clusterer K>1": pair_k_gt1(xs),
        }
    print(f"learned methods done in {time.time() - t0:.0f}s; running classic tests on {os.cpu_count()} cores", flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name, res in pool.imap_unordered(_classic_job, data.items()):
            rows[name].update(res)
            print("  done", name, flush=True)
    out = {"n": N, "reps": reps, "tau_max": tau_max, "tau_pool": tau_pool, "nulls": list(nulls), "alts": list(alts), "rows": rows}
    json.dump(out, open(os.path.join(HERE, "results", "bench.json"), "w"), indent=1)
    report(out)


def report(out):
    rows, nulls, alts = out["rows"], out["nulls"], out["alts"]
    methods = list(next(iter(rows.values())).keys())
    order = ["Learned test", "Learned clusterer K>1", "Dip test (distances)", "Dip test (PCA)", "Gap statistic", "GMM + BIC", "Hopkins > 0.75", "Learned test (pooled cal.)"]
    methods = [m for m in order if m in methods]
    L = [f"# Clusterability benchmark (n = {out['n']} points, {out['reps']} fresh datasets per row)", ""]
    L += ["## False alarms on ONE-cluster data (lower is better; a valid 5% test should stay near 5%)", ""]
    L += ["| One-cluster shape | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for k in nulls:
        L.append(f"| {k} | " + " | ".join(f"{rows[k][m]:.0%}" for m in methods) + " |")
    tr = [k for k in nulls if k.startswith("[train]")]
    ho = [k for k in nulls if k.startswith("[held-out]")]
    for lab, ks in (("Worst training shape", tr), ("Worst held-out shape", ho)):
        L.append(f"| **{lab}** | " + " | ".join(f"**{max(rows[k][m] for k in ks):.0%}**" for m in methods) + " |")
    for lab, ks in (("Average, held-out shapes", ho),):
        L.append(f"| **{lab}** | " + " | ".join(f"**{np.mean([rows[k][m] for k in ks]):.0%}**" for m in methods) + " |")
    L += ["", "## Detection rate on data WITH clusters (higher is better)", ""]
    L += ["| Multi-cluster data | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for k in alts:
        L.append(f"| {k} | " + " | ".join(f"{rows[k][m]:.0%}" for m in methods) + " |")
    open(os.path.join(HERE, "results", "bench.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    figures(out, methods)


def figures(out, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = out["rows"]
    col = {"Learned test": "#7B5CFA", "Learned clusterer K>1": "#B7A6FF", "Dip test (distances)": "#2F6FEB", "Dip test (PCA)": "#0B9BBE", "Gap statistic": "#E89A0C", "GMM + BIC": "#E5407A", "Hopkins > 0.75": "#8A93AD", "Learned test (pooled cal.)": "#D9CFFF"}
    ms = [m for m in methods if "pooled" not in m]
    # power curve
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in ms:
        ax.plot(DELTAS, [rows[f"2 Gaussians, d={d}"][m] for d in DELTAS], "-o", ms=4, lw=2.6 if m == "Learned test" else 1.6, color=col[m], label=m)
    ax.axhline(0.05, color="#19213A", ls=":", lw=1)
    ax.set_xlabel("distance between the two Gaussian centers (in standard deviations)")
    ax.set_ylabel("share flagged as 'has clusters'")
    ax.set_title("Power: two equal Gaussian blobs")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "results", "power.png"), dpi=130)
    # false alarms per family
    nulls = out["nulls"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        ax.bar(np.arange(len(nulls)) + i * w - 0.4 + w / 2, [rows[k][m] for k in nulls], w, color=col[m], label=m)
    ax.axhline(0.05, color="#19213A", ls=":", lw=1)
    ax.set_xticks(np.arange(len(nulls)), [k.replace("[train] ", "").replace("[held-out] ", "*") for k in nulls], rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("false-alarm rate")
    ax.set_title("False alarms on one-cluster data (* = shape never seen in training)")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "results", "false_alarms.png"), dpi=130)
    print("figures saved")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)

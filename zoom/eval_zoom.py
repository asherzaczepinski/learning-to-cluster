"""Zoom-in clustering vs one pass vs classic recursive splitting.

    ../.venv/bin/python eval_zoom.py [datasets_per_suite]
"""

import os
import sys
import time
import warnings

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from multiscale import multiscale  # noqa: E402
from zoom import Zoomer  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import task  # noqa: E402

warnings.filterwarnings("ignore")
N = 300
SUITES = [("multiscale", "Multi-scale (tiny groups + big ones)"), ("scenes", "Random scenes"), ("noisy", "+ noise"), ("moons", "Moons"), ("rings", "Rings"), ("spirals", "Spirals"), ("unseen", "Never-seen shapes")]


def dip_split(x, depth=0):
    """Classic rival (DipMeans / G-means style): split with k-means(2) while the
    dip test on the group's main direction says it isn't one lump."""
    import diptest

    n = len(x)
    if n < 24 or depth > 6:
        return np.zeros(n, int)
    xc = x - x.mean(0)
    v = np.linalg.svd(xc, full_matrices=False)[2][0]
    if diptest.diptest(xc @ v)[1] >= 0.05:
        return np.zeros(n, int)
    sub = KMeans(2, n_init=4, random_state=0).fit_predict(x)
    out, nxt = np.zeros(n, int), 0
    for c in (0, 1):
        idx = np.where(sub == c)[0]
        inner = dip_split(x[idx], depth + 1)
        out[idx] = inner + nxt
        nxt += inner.max() + 1
    return out


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def kcount(lab, n):
    _, cnt = np.unique(lab[lab >= 0], return_counts=True)
    return int((cnt >= max(3, 0.02 * n)).sum())


def main(reps=40):
    Z = Zoomer()
    print(f"thresholds: merge {Z.tau_merge:.4f}, sure-to-split {Z.tau_sure:.4f}", flush=True)
    M = {
        "Zoom-in (split + merge)": lambda x, k: Z.cluster(x)[0],
        "Zoom-in (split only)": lambda x, k: Z.cluster(x, merge=False)[0],
        "One pass (transformer)": lambda x, k: Z.flat(x),
        "HDBSCAN": lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x),
        "Dip-test splitting (DipMeans-style)": lambda x, k: dip_split(x),
        "k-means (given true K)": lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x),
    }
    rows, kacc, secs = {m: {} for m in M}, {m: {} for m in M}, {m: 0.0 for m in M}
    for si, (s, _) in enumerate(SUITES):
        r = np.random.default_rng(700 + si)
        data = [multiscale(N, r) if s == "multiscale" else task(N, r, s) for _ in range(reps)]
        for name, f in M.items():
            a, h = [], []
            for x, y in data:
                k = len(set(y[y >= 0].tolist()))
                t = time.time()
                lab = f(x, k)
                secs[name] += time.time() - t
                a.append(ari(y, lab))
                h.append(kcount(lab, N) == k)
            rows[name][s], kacc[name][s] = np.mean(a), np.mean(h)
        print("done", s, flush=True)
    r = np.random.default_rng(99)
    ones = [task(N, r, "one") for _ in range(reps)]
    single = {name: np.mean([kcount(f(x, 1), N) == 1 for x, _ in ones]) for name, f in M.items() if "given" not in name}

    L = [f"# Zoom-in clustering ({reps} fresh datasets per column, {N} points, mean ARI)", ""]
    L += ["| Method | " + " | ".join(t for _, t in SUITES) + " | Avg |", "|---|" + "---:|" * (len(SUITES) + 1)]
    for m in M:
        v = [rows[m][s] for s, _ in SUITES]
        L.append(f"| {m} | " + " | ".join(f"{a:.2f}" for a in v) + f" | **{np.mean(v):.2f}** |")
    L += ["", "## Right number of clusters", "", "| Method | " + " | ".join(t for _, t in SUITES) + " | One blob says 1 |", "|---|" + "---:|" * (len(SUITES) + 1)]
    for m in M:
        if "given" in m:
            continue
        L.append(f"| {m} | " + " | ".join(f"{kacc[m][s]:.0%}" for s, _ in SUITES) + f" | {single[m]:.0%} |")
    L += ["", "## Time per dataset", ""] + [f"- {m}: {1000 * secs[m] / (reps * len(SUITES)):.0f} ms" for m in M]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", "zoom.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    picture(Z)


def picture(Z):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = np.array(["#2F6FEB", "#E5407A", "#10A374", "#E89A0C", "#7B5CFA", "#0B9BBE", "#F2661F", "#5B6683", "#B8860B", "#8E44AD"])
    r = np.random.default_rng(3)
    fig, ax = plt.subplots(3, 4, figsize=(15, 11))
    for row in range(3):
        x, y, nt = multiscale(N, r, return_tiny=True)
        box = x[y < nt]  # the tiny groups are labels 0..nt-1
        lo, hi = box.min(0), box.max(0)
        pad = 0.3 * (hi - lo).max()
        labs = [("Truth", y), ("One pass", Z.flat(x)), ("Zoom-in", Z.cluster(x)[0])]
        tiny = y < nt
        for c, (t, L) in enumerate(labs):
            a = ax[row, c]
            col = np.where(L >= 0, pal[np.maximum(L, 0) % 10], "#C2C8D4")
            a.scatter(x[:, 0], x[:, 1], c=col, s=7)
            a.set_xlim(lo[0] - pad, hi[0] + pad), a.set_ylim(lo[1] - pad, hi[1] + pad)
            a.set_title(f"{t}, zoomed on the tiny groups\nwhole-dataset ARI {ari(y, L):.2f}" if c else f"{t}, zoomed on the tiny groups ({nt} groups)", fontsize=9)
            a.set_xticks([]), a.set_yticks([])
        a = ax[row, 3]
        a.scatter(x[:, 0], x[:, 1], c=pal[y % 10], s=5)
        a.add_patch(plt.Rectangle((lo[0] - pad, lo[1] - pad), hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, fill=False, ec="k", lw=1.2))
        a.set_title("Whole dataset (box = the zoomed area)", fontsize=9)
        a.set_xticks([]), a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "results", "zoom_examples.png"), dpi=100)
    print("saved results/zoom_examples.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)

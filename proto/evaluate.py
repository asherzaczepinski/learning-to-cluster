"""Score the trained model against classic algorithms on fresh puzzles.

    ../.venv/bin/python evaluate.py            # table -> results/scores.md, figure -> results/gallery.png

Metric: Adjusted Rand Index (ARI) on the non-noise points. 1 = perfect, 0 = no
better than random labels. ARI ignores what the clusters are called, so it is
fair to methods that number their clusters differently.

Some baselines get the true number of clusters handed to them ("oracle K").
That's a big advantage; the model and HDBSCAN have to work it out themselves.
"""

import os
import time
import warnings

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from data import task
from model import PairClusterer, predict

warnings.filterwarnings("ignore")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
SUITES = [
    ("scenes", "Mixed shapes (like training)"),
    ("noisy", "Mixed shapes + 10% noise"),
    ("moons", "Two moons"),
    ("rings", "Concentric rings"),
    ("spirals", "Interlocking spirals"),
    ("unseen", "Never-seen shapes"),
]


def load(path="ckpt.pt"):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = PairClusterer(d=a["d"], layers=a["layers"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck["step"]


def k_of(lab, n):
    """Clusters that hold at least 2% of the points."""
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    return int((cnt >= max(3, 0.02 * n)).sum())


def kmeans_sil(x):
    best, bl = -2, None
    for k in range(2, 11):
        lab = KMeans(k, n_init=4, random_state=0).fit_predict(x)
        s = silhouette_score(x, lab)
        if s > best:
            best, bl = s, lab
    return bl


def gmm_bic(x):
    best, bl = np.inf, None
    for k in range(1, 11):
        g = GaussianMixture(k, n_init=2, random_state=0).fit(x)
        b = g.bic(x)
        if b < best:
            best, bl = b, g.predict(x)
    return bl


def spectral(x, k):
    if k == 1:
        return np.zeros(len(x), int)
    return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x)


def methods(model):
    return {
        "Transformer (ours)": lambda x, k: predict(model, x, dev)[0],
        "HDBSCAN": lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x),
        "GMM + BIC": lambda x, k: gmm_bic(x),
        "k-means + silhouette": lambda x, k: kmeans_sil(x),
        "k-means (oracle K)": lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x),
        "Spectral (oracle K)": lambda x, k: spectral(x, k),
    }


def main(n_tasks=50, n=250):
    os.makedirs("results", exist_ok=True)
    model, step = load()
    M = methods(model)
    rows, kacc, secs = {}, {}, {m: 0.0 for m in M}
    for si, (suite, _) in enumerate(SUITES):
        r = np.random.default_rng(1000 + si)
        data = [task(n, r, suite) for _ in range(n_tasks)]
        for name, f in M.items():
            ari, hit = [], []
            for x, y in data:
                k = len(set(y[y >= 0].tolist()))
                t = time.time()
                lab = f(x, k)
                secs[name] += time.time() - t
                keep = y >= 0
                ari.append(adjusted_rand_score(y[keep], lab[keep]))
                hit.append(k_of(lab, n) == k)
            rows.setdefault(name, {})[suite] = np.mean(ari)
            kacc.setdefault(name, {})[suite] = np.mean(hit)
        print("done", suite, flush=True)

    # "is there any structure at all?" test: single-cluster datasets
    r = np.random.default_rng(77)
    ones = [task(n, r, "one") for _ in range(n_tasks)]
    single = {name: np.mean([k_of(f(x, 1), n) == 1 for x, _ in ones]) if "silhouette" not in name and "oracle" not in name else None for name, f in M.items()}

    total = len(SUITES) * n_tasks
    lines = [
        f"# Scores (model after {step:,} training steps)",
        "",
        f"Mean ARI over {n_tasks} fresh datasets per column, {n} points each. Higher is better; 1.00 is perfect.",
        "",
        "| Method | " + " | ".join(t for _, t in SUITES) + " | Average |",
        "|---|" + "---:|" * (len(SUITES) + 1),
    ]
    for name in M:
        v = [rows[name][s] for s, _ in SUITES]
        lines.append(f"| {name} | " + " | ".join(f"{a:.2f}" for a in v) + f" | **{np.mean(v):.2f}** |")
    lines += [
        "",
        "## Did it find the right number of clusters?",
        "",
        "Share of datasets where the method's cluster count (clusters holding at least 2% of points) matched the truth.",
        "Oracle methods are given K, so they are left out.",
        "",
        "| Method | " + " | ".join(t for _, t in SUITES) + " | Single-blob data says 1 |",
        "|---|" + "---:|" * (len(SUITES) + 1),
    ]
    for name in M:
        if "oracle" in name:
            continue
        one = single[name]
        lines.append(
            f"| {name} | " + " | ".join(f"{kacc[name][s]:.0%}" for s, _ in SUITES) + f" | {'n/a (min K=2)' if one is None else f'{one:.0%}'} |"
        )
    lines += ["", "## Speed", "", "Average time per dataset on this Mac (the model runs on the M4 GPU).", ""]
    for name in M:
        lines.append(f"- {name}: {1000 * secs[name] / total:.0f} ms")
    open("results/scores.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    gallery(model, M)


def gallery(model, M, n=300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = np.array(["#2F6FEB", "#E5407A", "#10A374", "#E89A0C", "#7B5CFA", "#0B9BBE", "#F2661F", "#5B6683", "#B8860B", "#8E44AD", "#16A085", "#C0392B"])
    cols = ["Truth", "Transformer (ours)", "What the model sees", "HDBSCAN", "GMM + BIC", "k-means (oracle K)"]
    suites = SUITES
    fig, ax = plt.subplots(len(suites), len(cols), figsize=(3.0 * len(cols), 3.0 * len(suites)))
    for i, (suite, title) in enumerate(suites):
        r = np.random.default_rng(5 + i)
        x, y = task(n, r, suite)
        k = len(set(y[y >= 0].tolist()))
        lab, P = predict(model, x, dev)
        for j, c in enumerate(cols):
            a = ax[i, j]
            a.set_xticks([]), a.set_yticks([])
            if c == "What the model sees":
                q = int(np.argmax(P.sum(1) * (y >= 0)))
                sc = a.scatter(x[:, 0], x[:, 1], c=P[q], s=9, cmap="magma_r", vmin=0, vmax=1)
                a.scatter(*x[q], s=160, marker="*", c="#00C2FF", edgecolors="k", linewidths=0.8, zorder=5)
                a.set_title("P(same cluster as the star)", fontsize=9)
                continue
            L = y if c == "Truth" else lab if c.startswith("Transformer") else M[c](x, k)
            col = np.where(L[:, None] >= 0, pal[np.maximum(L, 0) % len(pal)][:, None], "#C9CED8")[:, 0]
            a.scatter(x[:, 0], x[:, 1], c=col, s=9)
            ari = adjusted_rand_score(y[y >= 0], L[y >= 0])
            a.set_title(c if c == "Truth" else f"{c}\nARI {ari:.2f}", fontsize=9)
            if j == 0:
                a.set_ylabel(title, fontsize=11)
    plt.tight_layout()
    plt.savefig("results/gallery.png", dpi=110)
    print("saved results/gallery.png")


if __name__ == "__main__":
    import sys

    main(n_tasks=int(sys.argv[1]) if len(sys.argv) > 1 else 50)

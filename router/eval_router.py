"""Does routing between algorithms beat picking one?

    ../.venv/bin/python eval_router.py

For each test suite (mean ARI on non-noise points):
  - every expert on its own
  - "Best single algorithm (oracle)": per dataset, the expert that scored best.
    No real method can beat this by picking ONE algorithm; it's the ceiling for
    any algorithm selector.
  - the router (classic experts only) and router + its own opinion
  - the end-to-end transformer (no experts)
Also saves a picture of which algorithm each region trusts.
"""

import os
import sys

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from experts import EXPERTS  # noqa: E402
from model import PairClusterer, decode  # noqa: E402
from experts import coassign as coassign_np  # noqa: E402
from router import coassign_t, load  # noqa: E402

SUITES = [("mixed_hard", "Hard mixed (touching blobs + moons)"), ("mixed", "Mixed-type scenes"), ("scenes", "Random scenes"), ("noisy", "+ noise"), ("moons", "Moons"), ("rings", "Rings"), ("spirals", "Spirals"), ("unseen", "Never-seen shapes")]
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def lwca(E, theta=0.4):
    """Locally Weighted Co-Association (Huang et al. 2018): each cluster in each
    base partition is weighted by how consistent it is with the other partitions."""
    E = E.copy()
    M, n = E.shape
    for m in range(M):  # noise points become their own singleton clusters
        neg = E[m] < 0
        E[m, neg] = E[m].max() + 1 + np.arange(neg.sum())
    W = np.zeros((n, n))
    for m in range(M):
        eci = np.zeros(n)
        for c in np.unique(E[m]):
            idx = E[m] == c
            H = 0.0
            for m2 in range(M):
                if m2 == m:
                    continue
                _, cnt = np.unique(E[m2, idx], return_counts=True)
                p = cnt / cnt.sum()
                H -= (p * np.log2(p)).sum()
            eci[idx] = np.exp(-H / (theta * M))
        W += (E[m][:, None] == E[m][None, :]) * eci[:, None]
    return W / M


def cut_k(S, k):
    """Average-linkage cut of a similarity matrix into exactly k clusters."""
    from sklearn.cluster import AgglomerativeClustering

    D = 1 - (S + S.T) / 2
    np.fill_diagonal(D, 0)
    return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(np.clip(D, 0, None))


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def main():
    T = np.load(os.path.join(HERE, os.environ.get("TEST", "test.npz")))
    routers = {}
    for name, f in (("Router v2 (smooth, hard-scene training)", "router_v2.pt"), ("Global router v2", "router_global_v2.pt"), ("Router (classic experts only)", "router.pt"), ("Global router (one trust vector per dataset)", "router_global.pt"), ("Router + own opinion", "router_self.pt")):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            routers[name] = load(p, dev)
    ck = torch.load(os.path.join(HERE, "..", "proto", "ckpt.pt"), map_location="cpu")
    e2e = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"])
    e2e.load_state_dict(ck["model"])
    e2e = e2e.to(dev).eval()

    table, usage = {}, {}
    for s, title in SUITES:
        X, Y, E = T[f"{s}_X"], T[f"{s}_Y"].astype(int), T[f"{s}_E"].astype(int)
        per_exp = np.array([[ari(Y[d], E[d, a]) for a in range(len(EXPERTS))] for d in range(len(X))])
        row = {EXPERTS[a]: per_exp[:, a].mean() for a in range(len(EXPERTS))}
        row["Best single algorithm (oracle)"] = per_exp.max(1).mean()
        ks = [len(set(Y[d][Y[d] >= 0].tolist())) for d in range(len(X))]
        row["Equal-weight blend (given true K)"] = np.mean([ari(Y[d], cut_k(coassign_np(E[d]).mean(0), ks[d])) for d in range(len(X))])
        row["LWCA 2018 (given true K)"] = np.mean([ari(Y[d], cut_k(lwca(E[d]), ks[d])) for d in range(len(X))])
        with torch.no_grad():
            for name, m in routers.items():
                scores, gates = [], []
                for d in range(len(X)):
                    S, g = m(torch.from_numpy(X[d : d + 1]).to(dev), coassign_t(torch.from_numpy(E[d : d + 1]).to(dev)))
                    S = S[0].cpu().numpy()
                    scores.append(ari(Y[d], decode(S, np.zeros(len(S), bool))))
                    gates.append(g[0].cpu().numpy().mean(0))
                row[name] = np.mean(scores)
                usage[(s, name)] = np.mean(gates, 0)
            sc = []
            for d in range(len(X)):
                lg, nl = e2e(torch.from_numpy(X[d : d + 1]).to(dev))
                P = torch.sigmoid(lg[0]).cpu().numpy()
                sc.append(ari(Y[d], decode(P, torch.sigmoid(nl[0]).cpu().numpy() > 0.5)))
            row["End-to-end transformer"] = np.mean(sc)
        table[s] = row
        print("done", s, flush=True)

    methods = list(next(iter(table.values())).keys())
    first = ["Router v2 (smooth, hard-scene training)", "Global router v2", "Router (classic experts only)", "Global router (one trust vector per dataset)", "Best single algorithm (oracle)", "LWCA 2018 (given true K)", "Equal-weight blend (given true K)", "Router + own opinion", "End-to-end transformer"]
    methods = [m for m in first if m in methods] + [m for m in methods if m not in first]
    L = [f"# Router vs picking one algorithm ({len(T['mixed_X'])} fresh datasets per column, 200 points, mean ARI)", ""]
    L += ["| Method | " + " | ".join(t for _, t in SUITES) + " | Avg |", "|---|" + "---:|" * (len(SUITES) + 1)]
    for m in methods:
        v = [table[s][m] for s, _ in SUITES]
        L.append(f"| {m} | " + " | ".join(f"{a:.2f}" for a in v) + f" | **{np.mean(v):.2f}** |")
    if usage:
        L += ["", "## Which algorithms the router leans on (average trust per point)", ""]
        name = next(iter(routers))
        L += ["| Expert | " + " | ".join(t for _, t in SUITES) + " |", "|---|" + "---:|" * len(SUITES)]
        for a, ex in enumerate(EXPERTS):
            L.append(f"| {ex} | " + " | ".join(f"{usage[(s, name)][a]:.0%}" for s, _ in SUITES) + " |")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", os.environ.get("OUT", "router.md")), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    if routers:
        picture(T, routers[next(iter(routers))])


def picture(T, m):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = ["#2F6FEB", "#E5407A", "#10A374", "#E89A0C", "#7B5CFA", "#0B9BBE", "#F2661F", "#5B6683"]
    fam = {"k-means": "#2F6FEB", "HDBSCAN": "#E5407A", "Spectral": "#10A374"}
    fig, ax = plt.subplots(3, 4, figsize=(14, 10.5))
    for row in range(3):
        d = row * 7
        s = os.environ.get("PICT", "mixed"); x, y, e = T[f"{s}_X"][d], T[f"{s}_Y"][d].astype(int), T[f"{s}_E"][d].astype(int)
        with torch.no_grad():
            S, g = m(torch.from_numpy(x[None]).to(dev), coassign_t(torch.from_numpy(e[None]).to(dev)))
        S, g = S[0].cpu().numpy(), g[0].cpu().numpy()
        lab = decode(S, np.zeros(len(S), bool))
        top = g[:, : len(EXPERTS)].argmax(1)
        best = max(range(len(EXPERTS)), key=lambda a: ari(y, e[a]))
        panels = [
            ("Truth", [pal[v % 8] for v in y]),
            (f"Best single algorithm: {EXPERTS[best]}\nARI {ari(y, e[best]):.2f}", [pal[v % 8] if v >= 0 else "#C2C8D4" for v in e[best]]),
            ("Which algorithm each point trusts", [fam[EXPERTS[t].split(' ')[0]] for t in top]),
            (f"Router result\nARI {ari(y, lab):.2f}", [pal[v % 8] for v in lab]),
        ]
        for c, (title, col) in enumerate(panels):
            a = ax[row, c]
            a.scatter(x[:, 0], x[:, 1], c=col, s=10)
            a.set_title(title, fontsize=10)
            a.set_xticks([]), a.set_yticks([])
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=v, label=k) for k, v in fam.items()], loc="lower center", ncol=3, frameon=False, title="Trusted algorithm family (3rd column)")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(os.path.join(HERE, "results", "router_map.png"), dpi=110)
    print("saved results/router_map.png")


if __name__ == "__main__":
    main()

"""The big evaluation of the universal clusterer (and zoom-in on top of it).

    ../.venv/bin/python eval_universal.py [checkpoint]

Suites (fresh seeds, never used in training):
  2-D classics     scenes, +noise, moons, rings, spirals, never-seen shapes, multi-scale
  new puzzle types many clusters, overlap, density, unbalanced, nested, chains (2-D)
  higher dims      Gaussian blobs, 2-D shapes bent into D dims, hidden clusters (D = 3, 5, 10, 16)
  real             56 two-dimensional benchmark sets + 12 higher-dimensional ones
Methods: universal (one pass), universal + zoom-in (2-D only), the 2-D specialist (clusterer v2),
the high-D specialist, HDBSCAN, GMM+BIC, k-means and spectral (both handed the true K).
Paired bootstrap 95% CIs: universal vs HDBSCAN and vs the specialists.
"""

import copy
import gzip
import json
import os
import sys
import warnings

import torch
import numpy as np
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "zoom", "realdata", "clusterability"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from data import task  # noqa: E402
from hd import DMAX, task_hd  # noqa: E402
from model import PairClusterer, decode  # noqa: E402
from multiscale import multiscale  # noqa: E402
from paired import boot_ci  # noqa: E402
from universal import sample  # noqa: E402
from zoom import Zoomer  # noqa: E402

warnings.filterwarnings("ignore")
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
CKPT = sys.argv[1] if len(sys.argv) > 1 else "ckpt_universal.pt"
SMOKE = os.environ.get("SMOKE") == "1"  # tiny run to catch bugs
R = (lambda n: 2) if SMOKE else (lambda n: n)


def load(path):
    ck = torch.load(os.path.join(HERE, path), map_location="cpu")
    src = {**ck["args"], **{k: ck[k] for k in ("in_dim", "sigma") if k in ck}}  # older checkpoints keep these at top level
    kw = {k: src[k] for k in ("d", "layers", "heads", "in_dim", "sigma") if k in src}
    m = PairClusterer(**kw)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


UNI, uni_ck = load(CKPT)
SPEC2, _ = load("ckpt2.pt")
SPECHD, _ = load("ckpt_hd.pt")


def pad(x):
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, : x.shape[1]] = x
    return out


@torch.no_grad()
def run(m, x):
    xin = pad(x) if m.B.shape[0] == DMAX else ((x - x.mean(0)) / (x.std() + 1e-9)).astype(np.float32)
    lg, nl = m(torch.from_numpy(xin[None]).to(dev))
    return decode(torch.sigmoid(lg[0]).float().cpu().numpy(), torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5)


fr = json.load(open(os.path.join(ROOT, "zoom", "results", "fragments.json")))
ZU = Zoomer(clusterer=CKPT)
ZU.tau_sure = fr["fragment_calibrated_sure_threshold"]


def gmm_bic(x):
    best, lab = np.inf, np.zeros(len(x), int)
    for k in range(1, 11):
        try:
            g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x)
        except ValueError:
            continue
        b = g.bic(x)
        if b < best:
            best, lab = b, g.predict(x)
    return lab


def spectral(x, k):
    if k < 2:
        return np.zeros(len(x), int)
    try:
        return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x)
    except Exception:
        return KMeans(k, n_init=4, random_state=0).fit_predict(x)


def methods(D):
    M = {"Universal (one pass)": lambda x, k: run(UNI, x)}
    if D == 2:
        M["Universal + zoom-in"] = lambda x, k: ZU.cluster(x.astype(np.float32), merge=False)[0]
        M["2-D specialist (clusterer v2)"] = lambda x, k: run(SPEC2, x)
    M["High-D specialist"] = lambda x, k: run(SPECHD, x)
    M["HDBSCAN"] = lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x)
    M["GMM + BIC"] = lambda x, k: gmm_bic(x)
    M["k-means (given K)"] = lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x)
    M["Spectral (given K)"] = spectral
    return M


def ari(y, lab):
    keep = y >= 0
    return adjusted_rand_score(y[keep], lab[keep])


def score(data, D):
    M = methods(D)
    return {m: np.array([ari(y, f(x, max(1, len(set(y[y >= 0].tolist()))))) for x, y in data]) for m, f in M.items()}


def main():
    res, per = {}, {}
    # 2-D classics + multi-scale
    for i, s in enumerate(["scenes", "noisy", "moons", "rings", "spirals", "unseen", "multiscale"]):
        r = np.random.default_rng(90_000 + i)
        data = [multiscale(300, r) if s == "multiscale" else task(300, r, s) for _ in range(R(40))]
        per[f"2-D: {s}"] = score(data, 2)
        print("done", s, flush=True)
    # new puzzle types (2-D), fresh seeds
    for i, kind in enumerate(["many", "overlap", "density", "unbalanced", "nested", "chains"]):
        r = np.random.default_rng(91_000 + i)
        data = []
        for _ in range(R(30)):
            x, y, _, _ = sample(300, r, 2, kind)
            data.append((x[:, :2].astype(float), y))
        per[f"new type: {kind}"] = score(data, 2)
        print("done", kind, flush=True)
    # single-cluster answer rate
    r = np.random.default_rng(92_000)
    singles = [sample(300, r, 2, "single")[:2] for _ in range(R(40))]
    one_rate = {m: float(np.mean([len(set(f(x[:, :2], 1)[f(x[:, :2], 1) >= 0].tolist())) <= 1 for x, _ in singles])) for m, f in methods(2).items() if "given" not in m}
    # higher dimensions
    for kind in ("hd_blobs", "embedded", "hidden"):
        for D in (3, 5, 10, 16):
            r = np.random.default_rng(93_000 + 31 * D + len(kind))
            data = []
            for _ in range(R(30)):
                if kind == "embedded":
                    x, y = task_hd(300, r, D, "embedded")
                    data.append((x[:, :D].astype(float), y))
                else:
                    x, y, _, d = sample(300, r, D, kind)
                    data.append((x[:, :d].astype(float), y))
            per[f"{D}-D: {kind}"] = score(data, D)
            print("done", kind, D, flush=True)
    # real datasets
    d = os.path.join(ROOT, "realdata", "data")
    real_names = []
    files = sorted(f for f in os.listdir(d) if f.endswith(".data.gz"))
    if SMOKE:
        files = files[:2] + [f for f in files if f.startswith("hd_")][:2]
    for f in files:
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, f.replace(".data.gz", ".labels0.gz"))), dtype=int) - 1
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > DMAX:
                x = PCA(DMAX).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, f)))
        data = []
        for _ in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = x[idx]
            data.append(((xs - xs.mean(0)) / (xs.std() + 1e-12), y[idx]))
        sc = score(data, x.shape[1])
        name = f"real: {f.replace('.data.gz', '').replace('hd_', '').replace('__', '/')} ({x.shape[1]}-D)"
        per[name] = {m: np.array([v.mean()]) for m, v in sc.items()}
        if name not in real_names:  # hepta is downloaded twice; count each dataset once
            real_names.append(name)
        print("done", name, flush=True)

    allm = list(methods(2))
    for k, v in per.items():
        res[k] = {m: float(v[m].mean()) for m in allm if m in v}

    def avg(keys, m):
        vals = [res[k][m] for k in keys if m in res[k]]
        return float(np.mean(vals)) if vals else float("nan")

    groups = {
        "2-D classics": [k for k in res if k.startswith("2-D:") and "multiscale" not in k],
        "Multi-scale": ["2-D: multiscale"],
        "New puzzle types (2-D)": [k for k in res if k.startswith("new type")],
        "Higher dimensions (3-16)": [k for k in res if "-D: " in k and not k.startswith("2-D") and not k.startswith("real")],
        "Real, 2-D (56)": [k for k in real_names if "(2-D)" in k],
        "Real, 3-60 features (15)": [k for k in real_names if "(2-D)" not in k],
    }
    # paired CIs on real data: universal vs others (per-dataset means)
    cis = {}
    for gname in ("Real, 2-D (56)", "Real, 3-60 features (15)"):
        ks = groups[gname]
        u = np.array([res[k]["Universal (one pass)"] for k in ks])
        for m in ("HDBSCAN", "2-D specialist (clusterer v2)", "High-D specialist", "Spectral (given K)"):
            vals = [res[k].get(m) for k in ks]
            if any(v is None for v in vals):
                continue
            cis[(gname, m)] = boot_ci(u - np.array(vals))
    L = [f"# Universal clusterer: full evaluation ({CKPT}, {uni_ck.get('puzzles', 0):,} training puzzles, "
         f"{sum(p.numel() for p in UNI.parameters()) / 1e6:.1f}M parameters)", "",
         "## Summary (mean ARI; 1.00 = perfect)", "", "| Group | " + " | ".join(allm) + " |", "|---|" + "---:|" * len(allm)]
    for g, ks in groups.items():
        L.append(f"| **{g}** | " + " | ".join(f"{avg(ks, m):.3f}" if not np.isnan(avg(ks, m)) else "n/a" for m in allm) + " |")
    L += ["", "## Real data: universal minus other method (bootstrap 95% CI over datasets)", "", "| Data | Compared with | Difference [95% CI] |", "|---|---|---:|"]
    for (g, m), dci in cis.items():
        L.append(f"| {g} | {m} | {dci[0]:+.3f} [{dci[1]:+.3f}, {dci[2]:+.3f}]{' *' if dci[1] > 0 else ''} |")
    L += ["", "## Says &ldquo;one cluster&rdquo; on single-cluster data", ""] + [f"- {m}: {v:.0%}" for m, v in one_rate.items()]
    L += ["", "## Every suite", "", "| Suite | " + " | ".join(allm) + " |", "|---|" + "---:|" * len(allm)]
    for k in res:
        L.append(f"| {k} | " + " | ".join(f"{res[k][m]:.2f}" if m in res[k] else "" for m in allm) + " |")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = os.path.splitext(os.path.basename(CKPT))[0]
    tag += "_smoke" if SMOKE else ""
    open(os.path.join(HERE, "results", f"eval_{tag}.md"), "w").write("\n".join(L) + "\n")
    json.dump({"res": res, "groups": groups, "one_rate": one_rate, "cis": {f"{g} | {m}": v for (g, m), v in cis.items()}}, open(os.path.join(HERE, "results", f"eval_{tag}.json"), "w"), indent=1)
    print("\n".join(L[: 12 + len(cis) + 6]))


if __name__ == "__main__":
    main()

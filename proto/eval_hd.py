"""Higher-dimension benchmark.

Key question (Asher's idea): is it better to look at ALL the dimensions, or to
squash the data down to 2-D first (PCA) and cluster that?

Synthetic: blobs / 2-D shapes tilted+warped into D dims / hidden clusters, at
D = 3, 5, 10, 16 (30 fresh datasets each, 300 points).
Real: 8 UCI datasets (wine, wdbc, ...) + 4 FCPS 3-D shape sets, standardized,
reduced to 16 features with PCA when wider, 3 x 400-point subsamples.

    ../.venv/bin/python eval_hd.py
"""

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
sys.path.insert(0, HERE)
from hd import DMAX, task_hd  # noqa: E402
from model import PairClusterer, decode  # noqa: E402

warnings.filterwarnings("ignore")
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def load(path, **kw):
    ck = torch.load(os.path.join(HERE, path), map_location="cpu")
    m = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"], **kw)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


HD = load("ckpt_hd.pt", in_dim=DMAX, sigma=1.0)
TWO = load("ckpt2.pt")


@torch.no_grad()
def run(m, x):
    lg, nl = m(torch.from_numpy(x.astype(np.float32)[None]).to(dev))
    return decode(torch.sigmoid(lg[0]).cpu().numpy(), torch.sigmoid(nl[0]).cpu().numpy() > 0.5)


def pad(x):
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, : x.shape[1]] = x
    return out


def squash2(x):
    z = PCA(2).fit_transform(x)
    return ((z - z.mean(0)) / (z.std() + 1e-9)).astype(np.float32)


def gmm_bic(x):
    best, lab = np.inf, None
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
    return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x)


M = {
    "Transformer, all dimensions": lambda x, k: run(HD, pad(x)),
    "Transformer, squashed to 2-D first": lambda x, k: run(TWO, squash2(x)),
    "HDBSCAN": lambda x, k: HDBSCAN(min_cluster_size=10).fit_predict(x),
    "GMM + BIC": lambda x, k: gmm_bic(x),
    "k-means (given true K)": lambda x, k: KMeans(k, n_init=4, random_state=0).fit_predict(x),
    "Spectral (given true K)": spectral,
}


def ari(y, lab):
    keep = y >= 0
    return adjusted_rand_score(y[keep], lab[keep])


def main():
    res = {}
    for kind in ("blobs", "embedded", "hidden"):
        for D in (3, 5, 10, 16):
            r = np.random.default_rng(1000 * D + len(kind))
            data = [task_hd(300, r, D, kind) for _ in range(30)]
            data = [(x[:, :D], y) for x, y in data]
            key = f"{kind}, D={D}"
            res[key] = {m: float(np.mean([ari(y, f(x, len(set(y[y >= 0].tolist())))) for x, y in data])) for m, f in M.items()}
            print(key, {k: round(v, 2) for k, v in res[key].items()}, flush=True)
    d = os.path.join(HERE, "..", "realdata", "data")
    for f in sorted(os.listdir(d)):
        if not (f.startswith("hd_") and f.endswith(".data.gz")):
            continue
        name = f[3 : -len(".data.gz")]
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, f.replace(".data.gz", ".labels0.gz"))), dtype=int) - 1
        x = (x - x.mean(0)) / (x.std(0) + 1e-9)
        if x.shape[1] > DMAX:
            x = PCA(DMAX).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, name)))
        per = {m: [] for m in M}
        for _ in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            k = len(set(y[idx][y[idx] >= 0].tolist()))
            for m, fn in M.items():
                per[m].append(ari(y[idx], fn(x[idx], k)))
        key = f"real: {name.replace('__', '/')} ({x.shape[1]}-D)"
        res[key] = {m: float(np.mean(v)) for m, v in per.items()}
        print(key, {k: round(v, 2) for k, v in res[key].items()}, flush=True)
    json.dump(res, open(os.path.join(HERE, "results", "hd.json"), "w"), indent=1)
    syn = [k for k in res if not k.startswith("real")]
    real = [k for k in res if k.startswith("real")]
    L = ["# Higher dimensions: all dimensions vs squashed to 2-D (mean ARI)", "", "| Data | " + " | ".join(M) + " |", "|---|" + "---:|" * len(M)]
    for k in res:
        L.append(f"| {k} | " + " | ".join(f"{res[k][m]:.2f}" for m in M) + " |")
    for lab, ks in (("Average, synthetic", syn), ("Average, real", real)):
        L.append(f"| **{lab}** | " + " | ".join(f"**{np.mean([res[k][m] for k in ks]):.2f}**" for m in M) + " |")
    open(os.path.join(HERE, "results", "hd.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-2:]))


if __name__ == "__main__":
    main()

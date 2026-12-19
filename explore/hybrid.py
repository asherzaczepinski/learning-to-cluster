"""Exploration: our model picks K, then a k-means / GMM partition with that K; or P judges between them."""
import os, sys, warnings
import torch  # noqa: F401
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "final"))
from run import load, ari  # noqa: E402
from decoders import avglink, W_of, score  # noqa: E402

tag = sys.argv[1]
for g in ("dev", "gmix"):
    cache = np.load(os.path.join(HERE, f"cache_{g}_{tag}.npz"))
    rows = {}
    for i, (m, subs) in enumerate(load(g)):
        rec = {}
        for j, (x, y) in enumerate(subs):
            P, nz = cache[f"P{i}_{j}"].astype(float), cache[f"n{i}_{j}"].astype(float)
            base = avglink(P, 0.5, noise=nz > 0.5)
            sizes = np.bincount(base[base >= 0]) if (base >= 0).any() else np.array([1])
            K = int((sizes >= max(5, 0.02 * len(x))).sum()) or 1  # clusters that are not crumbs
            km = KMeans(K, n_init=4, random_state=0).fit_predict(x) if K > 1 else np.zeros(len(x), int)
            gm = GaussianMixture(K, n_init=2, reg_covar=1e-4, random_state=0).fit(x).predict(x) if K > 1 else np.zeros(len(x), int)
            W = W_of(P)
            c = {"base": base, "kmeans(K_ours)": km, "gmm(K_ours)": gm}
            out = dict(c)
            out["judge(base, km, gmm)"] = c[max(c, key=lambda k: score(W, c[k]))]
            out["hiD: kmeans(K_ours), 2D: base"] = km if x.shape[1] > 2 else base
            out["hiD: gmm(K_ours), 2D: base"] = gm if x.shape[1] > 2 else base
            for k, v in out.items():
                rec.setdefault(k, []).append(ari(y, v))
        rows[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
    ns = sorted(rows)
    print(g)
    for k in rows[ns[0]]:
        if g == "dev":
            a = np.mean([rows[n][k] for n in ns if n.endswith("(2-D)")]); b = np.mean([rows[n][k] for n in ns if not n.endswith("(2-D)")])
            print(f"  {k:<34} dev {(a+b)/2:.3f}  2-D {a:.3f}  hi-D {b:.3f}")
        else:
            print(f"  {k:<34} gmix {np.mean([rows[n][k] for n in ns]):.3f}")

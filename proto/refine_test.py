"""Asher (Dec 20): the transformer gives the starting guess, then several classical fits (Gaussian mixtures with different
shapes) polish it by EM, and the best fit wins. Quick test, NO training, DEV data.

For each dev dataset, 3 random samples of 400 points; nearest neighbour spreads labels to all points:
  s1 alone (one view)
  GMM from scratch, BIC over 1-10 groups (the usual baseline)
  polish s1: Gaussian mixture started from s1's groups (their means and shapes), shape = full / diag / spherical / tied
  polish + BIC over shapes (same number of groups as s1)
  polish + BIC over shapes and groups (s1's count, one fewer, one more)
  oracle: best of s1 and every polished variant (what a perfect chooser could reach)

    python refine_test.py
"""

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SHAPES = ["full", "diag", "spherical", "tied"]


def polish(args):
    """z [n, D], s1 labels -> {variant: labels} (CPU)."""
    from sklearn.mixture import GaussianMixture

    z, lab = args
    out = {}
    groups = sorted(set(lab[lab >= 0].tolist()))
    K = max(1, len(groups))
    best_gmm, lab_gmm = np.inf, np.zeros(len(z), int)
    for c in range(1, 11):
        try:
            g = GaussianMixture(c, n_init=2, reg_covar=1e-4, random_state=0).fit(z)
            if g.bic(z) < best_gmm:
                best_gmm, lab_gmm = g.bic(z), g.predict(z)
        except ValueError:
            pass
    out["GMM from scratch (BIC 1-10)"] = lab_gmm
    means = np.array([z[lab == g].mean(0) for g in groups]) if groups else z.mean(0, keepdims=True)
    fits = {}
    for shape in SHAPES:
        for k in sorted({max(1, K - 1), K, K + 1}):
            try:
                if k == K:
                    g = GaussianMixture(k, covariance_type=shape, means_init=means, reg_covar=1e-4, random_state=0, max_iter=200).fit(z)
                else:  # one group fewer or more: start from k-means++ seeded near s1's guess
                    g = GaussianMixture(k, covariance_type=shape, reg_covar=1e-4, random_state=0, max_iter=200, n_init=2).fit(z)
                fits[(shape, k)] = (g.bic(z), g.predict(z))
            except ValueError:
                pass
    for shape in SHAPES:
        if (shape, K) in fits:
            out[f"polish s1, {shape}"] = fits[(shape, K)][1]
    same_k = {s: fits[(s, K)] for s in SHAPES if (s, K) in fits}
    if same_k:
        out["polish + BIC over shapes"] = min(same_k.values(), key=lambda t: t[0])[1]
    if fits:
        out["polish + BIC over shapes and groups"] = min(fits.values(), key=lambda t: t[0])[1]
    return out


def main():
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import KNeighborsClassifier

    from eval_grid import full_sets
    from hd import DMAX
    from model import decode
    from train_convention import load_conv

    m = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), "cuda")
    res = {}
    with Pool(int(os.environ.get("PROCS", 20))) as pool:
        for name, x, y, r in full_sets():
            samples, jobs = [], []
            for seed in range(3):
                i = np.random.default_rng([seed, len(x)]).choice(len(x), min(400, len(x)), replace=False)
                xs = x[i]
                z = (xs - xs.mean(0)) / (xs.std() + 1e-9)
                xp = np.zeros((1, len(i), DMAX), np.float32)
                xp[0, :, :x.shape[1]] = z
                t = torch.from_numpy(xp).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, nl = m(t, torch.ones(t.shape[:2], device="cuda"))
                lab = decode(torch.sigmoid(lg[0]).float().cpu().numpy(), torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5)
                samples.append((i, lab)), jobs.append((z, lab))
            acc = {}
            for (i, lab), variants in zip(samples, pool.map(polish, jobs)):
                variants = {"s1 alone": lab, **variants}
                mm = y >= 0
                sc = {}
                for k, lb in variants.items():
                    keep = lb >= 0
                    full = KNeighborsClassifier(1).fit(x[i][keep], lb[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                    sc[k] = float(adjusted_rand_score(y[mm], full[mm])) if mm.any() else 0.0
                sc["oracle (best of s1 and polished)"] = max(v for k, v in sc.items() if k == "s1 alone" or k.startswith("polish"))
                for k, v in sc.items():
                    acc.setdefault(k, []).append(v)
            res[name] = {k: float(np.mean(v)) for k, v in acc.items()}
            print(f"{name:<34} s1 {res[name]['s1 alone']:.3f}  GMM {res[name]['GMM from scratch (BIC 1-10)']:.3f}  "
                  f"polish+BIC {res[name].get('polish + BIC over shapes', 0):.3f}  oracle {res[name]['oracle (best of s1 and polished)']:.3f}", flush=True)
    keys = list(next(iter(res.values())))
    L = ["# Asher: transformer start + classical polish (Gaussian mixtures of different shapes, EM), DEV data, no training", "",
         "3 samples of 400 points per dataset, nearest neighbour for the rest. s1 one view.", "",
         "| Version | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for k in ("polish + BIC over shapes", "polish + BIC over shapes and groups"):
        d2 = np.array([v[k] - v["s1 alone"] for n, v in res.items() if n.endswith("(2-D)")])
        dh = np.array([v[k] - v["s1 alone"] for n, v in res.items() if not n.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        L.append(f"\n{k} minus s1: {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (higher-D {dh.mean():+.3f}, 2-D {d2.mean():+.3f})")
    open(os.path.join(HERE, "results", "refine_test.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "refine_test.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

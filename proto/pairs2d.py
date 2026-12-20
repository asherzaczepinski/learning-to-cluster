"""Asher's 7th idea (Dec 20): cluster in EVERY 2-D pair of features with the 2-D-strong model (s1), then decide which
pairs to focus on and combine them. Quick test, NO training, DEV data with 3+ features only.

For each dataset, 3 random samples of 400 points; s1 gives same-group probabilities in every feature pair (i, j).
A pair's "clearness" = spread of its probabilities (a plane that shows groups has many near-0 and near-1 pairs; a
plane with one blob has all near 1). Combining rules (hand-made stand-ins for the transformer that would learn to focus):
  all pairs   - mean over every pair
  top-k       - mean over the k clearest pairs (k = number of features)
  weighted    - weights = softmax(clearness / 0.05)
  top-k + s1  - average of top-k and s1 on all features at once
Baseline: s1 on all features at once, same samples, one view. Every point gets its nearest sampled point's group.

    python pairs2d.py
"""

import json
import os
import sys
import warnings
from itertools import combinations

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_grid import full_sets  # noqa: E402  (puts final/ on the path)
from hd import DMAX  # noqa: E402
from model import decode  # noqa: E402
from run import ari  # noqa: E402
from train_convention import load_conv  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def probs(m, xs):
    """xs: [P, n, d] -> pair probabilities [P, n, n] and noise probabilities [P, n] (each input rescaled like Ours)."""
    xs = (xs - xs.mean(1, keepdims=True)) / (xs.std(axis=(1, 2), keepdims=True) + 1e-9)
    pad = np.zeros((xs.shape[0], xs.shape[1], DMAX), np.float32)
    pad[..., :xs.shape[2]] = xs
    Ps, Ns = [], []
    for i in range(0, len(pad), 16):
        t = torch.from_numpy(pad[i:i + 16]).to(DEV)
        lg, nl = m(t, torch.ones(t.shape[:2], device=DEV))
        Ps.append(torch.sigmoid(lg).float().cpu().numpy()), Ns.append(torch.sigmoid(nl).float().cpu().numpy())
    return np.concatenate(Ps), np.concatenate(Ns)


def main():
    from sklearn.neighbors import KNeighborsClassifier

    m = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), DEV)
    rules = ["s1, all features at once", "all pairs", "top-k", "weighted", "top-k + s1"]
    out = {}
    for name, x, y, r in full_sets():
        if name.endswith("(2-D)"):
            continue
        D = x.shape[1]
        pairs = list(combinations(range(D), 2))
        rec = {"n": len(x), "D": D, "pairs": len(pairs)}
        acc = {k: [] for k in rules}
        for seed in range(3):
            i = np.random.default_rng([seed, len(x)]).choice(len(x), min(400, len(x)), replace=False)
            xs = x[i].astype(np.float32)
            Pf, Nf = probs(m, xs[None])
            Pp, Np = probs(m, np.stack([xs[:, list(p)] for p in pairs]))
            off = ~np.eye(len(xs), dtype=bool)
            clear = np.array([P[off].std() for P in Pp])
            k = min(D, len(pairs))
            top = np.argsort(-clear)[:k]
            w = np.exp((clear - clear.max()) / 0.05)
            w /= w.sum()
            combos = {"s1, all features at once": (Pf[0], Nf[0]),
                      "all pairs": (Pp.mean(0), Np.mean(0)),
                      "top-k": (Pp[top].mean(0), Np[top].mean(0)),
                      "weighted": ((w[:, None, None] * Pp).sum(0), (w[:, None] * Np).sum(0)),
                      "top-k + s1": ((Pp[top].mean(0) + Pf[0]) / 2, (Np[top].mean(0) + Nf[0]) / 2)}
            for kname, (P, N) in combos.items():
                lab = decode(P, N > 0.5)
                keep = lab >= 0
                full = KNeighborsClassifier(1).fit(xs[keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                acc[kname].append(ari(y, full))
        rec.update({k: float(np.mean(v)) for k, v in acc.items()})
        out[name] = rec
        print(f"{name:<32} D {D:2d} pairs {len(pairs):3d}  " + "  ".join(f"{k}: {rec[k]:.3f}" for k in rules), flush=True)
    L = ["# Asher's every-pair idea, quick test (no training): s1 in every 2-D feature pair, DEV data with 3+ features", "",
         f"{len(out)} datasets, 3 samples of 400 points each, nearest neighbour for the rest. k = number of features.", "",
         "| Rule | mean ARI | wins vs s1 all-at-once |", "|---|---:|---:|"]
    for k in rules:
        L.append(f"| {k} | {np.mean([v[k] for v in out.values()]):.3f} | {sum(v[k] > v[rules[0]] + 1e-9 for v in out.values())}/{len(out)} |")
    open(os.path.join(HERE, "results", "eval_pairs2d.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", "eval_pairs2d.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

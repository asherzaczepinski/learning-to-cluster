"""Asher (Dec 20): a transformer looks at the dataset and gives the ensemble's vote split directly (its "first guess"),
no searching at test time. Trained by gradient descent on dev half A (answers known), judged on dev half B.

One token per model in the pool: how that model sees this sample (mean / spread of its pair probabilities, share of
pairs above 1/2, share of points it calls noise, how many groups it finds, how far it is from the other models'
average) + which model it is; plus the dataset's feature count and size. A small plain transformer -> vote shares
(softmax). Loss: pair cross-entropy of the weighted vote against the true groups (every pair of the 400 points).
Uses evolve.py's cache (400 points, 8 rotated views).

    python gate_test.py
"""

import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "results", "evolve_cache")


def load(meta, names):
    pool = meta["pool"]
    items = []
    for n in names:
        e = meta["datasets"][n]
        y = np.array(e["y"])
        x = np.load(os.path.join(CACHE, e["x"]))
        for s in (0, 1):
            z = np.load(os.path.join(CACHE, e["samples"][f"400_{s}"]))
            P = np.stack([z[f"{m}|8#P"].astype(np.float32) for m in pool])          # [M, n, n]
            N = np.stack([z[f"{m}|8#N"].astype(np.float32) for m in pool])          # [M, n]
            off = ~np.eye(P.shape[1], dtype=bool)
            mean_all = P.mean(0)
            feats = []
            for j in range(len(pool)):
                p = P[j][off]
                k = len(set(_decode(P[j], N[j]).tolist()) - {-1})
                feats.append([p.mean(), p.std(), (p > 0.5).mean(), (N[j] > 0.5).mean(), np.log1p(k), np.abs(P[j] - mean_all)[off].mean()])
            items.append({"name": n, "P": P, "N": N, "f": np.array(feats, np.float32), "g": np.array([e["D"], np.log(len(x))], np.float32),
                          "yi": y[z["idx"]], "y": y, "x": x, "idx": z["idx"]})
    return items


def _decode(P, N, cut=0.5):
    from sklearn.cluster import AgglomerativeClustering

    keep = np.where(N < 0.5)[0]
    lab = np.full(len(P), -1)
    if len(keep) == 1:
        lab[keep] = 0
    elif len(keep) > 1:
        D = 1 - (P[np.ix_(keep, keep)] + P[np.ix_(keep, keep)].T) / 2
        np.fill_diagonal(D, 0)
        lab[keep] = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=1 - cut).fit_predict(D)
    return lab


class Gate(nn.Module):
    def __init__(self, M, d=32):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(6 + 2, d), nn.GELU(), nn.Linear(d, d))
        self.who = nn.Embedding(M, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def forward(self, f, g, prior):
        M = f.shape[0]
        h = self.inp(torch.cat([f, g.expand(M, -1)], -1)) + self.who.weight
        return torch.softmax(self.out(self.enc(h[None]))[0, :, 0] + torch.log(prior + 1e-6), 0)   # starts at the prior split


def score(it, w):
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import KNeighborsClassifier

    P = np.tensordot(w, it["P"], 1)
    N = np.tensordot(w, it["N"], 1)
    lab = _decode(P, N)
    k = lab >= 0
    full = KNeighborsClassifier(1).fit(it["x"][it["idx"]][k], lab[k]).predict(it["x"]) if k.any() else np.zeros(len(it["x"]), int)
    m = it["y"] >= 0
    return float(adjusted_rand_score(it["y"][m], full[m])) if m.any() else 0.0


def main():
    from evolve import halves

    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    pool = meta["pool"]
    A, B = halves(list(meta["datasets"]))
    trA, teB = load(meta, A), load(meta, B)
    fam6 = ["s1", "gauss", "ab_control", "ens1", "ens2", "ens3"]
    prior = torch.tensor([0.5 if m == "big" else (0.5 / 6 if m in fam6 else 0.0) for m in pool]) + 1e-3
    prior = prior / prior.sum()
    torch.manual_seed(0)
    gate = Gate(len(pool))
    opt = torch.optim.AdamW(gate.parameters(), 3e-3, weight_decay=0.05)
    bce = nn.BCELoss()
    for epoch in range(60):
        tot = 0.0
        for it in np.random.default_rng(epoch).permutation(len(trA)):
            it = trA[it]
            w = gate(torch.from_numpy(it["f"]), torch.from_numpy(it["g"]), prior)
            P = torch.einsum("m,mij->ij", w, torch.from_numpy(it["P"])).clamp(1e-5, 1 - 1e-5)
            yi = torch.from_numpy(it["yi"])
            real = yi >= 0
            same = ((yi[:, None] == yi[None, :]) & real[:, None] & real[None, :]).float()
            off = ~torch.eye(len(yi), dtype=torch.bool)
            loss = bce(P[off], same[off])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if epoch % 10 == 0:
            print(f"epoch {epoch}: train pair loss {tot / len(trA):.4f}", flush=True)
    gate.eval()
    res = {}
    shares = []
    with torch.no_grad():
        for it in teB:
            w = gate(torch.from_numpy(it["f"]), torch.from_numpy(it["g"]), prior).numpy()
            shares.append(w)
            r = res.setdefault(it["name"], {"fixed split": [], "TRANSFORMER FIRST GUESS": [], "best single model (oracle)": []})
            r["fixed split"].append(score(it, prior.numpy()))
            r["TRANSFORMER FIRST GUESS"].append(score(it, w))
            r["best single model (oracle)"].append(max(score(it, np.eye(len(pool))[j]) for j in range(len(pool))))
    res = {n: {k: float(np.mean(v)) for k, v in r.items()} for n, r in res.items()}
    keys = ["fixed split", "TRANSFORMER FIRST GUESS", "best single model (oracle)"]
    L = ["# Asher: transformer gives the vote split per dataset (first guess, no search). Trained on dev half A, judged on half B", "",
         f"Pool: {', '.join(pool)}. Fixed split = big 50% + six s1-family 50% (second test). 400 points, 8 views, cached answers.", "",
         "| Split | half B score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    avg = np.mean(shares, 0)
    L.append("\nAverage vote shares chosen on half B: " + ", ".join(f"{m} {s:.0%}" for m, s in sorted(zip(pool, avg), key=lambda t: -t[1])))
    open(os.path.join(HERE, "results", "gate_test.md"), "w").write("\n".join(L) + "\n")
    json.dump({"per_dataset": res, "shares": {it["name"] + f" #{i % 2}": dict(zip(pool, map(float, s))) for i, (it, s) in enumerate(zip(teB, shares))}},
              open(os.path.join(HERE, "results", "gate_test.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

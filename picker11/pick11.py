"""Picker v11 (picker11/PLAN.md): the same 11 options and clues; picks that PUNISH wrong guesses more, and an
attention picker with a "goes bad" head per method. Practice data: v4's file plus test 10's 40 sets (spent).

    python pick11.py gen      # test 10's sets -> results/practice10.npz (all 11 options, clues, scores; GPU)
    python pick11.py train    # R0 / A1 / A2 / B / B-noaux on the same leave-family-out folds, gate -> results/cv11.md
"""

import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker5"))
import pick5  # noqa: E402  (puts picker4/, picker/, proto/ on the path)
import pick4  # noqa: E402
from pick5 import ALL, NO, OPTIONS, PAIRS, assemble, boot, fit_pairwise, pick_vote, pred_pairwise  # noqa: E402

RES = os.path.join(HERE, "results")
LI = OPTIONS.index("LEIDEN")
Q = 0.25                      # PLAN.md 2: the cautious (pessimistic) quantile


# ---------------------------------------------------------------- practice problems from test 10's spent sets

def specs10():
    out = []
    for m in json.load(open(os.path.join(ROOT, "final10", "data", "manifest.json"))):
        fam = "t10:" + m["name"]
        out += [dict(kind="real-whole", src=m["name"], fam=fam, test="final10", seed=s, emb="t10") for s in (0, 1, 2)]
        nsub = 24 if m["K"] >= 4 else 6
        out += [dict(kind="real-subset", src=m["name"], fam=fam, test="final10", seed=j, sub=j, emb="t10") for j in range(nsub)]
    return out


def gen():
    os.makedirs(RES, exist_ok=True)
    pick4.RES = RES                       # never write into picker4/results
    pick4.specs = specs10
    pick4.gen()
    os.replace(os.path.join(RES, "practice4.npz"), os.path.join(RES, "practice10.npz"))
    os.replace(os.path.join(RES, "practice4_sources.json"), os.path.join(RES, "practice10_sources.json"))
    print("GEN11 DONE", flush=True)


def load():
    parts = [np.load(os.path.join(ROOT, "picker4", "results", "practice4.npz"))]
    p10 = os.path.join(RES, "practice10.npz")
    if os.path.exists(p10):
        parts.append(np.load(p10))
    D, B, PA, S = (np.concatenate([p[k] for p in parts]) for k in ("D", "B", "PA", "S"))
    META = [json.loads(m) for p in parts for m in p["META"]]
    return D, B, PA, S, META


# ---------------------------------------------------------------- A: cautious pairwise (quantile models)

def _qmodel(q):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=0)


def _fitq(F, t, idx, q):
    return _qmodel(q).fit(F[idx], t[idx])


def fit_cautious(F, S, tr):
    """for each pair (i, j): the 25th percentile of ARI_i - ARI_j and of ARI_j - ARI_i (= minus the 75th)"""
    from joblib import Parallel, delayed

    jobs = [(i, j, q) for i, j in PAIRS for q in (Q, 1 - Q)]
    ms = Parallel(pick5._jobs())(delayed(_fitq)(F, S[:, i] - S[:, j], tr, q) for i, j, q in jobs)
    return dict(zip(jobs, ms))


def cautious_margins(models, F):
    """M[n, i, j] = pessimistic margin of i over j (25th percentile of ARI_i - ARI_j)"""
    M = np.zeros((len(F), NO, NO))
    for i, j in PAIRS:
        M[:, i, j] = models[i, j, Q].predict(F)
        M[:, j, i] = -models[i, j, 1 - Q].predict(F)
    return M


def score_A1(M):
    return M.sum(2) / (NO - 1)              # an option's mean pessimistic margin over the others


def score_A2(M):
    """anchored at LEIDEN (the best single option in CV): stay unless some option's pessimistic margin over LEIDEN is
    above 0; then take the largest. Returned as scores so the vote works the same way."""
    sc = np.full((len(M), NO), -1.0)
    sc[:, LI] = 0.0
    m = M[:, :, LI].copy()
    m[:, LI] = -np.inf
    best = m.argmax(1)
    go = m[np.arange(len(M)), best] > 0
    sc[go, best[go]] = 1.0 + m[go, best[go]]
    return sc


# ---------------------------------------------------------------- B: attention picker with a "goes bad" head per method

def tokens(D, B, PA):
    """one token per method: its 12 clues, mean agreement, the clues minus the best method's, its agreement row; plus D"""
    agree = (PA.sum(2) - 1) / (NO - 1)
    C = np.concatenate([B, agree[:, :, None]], 2)
    return np.concatenate([C, C - C.max(1, keepdims=True), PA], 2).astype(np.float32), D.astype(np.float32)


class Norm:
    def fit(self, T, Dd):
        self.mt, self.st = T.reshape(-1, T.shape[2]).mean(0), T.reshape(-1, T.shape[2]).std(0) + 1e-6
        self.md, self.sd = Dd.mean(0), Dd.std(0) + 1e-6
        return self

    def __call__(self, T, Dd):
        return np.clip((T - self.mt) / self.st, -5, 5), np.clip((Dd - self.md) / self.sd, -5, 5)


def make_net(nt, nd, aux=True):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h = 64
            self.tok, self.dat = nn.Linear(nt, h), nn.Linear(nd, h)
            self.meth = nn.Parameter(torch.zeros(NO, h))
            layer = nn.TransformerEncoderLayer(h, 4, 128, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.score, self.bad, self.aux = nn.Linear(h, 1), nn.Linear(h, 1), aux

        def forward(self, T, Dd):
            x = torch.cat([self.dat(Dd)[:, None], self.tok(T) + self.meth], 1)
            z = self.enc(x)[:, 1:]
            return self.score(z)[..., 0], self.bad(z)[..., 0]

    return Net()


BAD = 0.10   # "goes bad" = this method scores more than 0.10 ARI below the best method on this problem


def fit_attention(T, Dd, S, tr, seed, aux=True, epochs=60):
    import torch

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nrm = Norm().fit(T[tr], Dd[tr])
    Tn, Dn = nrm(T[tr], Dd[tr])
    Tt, Dt = torch.tensor(Tn, device=dev), torch.tensor(Dn, device=dev)
    reg = torch.tensor(S[tr].max(1, keepdims=True) - S[tr], dtype=torch.float32, device=dev)   # regret of each method
    net = make_net(T.shape[2], Dd.shape[1], aux).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(tr), generator=g).split(256):
            b = b.to(dev)
            s, bad = net(Tt[b], Dt[b])
            loss = (torch.softmax(s, 1) * reg[b]).sum(1).mean()          # expected regret: a big miss costs a lot
            if aux:
                loss = loss + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(bad, (reg[b] > BAD).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net, nrm


def pred_attention(nets, T, Dd, aux=True):
    """mean over the ensemble of: log p(pick) + log p(not bad)"""
    import torch

    out = 0
    for net, nrm in nets:
        dev = next(net.parameters()).device
        Tn, Dn = nrm(T, Dd)
        with torch.no_grad():
            s, bad = net(torch.tensor(Tn, device=dev), torch.tensor(Dn, device=dev))
            sc = torch.log_softmax(s, 1)
            if aux:
                sc = sc + torch.nn.functional.logsigmoid(-bad)
        out = out + sc.cpu().numpy()
    return out / len(nets)


# ---------------------------------------------------------------- train: arms, gate (PLAN.md 3)

def train():
    from sklearn.model_selection import GroupKFold

    os.makedirs(RES, exist_ok=True)
    print("versions", json.dumps(pick4.versions()), flush=True)
    D, B, PA, S, META = load()
    smoke = bool(os.environ.get("SMOKE"))
    EP, NSEED = (2, 1) if smoke else (60, 5)
    if smoke:   # code check only (before gen): whole real rows + 1,200 random others, 2 epochs, 1 seed
        keep = np.unique(np.array([i for i, m in enumerate(META) if m["kind"] == "real-whole"]
                                  + np.random.default_rng(0).permutation(len(S))[:1200].tolist()))
        D, B, PA, S, META = D[keep], B[keep], PA[keep], S[keep], [META[i] for i in keep]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    emb = np.array([str(m["emb"]) for m in META])
    F = assemble(D, B, PA, ALL)
    T, Dd = tokens(D, B, PA)
    folds = list(GroupKFold(5).split(D, S, fam))
    gid = np.array([f"{k}|{s}|{e}" if k in pick5.WHOLE else f"row{i}" for i, (k, s, e) in enumerate(zip(kind, src, emb))])
    P = {k: np.zeros((len(S), NO)) for k in ("R0 v5 (pairwise + vote)", "A1 cautious pairwise + vote", "A2 Leiden unless surely better + vote",
                                             "B attention + bad heads + vote", "B- attention, no bad heads + vote")}
    for f, (tr, te) in enumerate(folds):
        P["R0 v5 (pairwise + vote)"][te] = pred_pairwise(fit_pairwise(F, S, tr), F[te])
        M = cautious_margins(fit_cautious(F, S, tr), F[te])
        P["A1 cautious pairwise + vote"][te] = score_A1(M)
        P["A2 Leiden unless surely better + vote"][te] = score_A2(M)
        for aux, k in ((True, "B attention + bad heads + vote"), (False, "B- attention, no bad heads + vote")):
            nets = [fit_attention(T, Dd, S, tr, seed, aux, EP) for seed in range(NSEED)]
            P[k][te] = pred_attention(nets, T[te], Dd[te], aux)
        print(f"fold {f + 1}/5 done", flush=True)

    def voted(sc):
        pk = np.zeros(len(sc), int)
        for g in np.unique(gid):
            r = np.where(gid == g)[0]
            pk[r] = pick_vote(sc[r])
        return S[np.arange(len(S)), pk], pk

    wr = kind == "real-whole"
    names = sorted(set(src[wr]))
    new = np.array([n in {m["src"] for m in META if m["emb"] == "t10"} for n in names])
    syn = np.isin(kind, ["synthetic", "synthetic8"])
    per_opt = np.array([S[wr & (src == n)].mean(0) for n in names])
    lei = per_opt[:, LI]
    got, per, pks = {}, {}, {}
    for k, sc in P.items():
        got[k], pks[k] = voted(sc)
        per[k] = np.array([got[k][wr & (src == n)].mean() for n in names])
    r0 = "R0 v5 (pairwise + vote)"
    out = {}
    L = ["# Picker v11: arms on the same leave-family-out folds (plan, gate: picker11/PLAN.md)", "",
         f"{len(S)} practice problems ({int((emb == 't10').sum())} from test 10's spent sets), {len(set(fam))} families; "
         f"whole real sets scored: {len(names)} ({int(new.sum())} of them test 10's).", "",
         "| Arm | whole real | vs R0 (v5) [95% CI] | vs LEIDEN alone [95% CI] | worst loss to LEIDEN | test-10 sets only | shapes |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for k in P:
        a, b = boot(per[k] - per[r0]), boot(per[k] - lei)
        sy = float(got[k][syn].mean())
        out[k] = {"real": float(per[k].mean()), "vs_r0": a, "vs_leiden": b, "syn": sy, "t10": float(per[k][new].mean())}
        L.append(f"| {k} | {per[k].mean():.3f} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | "
                 f"{(per[k] - lei).min():+.3f} | {per[k][new].mean():.3f} | {sy:.3f} |")
    cands = [k for k in P if k not in (r0, "B- attention, no bad heads + vote")]
    best = max(cands, key=lambda k: out[k]["real"])
    ok = out[best]["vs_r0"][1] > 0 and out[best]["vs_leiden"][1] > 0 and out[best]["syn"] >= out[r0]["syn"] - 0.01
    use = best if ok else "v5 (keep)"
    L += ["", f"LEIDEN alone {lei.mean():.3f} (test-10 sets {lei[new].mean():.3f}); GMM {per_opt[:, 0].mean():.3f}; perfect pick "
          f"{np.mean([S[wr & (src == n)].max(1).mean() for n in names]):.3f}.", "",
          f"Best arm: {best}. Rule (fixed before the run): interval vs R0 above 0, interval vs LEIDEN above 0, shapes not "
          f"more than 0.01 below R0 -> **{use}**. B- is a descriptive check of the bad heads, never chosen.", "",
          "How often each arm picks LEIDEN on whole real sets: " + ", ".join(
              f"{k.split(' ')[0]} {np.mean(pks[k][wr] == LI):.0%}" for k in P)]
    open(os.path.join(RES, "cv11_smoke.md" if smoke else "cv11.md"), "w").write("\n".join(L) + "\n")
    json.dump(out | {"best": best, "use": use}, open(os.path.join(RES, "cv11_smoke.json" if smoke else "cv11.json"), "w"), indent=1)
    print("\n".join(L), "\nTRAIN11 DONE", flush=True)


if __name__ == "__main__":
    {"gen": gen, "train": train}[sys.argv[1]]()

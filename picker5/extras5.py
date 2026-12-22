"""Paper extras on DEVELOPMENT data only (v4's practice file, the same leave-family-out folds as cv4 / cv5); never test
data, decides nothing:
1. the label-free "choose by an internal index" baselines of test 10's Amendment 1, scored like the pickers;
2. which clues matter: picker v5 (pairwise + vote) retrained with one group of clues removed (set to a constant).

    python extras5.py      # -> results/extras5.md, extras5.json
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "final10"))
import pick5  # noqa: E402
from pick5 import ALL, NO, OPTIONS, assemble, boot, fit_pairwise, pick_vote, pred_pairwise  # noqa: E402
from run10 import INDEX_PICKERS, index_picks  # noqa: E402

# B columns (pick4.blocks): 0 log groups, 1 largest share, 2 noise share, 3 silhouette, 4-8 stability (first, neighbour
# agreement is 5), 9 Calinski-Harabasz, 10 Davies-Bouldin, 11 evenness
GROUPS = {"data clues (size, dimension, spread, GMM fit signals, shape-model statistics)": ("D", None),
          "internal indices (silhouette, Calinski-Harabasz, Davies-Bouldin)": ("B", [3, 9, 10]),
          "stability over resamples": ("B", [4, 6, 7, 8]),
          "shape of the answer (groups, largest share, noise, evenness, neighbour agreement)": ("B", [0, 1, 2, 5, 11]),
          "agreement between the options' answers": ("PA", None)}


def main():
    from sklearn.model_selection import GroupKFold

    d = np.load(os.path.join(HERE, "..", "picker4", "results", "practice4.npz"))
    D, B, PA, S = d["D"], d["B"], d["PA"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    emb = np.array([str(m["emb"]) for m in META])
    folds = list(GroupKFold(5).split(D, S, fam))
    gid = np.array([f"{k}|{s}|{e}" if k in pick5.WHOLE else f"row{i}" for i, (k, s, e) in enumerate(zip(kind, src, emb))])
    wr = kind == "real-whole"
    names = sorted(set(src[wr]))
    syn = np.isin(kind, ["synthetic", "synthetic8"])

    def per_set(got):
        return np.array([got[wr & (src == n)].mean() for n in names])

    def voted(P):
        pk = np.zeros(len(P), int)
        for g in np.unique(gid):
            r = np.where(gid == g)[0]
            pk[r] = pick_vote(P[r])
        return S[np.arange(len(S)), pk]

    def cv(D_, B_, PA_):
        F = assemble(D_, B_, PA_, ALL)
        P = np.zeros((len(S), NO))
        for tr, te in folds:
            P[te] = pred_pairwise(fit_pairwise(F, S, tr), F[te])
        return voted(P)

    full = cv(D, B, PA)
    base = per_set(full)
    L = ["# Paper extras on development data (practice4.npz, cv4's folds; never test data)", "",
         f"Picker v5 (pairwise + vote) held out: whole real {base.mean():.3f}, shapes {full[syn].mean():.3f}.", "",
         "## Choosing by an internal index instead (one choice per sample, as test 10 Amendment 1)", "",
         "| Way to choose | whole real | v5 - it [95% CI] | shapes |", "|---|---:|---:|---:|"]
    out = {"v5": {"real": float(base.mean()), "syn": float(full[syn].mean())}}
    ip = [index_picks(b, pa) for b, pa in zip(B, PA)]
    for k in INDEX_PICKERS:
        got = S[np.arange(len(S)), [p[k] for p in ip]]
        ps = per_set(got)
        r = boot(base - ps)
        out[k] = {"real": float(ps.mean()), "v5_minus": r, "syn": float(got[syn].mean())}
        L.append(f"| {k} | {ps.mean():.3f} | {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] | {got[syn].mean():.3f} |")
    def save():   # Dec 22: written after every section, so a time limit never loses finished parts (test 10 box)
        open(os.path.join(HERE, "results", "extras5.md"), "w").write("\n".join(L) + "\n")
        json.dump(out, open(os.path.join(HERE, "results", "extras5.json"), "w"), indent=1)

    print("\n".join(L), flush=True)
    save()
    L += ["", "## Which clues matter: v5 retrained without one group (set to a constant)", "",
          "| Clues removed | whole real | change [95% CI] | shapes | change |", "|---|---:|---:|---:|---:|"]
    for g, (blk, cols) in GROUPS.items():
        D_, B_, PA_ = D.copy(), B.copy(), PA.copy()
        if blk == "D":
            D_[:] = 0
        elif blk == "B":
            B_[:, :, cols] = 0
        else:
            PA_[:] = np.eye(NO)
        got = cv(D_, B_, PA_)
        ps = per_set(got)
        r = boot(ps - base)
        out[g] = {"real": float(ps.mean()), "change": r, "syn": float(got[syn].mean())}
        L.append(f"| {g} | {ps.mean():.3f} | {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] | {got[syn].mean():.3f} | "
                 f"{got[syn].mean() - full[syn].mean():+.3f} |")
        print(L[-1], flush=True)
        save()
    open(os.path.join(HERE, "results", "extras5.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", "extras5.json"), "w"), indent=1)
    print("\n".join(L), "\nEXTRAS5 DONE", flush=True)


if __name__ == "__main__":
    main()

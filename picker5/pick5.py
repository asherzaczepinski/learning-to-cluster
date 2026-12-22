"""Picker v5 (picker5/PLAN.md): v4's 11 options, clues and practice file; four new ways to turn the clues into ONE pick
(vote over samples, one shared model, pairwise models, a blend), gated against v4 and against Leiden alone.

    python pick5.py train     # V0-V4 on v4's folds, gate, adoption -> results/cv5.md, cv5.json, picker_v5.joblib
"""

import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker4"))
import pick4  # noqa: E402  (frozen v4 code; puts picker/ and proto/ on the path)
from pick4 import OPTIONS, assemble, boot  # noqa: E402

RES = os.path.join(HERE, "results")
NO = len(OPTIONS)
ALL = list(range(NO))
PAIRS = [(i, j) for i in range(NO) for j in range(i + 1, NO)]
WHOLE = ("real-whole", "alt-whole", "dev-whole")       # kinds with several samples of one dataset (the vote's groups)


def _model():
    return pick4._model()                               # v4's settings: 300 trees, rate 0.05, min leaf 20, seed 0


def _jobs():
    return max(1, pick4.ncpu() - 1)


# ---------------------------------------------------------------- the three learners (each returns n x 11 scores)

def shared_rows(D, B, PA):
    """V2 features: one row per (problem, option): data clues, the option's 13 clues, the same minus the best option's,
    its agreement with each other option (in option order), which option it is."""
    P = PA
    agree = (P.sum(2) - 1) / (NO - 1)
    C = np.concatenate([B, agree[:, :, None]], 2)                       # (n, 11, 13)
    rel = C - C.max(1, keepdims=True)
    others = np.stack([np.delete(P[:, o, :], o, axis=1) for o in ALL], 1)   # (n, 11, 10)
    hot = np.broadcast_to(np.eye(NO), (len(D), NO, NO))
    Dr = np.broadcast_to(D[:, None, :], (len(D), NO, D.shape[1]))
    return np.concatenate([Dr, C, rel, others, hot], 2).reshape(len(D) * NO, -1)


def _fit1(F, t, idx):
    return _model().fit(F[idx], t[idx])


def fit_per_option(F, S, tr):
    from joblib import Parallel, delayed

    rel = S - S.mean(1, keepdims=True)
    return Parallel(_jobs())(delayed(_fit1)(F, rel[:, j], tr) for j in ALL)


def pred_per_option(models, F):
    return np.stack([m.predict(F) for m in models], 1)


def fit_shared(R, S, tr):
    rel = (S - S.mean(1, keepdims=True)).reshape(-1)
    rows = (tr[:, None] * NO + np.arange(NO)[None, :]).reshape(-1)
    return _model().fit(R[rows], rel[rows])


def pred_shared(model, R):
    return model.predict(R).reshape(-1, NO)


def fit_pairwise(F, S, tr):
    from joblib import Parallel, delayed

    return Parallel(_jobs())(delayed(_fit1)(F, S[:, i] - S[:, j], tr) for i, j in PAIRS)


def pred_pairwise(models, F):
    out = np.zeros((len(F), NO))
    for (i, j), m in zip(PAIRS, models):
        d = m.predict(F)
        out[:, i] += d
        out[:, j] -= d
    return out / (NO - 1)


LEARNERS = ("per-option", "shared", "pairwise")


def fit_all(F, R, S, tr):
    """The three learners on rows tr, plus each one's spread on its own training rows (the blend's scale)."""
    m = {"per-option": fit_per_option(F, S, tr), "shared": fit_shared(R, S, tr), "pairwise": fit_pairwise(F, S, tr)}
    sc = {k: float(predict_one(k, m[k], F[tr], R.reshape(len(F), NO, -1)[tr].reshape(len(tr) * NO, -1)).std()) for k in LEARNERS}
    return m, sc


def predict_one(k, model, F, R):
    return {"per-option": pred_per_option, "shared": pred_shared, "pairwise": pred_pairwise}[k](model, F if k != "shared" else R)


def predict(bundle, D, B, PA):
    """Scores (n x 11) of the variant stored in a picker_v5 bundle, for problems given by their clue blocks."""
    F, R = assemble(D, B, PA, ALL), shared_rows(D, B, PA)
    ks = LEARNERS if bundle["learner"] == "blend" else (bundle["learner"],)
    return sum(predict_one(k, bundle["models"][k], F, R) / bundle["scale"][k] for k in ks)


def pick_vote(scores):
    """ONE option for a dataset from the scores of its samples (rows): the argmax of their mean."""
    return int(np.asarray(scores).mean(0).argmax())


# ---------------------------------------------------------------- V0-V4, gate, adoption (PLAN.md 1-2)

def train():
    import joblib
    from sklearn.model_selection import GroupKFold

    os.makedirs(RES, exist_ok=True)
    print("versions", json.dumps(pick4.versions()), flush=True)
    d = np.load(os.path.join(ROOT, "picker4", "results", "practice4.npz"))
    D, B, PA, S = d["D"], d["B"], d["PA"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:   # code check only: whole real rows + a random 1,200 others; nothing saved under the real names
        keep = np.array([i for i, m in enumerate(META) if m["kind"] == "real-whole"]
                        + np.random.default_rng(0).permutation(len(S))[:1200].tolist())
        keep = np.unique(keep)
        D, B, PA, S, META = D[keep], B[keep], PA[keep], S[keep], [META[i] for i in keep]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    emb = np.array([str(m["emb"]) for m in META])
    F, R = assemble(D, B, PA, ALL), shared_rows(D, B, PA)
    folds = list(GroupKFold(5).split(D, S, fam))         # the same folds as cv4 (same file, same groups)

    # out-of-fold scores of each learner (+ the blend scale from each fold's training rows)
    oof = {k: np.zeros((len(S), NO)) for k in LEARNERS}
    blend = np.zeros((len(S), NO))
    for f, (tr, te) in enumerate(folds):
        m, sc = fit_all(F, R, S, tr)
        Rte = R.reshape(len(S), NO, -1)[te].reshape(len(te) * NO, -1)
        for k in LEARNERS:
            p = predict_one(k, m[k], F[te], Rte)
            oof[k][te] = p
            blend[te] += p / sc[k]
        print(f"fold {f + 1}/5 done; scales " + ", ".join(f"{k} {v:.4f}" for k, v in sc.items()), flush=True)

    # vote groups: the samples of one whole dataset (same kind, source, embedding); every other problem is its own group
    gid = np.array([f"{k}|{s}|{e}" if k in WHOLE else f"row{i}" for i, (k, s, e) in enumerate(zip(kind, src, emb))])

    def picks(P, vote):
        if not vote:
            return P.argmax(1)
        out = np.zeros(len(P), int)
        for g in np.unique(gid):
            r = np.where(gid == g)[0]
            out[r] = pick_vote(P[r])
        return out

    V = {"V0 (v4 as is)": (oof["per-option"], False), "V1 vote": (oof["per-option"], True),
         "V2 shared + vote": (oof["shared"], True), "V3 pairwise + vote": (oof["pairwise"], True),
         "V4 blend + vote": (blend, True)}
    wr = kind == "real-whole"
    names = sorted(set(src[wr]))
    syn = np.isin(kind, ["synthetic", "synthetic8"])
    gi, li = OPTIONS.index("GMM"), OPTIONS.index("LEIDEN")
    per_opt = np.array([S[wr & (src == n)].mean(0) for n in names])     # (sets, 11): every option alone
    gmm, lei = per_opt[:, gi], per_opt[:, li]
    got, per, pk = {}, {}, {}
    for v, (P, vote) in V.items():
        pk[v] = picks(P, vote)
        got[v] = S[np.arange(len(S)), pk[v]]
        per[v] = np.array([got[v][wr & (src == n)].mean() for n in names])
    v0 = "V0 (v4 as is)"
    out = {}
    L = ["# Picker v5: V0-V4, leave-family-out CV on v4's practice file (plan, gate, adoption rule: picker5/PLAN.md)", "",
         f"{len(S)} practice problems, {len(set(fam))} families, v4's folds; whole real sets scored: {len(names)} (one vote each).", "",
         "| Version | whole real | vs V0 [95% CI] | vs LEIDEN alone [95% CI] | vs GMM [95% CI] | worst loss to LEIDEN | shapes |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for v in V:
        a, b, c = boot(per[v] - per[v0]), boot(per[v] - lei), boot(per[v] - gmm)
        sy = float(got[v][syn].mean())
        out[v] = {"real": float(per[v].mean()), "vs_v0": a, "vs_leiden": b, "vs_gmm": c, "syn": sy}
        L.append(f"| {v} | {per[v].mean():.3f} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | "
                 f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] | {(per[v] - lei).min():+.3f} | {sy:.3f} |")
    cands = [v for v in V if v != v0]
    best = max(cands, key=lambda v: out[v]["real"])
    ok = (out[best]["real"] > out[v0]["real"] and out[best]["vs_leiden"][1] > 0 and out[best]["syn"] >= out[v0]["syn"] - 0.01)
    use = best if ok else "v4 (keep)"
    flips = lambda p: np.mean([len(set(p[wr & (src == n)].tolist())) > 1 for n in names])  # noqa: E731
    L += ["", f"Every option alone on whole real sets: " + ", ".join(f"{o} {per_opt[:, j].mean():.3f}" for j, o in enumerate(OPTIONS))
          + f"; perfect pick {np.mean([S[wr & (src == n)].max(1).mean() for n in names]):.3f}.",
          f"V0 must reproduce cv4's 0.419: {out[v0]['real']:.3f}.", "",
          f"Best candidate: {best} ({out[best]['real']:.3f}). Rule (fixed before the run): beats V0, interval vs LEIDEN above 0, "
          f"shapes not more than 0.01 below V0 -> **{use}**.", "",
          f"Pick changes between a dataset's 3 samples (whole real sets): V0 {flips(pk[v0]):.0%} of sets (the vote: 0% by construction).", "",
          "## Per kind (held out)", "", "| Problems | n | " + " | ".join(V) + " | perfect |", "|---|---:|" + "---:|" * (len(V) + 1)]
    for k in sorted(set(kind)):
        kk = kind == k
        L.append(f"| {k} | {kk.sum()} | " + " | ".join(f"{got[v][kk].mean():.3f}" for v in V) + f" | {S[kk].max(1).mean():.3f} |")
    L += ["", "## Whole real sets (held out)", "", "| Set | V0 | " + " | ".join(cands) + " | LEIDEN | GMM | best option |",
          "|---|---:|" + "---:|" * len(cands) + "---:|---:|---:|"]
    for i, n in enumerate(names):
        L.append(f"| {n} | {per[v0][i]:.3f} | " + " | ".join(f"{per[v][i]:.3f}" for v in cands)
                 + f" | {lei[i]:.3f} | {gmm[i]:.3f} | {per_opt[i].max():.3f} ({OPTIONS[int(per_opt[i].argmax())]}) |")
    open(os.path.join(RES, "cv5_smoke.md" if smoke else "cv5.md"), "w").write("\n".join(L) + "\n")
    json.dump(out | {"best": best, "use": use}, open(os.path.join(RES, "cv5_smoke.json" if smoke else "cv5.json"), "w"), indent=1)
    print("\n".join(L), flush=True)
    if smoke:
        use = "v4 (keep)"
    if use != "v4 (keep)":
        learner = {"V1 vote": "per-option", "V2 shared + vote": "shared", "V3 pairwise + vote": "pairwise", "V4 blend + vote": "blend"}[use]
        m, sc = fit_all(F, R, S, np.arange(len(S)))
        ks = LEARNERS if learner == "blend" else (learner,)
        joblib.dump({"options": OPTIONS, "version": use, "learner": learner, "vote": True,
                     "models": {k: m[k] for k in ks}, "scale": {k: (sc[k] if learner == "blend" else 1.0) for k in ks}},
                    os.path.join(RES, "picker_v5.joblib"))
        print("saved picker_v5.joblib", flush=True)
    print("TRAIN5 DONE", flush=True)


if __name__ == "__main__":
    {"train": train}[sys.argv[1]]()

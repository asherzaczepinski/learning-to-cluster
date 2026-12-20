"""Step 4 of Asher's pipeline: pick the clustering technique, then the dev check of the whole pipeline.

    python picker.py gen ckpt_planner.pt 6000   # practice puzzles: planner -> transformed data -> 5 techniques -> scores
    python picker.py train                      # picker: predicts each technique's score, picks the highest
    python picker.py eval ckpt_planner.pt       # DEV data: s1 alone, pipeline + s1, each technique, picker, oracle

Techniques, all on the transformed (blurred + weighted) sample: s1 (ours), k-means and spectral with s1's number of
clusters, GMM chosen by BIC (1-10 components), HDBSCAN (min_cluster_size 10). Runs on the rented box.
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
TECH = ["s1 (ours)", "k-means", "GMM + BIC", "HDBSCAN", "spectral"]
DEV = "cuda"


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    k = y >= 0
    return float(adjusted_rand_score(y[k], np.asarray(lab)[k])) if k.any() else 0.0


def classics(args):
    """CPU techniques on one transformed sample. -> labels per technique (s1's labels come in)."""
    z, k, s1lab = args
    from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    out = {"s1 (ours)": s1lab}
    k = max(1, int(k))
    out["k-means"] = KMeans(k, n_init=4, random_state=0).fit_predict(z) if k > 1 else np.zeros(len(z), int)
    best, lab = np.inf, np.zeros(len(z), int)
    for c in range(1, 11):
        try:
            g = GaussianMixture(c, n_init=1, reg_covar=1e-4, random_state=0).fit(z)
            b = g.bic(z)
            if b < best:
                best, lab = b, g.predict(z)
        except ValueError:
            pass
    out["GMM + BIC"] = lab
    out["HDBSCAN"] = HDBSCAN(min_cluster_size=10).fit_predict(z)
    try:
        out["spectral"] = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=min(10, len(z) - 1), random_state=0).fit_predict(z) if k > 1 else np.zeros(len(z), int)
    except Exception:  # noqa: BLE001  (disconnected graphs)
        out["spectral"] = out["k-means"]
    return out


class Pipe:
    def __init__(self, ckpt):
        from pipeline_model import Planner
        from train_convention import load_conv

        self.s1 = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), DEV).eval()
        self.plan = Planner().to(DEV).eval()
        self.plan.load_state_dict(torch.load(os.path.join(HERE, ckpt), map_location=DEV)["model"])

    @torch.no_grad()
    def __call__(self, xp, xa, original=False):
        """xp [n, 16], xa [N, 16] (shuffled) numpy -> transformed sample, s1 labels, picker features, blur, weights."""
        from model import decode
        from pipeline_model import transform

        p, a = torch.from_numpy(xp[None]).to(DEV), torch.from_numpy(xa[None]).to(DEV)
        ma = torch.ones(a.shape[:2], dtype=torch.bool, device=DEV)
        blur, w, live, pooled = self.plan(a, ma, p)
        z = p if original else transform(p, a, ma, blur, w, live)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, nl = self.s1(z, torch.ones(z.shape[:2], device=DEV))
        P = torch.sigmoid(lg[0]).float().cpu().numpy()
        N = torch.sigmoid(nl[0]).float().cpu().numpy()
        lab = decode(P, N > 0.5)
        D = int(live[0].sum())
        off = ~np.eye(len(P), dtype=bool)
        k = len(set(lab[lab >= 0].tolist())) or 1
        feats = np.concatenate([pooled[0].cpu().numpy(), [k, P[off].mean(), P[off].std(), (N > 0.5).mean(), D, np.log(len(xa)),
                                                         float(blur[0, :D].mean()), float(w[0, :D].std())]])
        return z[0, :, :D].float().cpu().numpy(), lab, k, feats, blur[0, :D].cpu().numpy(), w[0, :D].cpu().numpy()


def gen(ckpt, count):
    from convention import gauss_mix, sample
    from train_views import DIMS_HD

    pipe = Pipe(ckpt)
    r = np.random.default_rng(4242)
    X, Y = [], []
    with Pool(20) as pool:
        while len(X) < count:
            jobs, feats, ys = [], [], []
            for _ in range(40):
                D = int(r.choice(DIMS_HD))
                N = int(np.exp(r.uniform(np.log(800), np.log(8000))))
                x, y = gauss_mix(N, r, D) if r.random() < 0.15 else sample(N, r, D, 1)
                pm = r.permutation(len(x))
                x, y = x[pm], y[pm]
                z, lab, k, f, _, _ = pipe(x[:400], x)
                jobs.append((z, k, lab)), feats.append(f), ys.append(y[:400])
            for f, y, labs in zip(feats, ys, pool.map(classics, jobs)):
                X.append(f), Y.append([ari(y, labs[t]) for t in TECH])
            print(f"{len(X)} practice puzzles; mean scores " + "  ".join(f"{t} {s:.3f}" for t, s in zip(TECH, np.mean(Y, 0))), flush=True)
    np.savez(os.path.join(HERE, "results", "picker_data.npz"), X=np.array(X), Y=np.array(Y))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    d = np.load(os.path.join(HERE, "results", "picker_data.npz"))
    X, Y = d["X"], d["Y"]
    cut = int(0.85 * len(X))
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[:cut], Y[:cut, j]) for j in range(len(TECH))]
    pred = np.stack([m.predict(X[cut:]) for m in models], 1)
    pick = pred.argmax(1)
    held = Y[cut:]
    print("held-out practice puzzles: always s1 %.3f | picker %.3f | oracle %.3f | picks %s" % (
        held[:, 0].mean(), held[np.arange(len(held)), pick].mean(), held.max(1).mean(),
        {t: int((pick == j).sum()) for j, t in enumerate(TECH)}), flush=True)
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, Y[:, j]) for j in range(len(TECH))]
    joblib.dump(models, os.path.join(HERE, "results", "picker.joblib"))


def evaluate(ckpt):
    import joblib
    from sklearn.neighbors import KNeighborsClassifier

    from eval_grid import full_sets
    from hd import DMAX

    pipe = Pipe(ckpt)
    models = joblib.load(os.path.join(HERE, "results", "picker.joblib"))
    keys = ["s1 alone (original data)", "pipeline + s1"] + [f"pipeline + {t}" for t in TECH[1:]] + ["PIPELINE + PICKER", "oracle (best technique)"]
    out = {}
    with Pool(8) as pool:
        for name, x, y, r in full_sets():
            pad = np.zeros((len(x), DMAX), np.float32)
            pad[:, :x.shape[1]] = x
            acc = {k: [] for k in keys}
            picks, blurs, weights = [], [], []
            for seed in range(3):
                rr = np.random.default_rng([seed, len(x)])
                pm = rr.permutation(len(x))
                i = pm[:min(400, len(x))]
                xa = pad[pm[:min(len(x), 50000)]]
                _, lab0, _, _, _, _ = pipe(pad[i], xa, original=True)
                z, lab, k, f, bl, wt = pipe(pad[i], xa)
                labs = pool.apply(classics, ((z, k, lab),))

                def spread(lb):
                    keep = lb >= 0
                    return KNeighborsClassifier(1).fit(x[i][keep], lb[keep]).predict(x) if keep.any() else np.zeros(len(x), int)

                sc = {t: ari(y, spread(labs[t])) for t in TECH}
                pick = TECH[int(np.argmax([m.predict(f[None])[0] for m in models]))]
                acc["s1 alone (original data)"].append(ari(y, spread(lab0)))
                acc["pipeline + s1"].append(sc["s1 (ours)"])
                for t in TECH[1:]:
                    acc[f"pipeline + {t}"].append(sc[t])
                acc["PIPELINE + PICKER"].append(sc[pick])
                acc["oracle (best technique)"].append(max(sc.values()))
                picks.append(pick), blurs.append(bl.tolist()), weights.append(wt.tolist())
            out[name] = {k: float(np.mean(v)) for k, v in acc.items()}
            out[name].update({"picks": picks, "blur": blurs[0], "weights": weights[0]})
            print(f"{name:<34} s1 {out[name][keys[0]]:.3f}  pipe+s1 {out[name][keys[1]]:.3f}  picker {out[name]['PIPELINE + PICKER']:.3f} ({picks[0]})"
                  f"  oracle {out[name]['oracle (best technique)']:.3f}", flush=True)
    L = ["# Asher's pipeline on the DEV datasets (all points; 3 samples of 400 + nearest neighbour)", "",
         "Planner: per-dimension blur + weight (from every dimension's histogram); technique picked per dataset.", "",
         "| Version | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in out.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in out.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for k in ("pipeline + s1", "PIPELINE + PICKER"):
        d2 = np.array([v[k] - v[keys[0]] for n, v in out.items() if n.endswith("(2-D)")])
        dh = np.array([v[k] - v[keys[0]] for n, v in out.items() if not n.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        L.append(f"\n{k} minus s1 alone: dev score {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (higher-D {dh.mean():+.3f}, 2-D {d2.mean():+.3f})")
    allp = [p for v in out.values() for p in v["picks"]]
    L.append("\nPicker's choices: " + ", ".join(f"{t} {allp.count(t)}" for t in TECH))
    open(os.path.join(HERE, "results", "eval_pipeline.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", "eval_pipeline.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(sys.argv[2], int(sys.argv[3]))
    elif cmd == "train":
        train()
    else:
        evaluate(sys.argv[2])

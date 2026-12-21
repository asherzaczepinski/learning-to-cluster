"""Asher's GMM-first hybrid (Dec 20): run GMM + BIC and our best method (blur + method picker on the extra-trained
big model) on the same sample, and a learned SWITCH decides which answer to keep. GMM is the default; ours is used
only when the switch predicts it will be better.

Switch training data (never dev or test data): REAL datasets from the training pool (realpool/cache, 618 OpenML
tables; dev / test leaks were banned when it was built) plus fresh synthetic shape problems (convention.sample,
seeds 9000+). Features need no labels: the data's size and features, GMM's fit (groups, BIC gain, confidence, how
non-Gaussian its groups are), our method's own signals (the picker's 22 features, its choice and predicted score) and
how much the two answers agree. Target: our ARI minus GMM's ARI.

    python hybrid.py gen 240     # switch training data (half pool, half synthetic)
    python hybrid.py train       # gradient-boosted switch
    python hybrid.py eval        # DEV data: GMM, ours, hybrid, perfect switch
"""

import json
import os
import sys
import warnings
from multiprocessing import Pool

os.environ.setdefault("CKPT", "ckpt_vbig_control_q2.pt")
os.environ.setdefault("NPTS", "800")
os.environ.setdefault("TAG", "_big4h800")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NS, REF = 800, 1024


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    k = y >= 0
    return float(adjusted_rand_score(y[k], np.asarray(lab)[k]))


def spread(x, xs, lab):
    from sklearn.neighbors import KNeighborsClassifier

    lab = np.asarray(lab)
    keep = lab >= 0
    return KNeighborsClassifier(1).fit(xs[keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)


def gmm_fit(xs):
    """GMM + BIC exactly as in test 4 (1-10 components, n_init 2), plus label-free fit signals."""
    from sklearn.mixture import GaussianMixture

    best, bic1, g_best = np.inf, None, None
    for k in range(1, 11):
        try:
            g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(xs)
        except ValueError:
            continue
        b = g.bic(xs)
        if k == 1:
            bic1 = b
        if b < best:
            best, g_best = b, g
    lab = g_best.predict(xs)
    resp = g_best.predict_proba(xs).max(1)
    D = xs.shape[1]
    kurt = []
    for c in set(lab.tolist()):  # Mardia's kurtosis per group: Gaussian groups give about D(D+2)
        z = xs[lab == c]
        if len(z) <= D + 2:
            continue
        zc = z - z.mean(0)
        S = np.cov(zc.T) + 1e-6 * np.eye(D)
        m = np.einsum("ij,jk,ik->i", zc, np.linalg.inv(S), zc)
        kurt.append(abs((m ** 2).mean() / (D * (D + 2)) - 1))
    feats = [len(set(lab.tolist())), (bic1 - best) / len(xs) if bic1 is not None else 0.0, resp.mean(), (resp < 0.9).mean(),
             np.mean(kurt) if kurt else 0.0, np.max(kurt) if kurt else 0.0]
    return lab, feats


class Ours:
    """Our test-4 method on one sample, returning its labels and label-free signals."""

    def __init__(self):
        import joblib

        import blur_picker as bp

        self.bp = bp
        self.main = bp.S1()
        self.picker = joblib.load(os.path.join(HERE, "results", "blur_picker_big4h800.joblib"))

    def run_many(self, pool, items):
        """items: list of (xs, xref). -> list of (labels, feature list)."""
        bp = self.bp
        zs, meta = [], []
        for xs, xref in items:
            D = xs.shape[1]
            for h in bp.BLURS:
                zs.append(bp.blur(xs, xref, h, D))
            meta.append((xs, D))
        s1out = []
        for k in range(0, len(zs), 40):
            s1out += self.main(zs[k:k + 40])
        labs = pool.map(bp.methods_cpu, [(z, o[1], o[0]) for z, o in zip(zs, s1out)], chunksize=1)
        out = []
        nb = len(bp.BLURS)
        for j, (xs, D) in enumerate(meta):
            f = bp.features([o[2] for o in s1out[j * nb:(j + 1) * nb]], D, len(xs))
            pred = np.array([m.predict(f[None])[0] for m in self.picker])
            ci = int(np.argmax(pred))
            b, meth = bp.PAIRS[ci]
            lab = labs[j * nb + bp.BLURS.index(b)][meth]
            out.append((np.asarray(lab), list(f) + [bp.BLURS.index(b), bp.METHODS.index(meth), pred.max(), np.sort(pred)[-1] - np.sort(pred)[-2]]))
        return out


def features_and_scores(ours, pool, x, y, seeds):
    """For each seed: our labels, GMM labels, label-free features, and both ARIs on all points."""
    items, samples = [], []
    for s in seeds:
        pm = np.random.default_rng([s, len(x)]).permutation(len(x))
        si, ri = pm[:min(NS, len(x))], pm[:min(REF, len(x))]
        items.append((x[si], x[ri]))
        samples.append(si)
    got = ours.run_many(pool, items)
    gm = pool.map(gmm_fit, [it[0] for it in items])
    rows = []
    for (lab_o, fo), (lab_g, fg), si in zip(got, gm, samples):
        xs = x[si]
        agree = ari(lab_g, lab_o) if len(set(lab_o.tolist())) > 0 else 0.0
        feat = [x.shape[1], np.log(len(x))] + fg + fo + [agree]
        rows.append((feat, ari(y, spread(x, xs, lab_o)), ari(y, spread(x, xs, lab_g))))
    return rows


def prep(X, y, rng_seed):
    from sklearn.decomposition import PCA

    X = np.asarray(X, float)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], np.asarray(y)[ok]
    X = X[:, X.std(0) > 0]
    if len(X) > 20000:
        i = np.random.default_rng(rng_seed).permutation(len(X))[:20000]
        X, y = X[i], y[i]
    if X.shape[1] > 16:
        X = PCA(16, random_state=0).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-12))
    return (X - X.mean(0)) / (X.std(0) + 1e-12), y


def scores_many(ours, pool, probs):
    """probs: list of (x, y, src); one sample (seed 0) each, all run together so every CPU core is busy."""
    items, sis = [], []
    for x, y, _ in probs:
        pm = np.random.default_rng([0, len(x)]).permutation(len(x))
        si, ri = pm[:min(NS, len(x))], pm[:min(REF, len(x))]
        items.append((x[si], x[ri]))
        sis.append(si)
    got = ours.run_many(pool, items)
    gm = pool.map(gmm_fit, [it[0] for it in items], chunksize=1)
    rows = []
    for (x, y, src), (lab_o, fo), (lab_g, fg), si in zip(probs, got, gm, sis):
        xs = x[si]
        feat = [x.shape[1], np.log(len(x))] + fg + fo + [ari(lab_g, lab_o)]
        rows.append((feat, ari(y, spread(x, xs, lab_o)), ari(y, spread(x, xs, lab_g)), src))
    return rows


def gen(count):
    from convention import sample

    ours = Ours()
    files = sorted(f for f in os.listdir(os.path.join(HERE, "..", "realpool", "cache")) if f.endswith(".npz"))
    r = np.random.default_rng(31)
    pool_files = list(r.permutation(files))
    F, YO, YG, SRC = [], [], [], []
    i = 0
    with Pool(22) as pool:
        while len(F) < count:
            batch = []
            while len(batch) < 8:
                if i % 2 == 0 and pool_files:   # a real dataset from the training pool
                    f = pool_files.pop()
                    d = np.load(os.path.join(HERE, "..", "realpool", "cache", f), allow_pickle=True)
                    y = np.asarray(d["y"])
                    i += 1
                    if len(set(y.tolist())) < 2 or d["X"].shape[1] < 2 or len(y) < 100:
                        continue
                    x, y = prep(d["X"], y, 5)
                    batch.append((x, y, "pool:" + str(d["name"])))
                else:                           # a fresh synthetic shape problem
                    D = int(r.choice([2, 2, 2, 3, 4, 8]))
                    x, y = sample(2000, np.random.default_rng(9000 + i), D, 1)
                    i += 1
                    batch.append((x[:, :D], y, "synthetic"))
            try:
                rows = scores_many(ours, pool, batch)
            except Exception as e:  # noqa: BLE001
                print("skip batch", repr(e)[:160], flush=True)
                continue
            for feat, ao, ag, src in rows:
                F.append(feat), YO.append(ao), YG.append(ag), SRC.append(src)
            yo, yg = np.array(YO), np.array(YG)
            print(f"{len(F)} problems | ours {yo.mean():.3f} GMM {yg.mean():.3f} perfect switch {np.maximum(yo, yg).mean():.3f} | ours wins {np.mean(yo > yg):.0%}", flush=True)
    np.savez(os.path.join(HERE, "results", "hybrid_data.npz"), F=np.array(F, float), YO=np.array(YO), YG=np.array(YG), SRC=np.array(SRC))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    d = np.load(os.path.join(HERE, "results", "hybrid_data.npz"))
    F, diff = d["F"], d["YO"] - d["YG"]
    cut = int(0.8 * len(F))
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=0).fit(F[:cut], diff[:cut])
    p = m.predict(F[cut:])
    yo, yg = d["YO"][cut:], d["YG"][cut:]
    print(f"held-out switch problems: GMM {yg.mean():.3f} | ours {yo.mean():.3f} | hybrid {np.where(p > 0, yo, yg).mean():.3f} | "
          f"perfect {np.maximum(yo, yg).mean():.3f} | uses ours {np.mean(p > 0):.0%}", flush=True)
    joblib.dump(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=0).fit(F, diff),
                os.path.join(HERE, "results", "hybrid_switch.joblib"))


def evaluate():
    import joblib

    from eval_grid import full_sets

    ours = Ours()
    sw = joblib.load(os.path.join(HERE, "results", "hybrid_switch.joblib"))
    res = {}
    with Pool(20) as pool:
        for name, x, y, r in full_sets():
            rows = features_and_scores(ours, pool, x.astype(float), y, (0, 1, 2))
            o = [a for _, a, _ in rows]
            g = [b for _, _, b in rows]
            use = [sw.predict(np.array(f)[None])[0] > 0 for f, _, _ in rows]
            res[name] = {"GMM + BIC": float(np.mean(g)), "ours": float(np.mean(o)),
                         "HYBRID": float(np.mean([a if u else b for a, b, u in zip(o, g, use)])),
                         "perfect switch": float(np.mean(np.maximum(o, g))), "uses ours": float(np.mean(use))}
            print(f"{name:<34} GMM {res[name]['GMM + BIC']:.3f} ours {res[name]['ours']:.3f} hybrid {res[name]['HYBRID']:.3f} (ours {res[name]['uses ours']:.0%})", flush=True)
    keys = ["GMM + BIC", "ours", "HYBRID", "perfect switch"]
    L = ["# GMM-first hybrid on the DEV datasets (3 x 800 points + nearest neighbour)", "", "| Method | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for other in ("GMM + BIC", "ours"):
        d2 = np.array([v["HYBRID"] - v[other] for n, v in res.items() if n.endswith("(2-D)")])
        dh = np.array([v["HYBRID"] - v[other] for n, v in res.items() if not n.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        L.append(f"\nHybrid minus {other}: {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    L.append(f"\nUses ours on {np.mean([v['uses ours'] for v in res.values()]):.0%} of samples")
    open(os.path.join(HERE, "results", "hybrid_dev.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "hybrid_dev.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"gen": lambda: gen(int(sys.argv[2])), "train": train, "eval": evaluate}[sys.argv[1]]()

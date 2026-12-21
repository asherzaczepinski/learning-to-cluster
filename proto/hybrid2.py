"""GMM-first hybrid, version 2 (Dec 20, after test 5): same idea as hybrid.py (run GMM + BIC and the test-4 method on
the same sample; a learned switch keeps ours only if it predicts ours is better), with:
  - ENTROPY features (Asher): how torn GMM is between its components (mean responsibility entropy / log k), how
    undecided our model's pair answers are (mean binary entropy, unblurred and averaged over blur levels), how lumpy each
    feature's histogram is (normalised entropy of a 32-bin histogram, mean and minimum over features);
  - a more varied switch training set: training-pool datasets cut to random sizes (150 to 6,000 points, so small sets
    like test 5's Kumar are represented) + fresh synthetic shapes (seeds 9000+), 480 problems;
  - a cautious switch: ours only if the predicted gain exceeds a margin chosen on held-out switch problems.
Never trained or tuned on dev or test data.

    python hybrid2.py gen 480 / train / eval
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
from hybrid import NS, REF, ari, prep, spread  # noqa: E402


def gmm_fit2(xs):
    """GMM + BIC exactly as before, plus label-free fit signals incl. responsibility entropy."""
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
    R = g_best.predict_proba(xs)
    k = R.shape[1]
    ent = float((-(R * np.log(np.clip(R, 1e-12, 1))).sum(1)).mean() / np.log(k)) if k > 1 else 0.0
    D = xs.shape[1]
    kurt = []
    for c in set(lab.tolist()):
        z = xs[lab == c]
        if len(z) <= D + 2:
            continue
        zc = z - z.mean(0)
        S = np.cov(zc.T) + 1e-6 * np.eye(D)
        m = np.einsum("ij,jk,ik->i", zc, np.linalg.inv(S), zc)
        kurt.append(abs((m ** 2).mean() / (D * (D + 2)) - 1))
    feats = [len(set(lab.tolist())), (bic1 - best) / len(xs) if bic1 is not None else 0.0, R.max(1).mean(), (R.max(1) < 0.9).mean(),
             np.mean(kurt) if kurt else 0.0, np.max(kurt) if kurt else 0.0, ent]
    return lab, feats


def hist_entropy(xs):
    e = []
    for j in range(xs.shape[1]):
        h, _ = np.histogram(xs[:, j], 32)
        p = h[h > 0] / h.sum()
        e.append(-(p * np.log(p)).sum() / np.log(32))
    return [float(np.mean(e)), float(np.min(e))]


class Ours2:
    def __init__(self):
        import joblib

        import blur_picker as bp

        self.bp = bp
        self.main = bp.S1()
        self.picker = joblib.load(os.path.join(HERE, "results", "blur_picker_big4h800.joblib"))

    def run_many(self, pool, items):
        bp = self.bp
        zs, meta = [], []
        for xs, xref in items:
            for h in bp.BLURS:
                zs.append(bp.blur(xs, xref, h, xs.shape[1]))
            meta.append((xs, xs.shape[1]))
        s1out = []
        for k in range(0, len(zs), 40):   # equal lengths only (one call per sample size)
            chunk = zs[k:k + 40]
            sizes = sorted({len(z) for z in chunk})
            res = [None] * len(chunk)
            for n in sizes:
                idx = [i for i, z in enumerate(chunk) if len(z) == n]
                for i, o in zip(idx, self.main([chunk[i] for i in idx])):
                    res[i] = o
            s1out += res
        labs = pool.map(bp.methods_cpu, [(z, o[1], o[0]) for z, o in zip(zs, s1out)], chunksize=1)
        out = []
        nb = len(bp.BLURS)
        for j, (xs, D) in enumerate(meta):
            block = s1out[j * nb:(j + 1) * nb]
            f = bp.features([o[2] for o in block], D, len(xs))
            pred = np.array([m.predict(f[None])[0] for m in self.picker])
            ci = int(np.argmax(pred))
            b, meth = bp.PAIRS[ci]
            lab = labs[j * nb + bp.BLURS.index(b)][meth]
            ents = [o[3] for o in block]
            out.append((np.asarray(lab), list(f) + [bp.BLURS.index(b), bp.METHODS.index(meth), pred.max(), np.sort(pred)[-1] - np.sort(pred)[-2], ents[0], float(np.mean(ents))]))
        return out


def rows_for(ours, pool, probs, seeds=(0,)):
    """probs: list of (x, y, tag); every (problem, seed) run together. -> list of (tag, seed, feat, ari_ours, ari_gmm)."""
    items, keys = [], []
    for x, y, tag in probs:
        for s in seeds:
            pm = np.random.default_rng([s, len(x)]).permutation(len(x))
            si, ri = pm[:min(NS, len(x))], pm[:min(REF, len(x))]
            items.append((x[si], x[ri]))
            keys.append((x, y, tag, s, si))
    got = ours.run_many(pool, items)
    gm = pool.map(gmm_fit2, [it[0] for it in items], chunksize=1)
    rows = []
    for (x, y, tag, s, si), (lab_o, fo), (lab_g, fg) in zip(keys, got, gm):
        xs = x[si]
        feat = [x.shape[1], np.log(len(x)), np.log(len(xs))] + fg + fo + hist_entropy(xs) + [ari(lab_g, lab_o)]
        rows.append((tag, s, feat, ari(y, spread(x, xs, lab_o)), ari(y, spread(x, xs, lab_g))))
    return rows


def gen(count):
    from convention import sample

    ours = Ours2()
    files = sorted(f for f in os.listdir(os.path.join(HERE, "..", "realpool", "cache")) if f.endswith(".npz"))
    r = np.random.default_rng(41)
    pool_files = list(r.permutation(files)) * 2   # each pool dataset can appear twice, at two different sizes
    F, YO, YG, SRC = [], [], [], []
    i = 0
    with Pool(22) as pool:
        while len(F) < count:
            batch = []
            while len(batch) < 8:
                if i % 2 == 0 and pool_files:
                    f = pool_files.pop()
                    d = np.load(os.path.join(HERE, "..", "realpool", "cache", f), allow_pickle=True)
                    y = np.asarray(d["y"])
                    i += 1
                    if len(set(y.tolist())) < 2 or d["X"].shape[1] < 2 or len(y) < 150:
                        continue
                    x, y = prep(d["X"], y, 5)
                    n = int(np.exp(r.uniform(np.log(150), np.log(6000))))
                    if len(x) > n:
                        k = r.permutation(len(x))[:n]
                        x, y = x[k], y[k]
                    if len(set(y.tolist())) < 2:
                        continue
                    batch.append((x, y, "pool:" + str(d["name"])))
                else:
                    D = int(r.choice([2, 2, 2, 3, 4, 8]))
                    n = int(np.exp(r.uniform(np.log(200), np.log(4000))))
                    x, y = sample(n, np.random.default_rng(9000 + i), D, 1)
                    i += 1
                    batch.append((x[:, :D], y, "synthetic"))
            try:
                rows = rows_for(ours, pool, batch)
            except Exception as e:  # noqa: BLE001
                print("skip batch", repr(e)[:160], flush=True)
                continue
            for tag, s, feat, ao, ag in rows:
                F.append(feat), YO.append(ao), YG.append(ag), SRC.append(tag)
            yo, yg = np.array(YO), np.array(YG)
            print(f"{len(F)} problems | ours {yo.mean():.3f} GMM {yg.mean():.3f} perfect {np.maximum(yo, yg).mean():.3f} | ours wins {np.mean(yo > yg):.0%}", flush=True)
    np.savez(os.path.join(HERE, "results", "hybrid2_data.npz"), F=np.array(F, float), YO=np.array(YO), YG=np.array(YG), SRC=np.array(SRC))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    d = np.load(os.path.join(HERE, "results", "hybrid2_data.npz"))
    F, yo, yg = d["F"], d["YO"], d["YG"]
    r = np.random.default_rng(0)
    perm = r.permutation(len(F))
    cut = int(0.75 * len(F))
    tr, ho = perm[:cut], perm[cut:]
    mk = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=0)  # noqa: E731
    m = mk().fit(F[tr], (yo - yg)[tr])
    p = m.predict(F[ho])
    best = None
    for margin in (0.0, 0.01, 0.02, 0.05, 0.1, 0.15):
        score = np.where(p > margin, yo[ho], yg[ho]).mean()
        print(f"margin {margin:.2f}: held-out hybrid {score:.3f} (uses ours {np.mean(p > margin):.0%})", flush=True)
        if best is None or score > best[1] + 1e-9:
            best = (margin, score)
    print(f"held-out: GMM {yg[ho].mean():.3f} | ours {yo[ho].mean():.3f} | perfect {np.maximum(yo, yg)[ho].mean():.3f} | chosen margin {best[0]}", flush=True)
    joblib.dump({"model": mk().fit(F, yo - yg), "margin": best[0]}, os.path.join(HERE, "results", "hybrid2_switch.joblib"))


def evaluate():
    import joblib

    from eval_grid import full_sets

    ours = Ours2()
    sw = joblib.load(os.path.join(HERE, "results", "hybrid2_switch.joblib"))
    res = {}
    with Pool(22) as pool:
        for name, x, y, r in full_sets():
            rows = rows_for(ours, pool, [(x.astype(float), y, name)], (0, 1, 2))
            use = [sw["model"].predict(np.array(f)[None])[0] > sw["margin"] for _, _, f, _, _ in rows]
            o = [a for _, _, _, a, _ in rows]
            g = [b for _, _, _, _, b in rows]
            res[name] = {"GMM + BIC": float(np.mean(g)), "ours": float(np.mean(o)),
                         "HYBRID v2": float(np.mean([a if u else b for a, b, u in zip(o, g, use)])),
                         "perfect switch": float(np.mean(np.maximum(o, g))), "uses ours": float(np.mean(use))}
            print(f"{name:<34} GMM {res[name]['GMM + BIC']:.3f} ours {res[name]['ours']:.3f} v2 {res[name]['HYBRID v2']:.3f}", flush=True)
    keys = ["GMM + BIC", "ours", "HYBRID v2", "perfect switch"]
    L = [f"# Hybrid v2 on the DEV datasets (3 x 800 + NN), margin {sw['margin']}", "", "| Method | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in res.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in res.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for other in ("GMM + BIC", "ours"):
        d2 = np.array([v["HYBRID v2"] - v[other] for n, v in res.items() if n.endswith("(2-D)")])
        dh = np.array([v["HYBRID v2"] - v[other] for n, v in res.items() if not n.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        L.append(f"\nHybrid v2 minus {other}: {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    L.append(f"\nUses ours on {np.mean([v['uses ours'] for v in res.values()]):.0%} of samples")
    open(os.path.join(HERE, "results", "hybrid2_dev.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "hybrid2_dev.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"gen": lambda: gen(int(sys.argv[2])), "train": train, "eval": evaluate}[sys.argv[1]]()

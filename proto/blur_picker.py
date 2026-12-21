"""Asher (Dec 20): pick how much to BLUR, then pick which METHOD clusters the blurred data.

Blur = one mean-shift step: every sampled point moves to the Gaussian-weighted mean of its neighbours among (up to 1,024
of) all the points, width h x sqrt(features) in standard deviations; groups tighten, stragglers get pulled in.
Methods on the blurred 400-point sample: s1, HDBSCAN, k-means and spectral (with s1's number of groups), GMM + BIC,
mean shift (rule-of-thumb width). Labels spread to all points by nearest sampled point (original coordinates).

    python blur_picker.py gen 3000   # synthetic practice puzzles: every (blur, method) pair's score + features
    python blur_picker.py train      # picker: predicts each pair's score, picks the best
    python blur_picker.py eval       # DEV data: s1, best method alone (oracle), best pair (oracle), pickers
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
BLURS = (0.0, 0.05, 0.1, 0.2, 0.35)
METHODS = ["s1", "HDBSCAN", "k-means", "spectral", "GMM + BIC", "mean shift"]
PAIRS = [(b, m) for b in BLURS for m in METHODS]
DEV = "cuda"
CKPT = os.environ.get("CKPT", "ckpt_conv_s1.pt")   # the main model ("s1" in the tables below)
NPTS = int(os.environ.get("NPTS", 400))            # sampled points it clusters
TAG = os.environ.get("TAG", "")                    # suffix for the output files
REF = max(1024, NPTS)


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    k = y >= 0
    return float(adjusted_rand_score(y[k], np.asarray(lab)[k])) if k.any() else 0.0


def blur(xs, ref, h, D):
    if h == 0:
        return xs
    w = h * np.sqrt(D)
    d2 = ((xs[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
    k = np.exp(-d2 / (2 * w * w))
    return (k @ ref) / k.sum(1, keepdims=True)


def methods_cpu(args):
    z, k, s1lab = args
    from sklearn.cluster import HDBSCAN, KMeans, MeanShift, SpectralClustering, estimate_bandwidth
    from sklearn.mixture import GaussianMixture

    out = {"s1": s1lab, "HDBSCAN": HDBSCAN(min_cluster_size=10).fit_predict(z)}
    k = max(1, int(k))
    out["k-means"] = KMeans(k, n_init=4, random_state=0).fit_predict(z) if k > 1 else np.zeros(len(z), int)
    try:
        out["spectral"] = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=min(10, len(z) - 1), random_state=0).fit_predict(z) if k > 1 else np.zeros(len(z), int)
    except Exception:  # noqa: BLE001
        out["spectral"] = out["k-means"]
    best, lab = np.inf, np.zeros(len(z), int)
    for c in range(1, 11):
        try:
            g = GaussianMixture(c, n_init=1, reg_covar=1e-4, random_state=0).fit(z)
            if g.bic(z) < best:
                best, lab = g.bic(z), g.predict(z)
        except ValueError:
            pass
    out["GMM + BIC"] = lab
    try:
        out["mean shift"] = MeanShift(bandwidth=max(estimate_bandwidth(z, quantile=0.2, random_state=0), 1e-3)).fit_predict(z)
    except ValueError:
        out["mean shift"] = np.zeros(len(z), int)
    return out


class S1:
    def __init__(self):
        from train_convention import load_conv

        self.m = load_conv(os.path.join(HERE, CKPT), DEV).eval()

    @torch.no_grad()
    def __call__(self, zs):
        """list of [n, D] arrays (same n) -> labels, number of groups, stats per array."""
        from hd import DMAX
        from model import decode

        x = np.zeros((len(zs), zs[0].shape[0], DMAX), np.float32)
        for j, z in enumerate(zs):
            zz = (z - z.mean(0)) / (z.std() + 1e-9)
            x[j, :, :z.shape[1]] = zz
        t = torch.from_numpy(x).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, nl = self.m(t, torch.ones(t.shape[:2], device=DEV))
        out = []
        off = ~np.eye(x.shape[1], dtype=bool)
        for j in range(len(zs)):
            P = torch.sigmoid(lg[j]).float().cpu().numpy()
            N = torch.sigmoid(nl[j]).float().cpu().numpy()
            lab = decode(P, N > 0.5)
            k = len(set(lab[lab >= 0].tolist())) or 1
            q = np.clip(P[off], 1e-6, 1 - 1e-6)   # 4th item (hybrid v2): mean binary entropy of the pair answers
            out.append((lab, k, [k, P[off].mean(), P[off].std(), (N > 0.5).mean()], float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).mean())))
        return out


def features(stats, D, N):
    return np.concatenate([np.ravel(stats), [D, np.log(N)]])


def score_many(s1, pool, items):
    """items: list of (x, y, sample idx, reference idx). -> list of (scores {pair: ARI on all points}, features).
    All (puzzle, blur) combinations go through s1 together and through the CPU methods in one pool.map."""
    from sklearn.neighbors import KNeighborsClassifier

    zs, meta = [], []
    for x, y, si, ri in items:
        D = x.shape[1]
        for h in BLURS:
            zs.append(blur(x[si], x[ri], h, D))
        meta.append((x, y, si, D))
    s1out = []
    for k in range(0, len(zs), 40):
        s1out += s1(zs[k:k + 40])
    labs = pool.map(methods_cpu, [(z, o[1], o[0]) for z, o in zip(zs, s1out)], chunksize=1)
    res = []
    for j, (x, y, si, D) in enumerate(meta):
        sc = {}
        for bi, b in enumerate(BLURS):
            L = labs[j * len(BLURS) + bi]
            for m in METHODS:
                lab = L[m]
                keep = lab >= 0
                full = KNeighborsClassifier(1).fit(x[si][keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                sc[(b, m)] = ari(y, full)
        res.append((sc, features([o[2] for o in s1out[j * len(BLURS):(j + 1) * len(BLURS)]], D, len(x))))
    return res


def gen(count):
    from convention import gauss_mix, sample
    from train_views import DIMS_HD

    s1 = S1()
    r = np.random.default_rng(777)
    X, Y = [], []
    with Pool(22) as pool:
        while len(X) < count:
            items = []
            for _ in range(8):
                D = int(r.choice(DIMS_HD))
                N = int(np.exp(r.uniform(np.log(800), np.log(6000))))
                x, y = gauss_mix(N, r, D) if r.random() < 0.15 else sample(N, r, D, 1)
                x = x[:, :D]
                pm = r.permutation(len(x))
                items.append((x, y, pm[:NPTS], pm[:REF]))
            for sc, f in score_many(s1, pool, items):
                X.append(f), Y.append([sc[p] for p in PAIRS])
            if len(X) % 96 == 0:
                Ya = np.array(Y)
                print(f"{len(X)} puzzles | s1 no blur {Ya[:, PAIRS.index((0.0, 's1'))].mean():.3f} | best method (no blur) "
                      f"{Ya[:, [PAIRS.index((0.0, m)) for m in METHODS]].max(1).mean():.3f} | best pair {Ya.max(1).mean():.3f}", flush=True)
    np.savez(os.path.join(HERE, "results", f"blur_picker_data{TAG}.npz"), X=np.array(X), Y=np.array(Y))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    d = np.load(os.path.join(HERE, "results", f"blur_picker_data{TAG}.npz"))
    X, Y = d["X"], d["Y"]
    fit = lambda X_, Y_: [HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=0).fit(X_, Y_[:, j]) for j in range(Y_.shape[1])]  # noqa: E731
    cut = int(0.85 * len(X))
    ms = fit(X[:cut], Y[:cut])
    pred = np.stack([m.predict(X[cut:]) for m in ms], 1)
    H = Y[cut:]
    m0 = [PAIRS.index((0.0, m)) for m in METHODS]
    print("held-out practice: s1 %.3f | method picker %.3f | blur+method picker %.3f | oracle pair %.3f" % (
        H[:, PAIRS.index((0.0, "s1"))].mean(), H[np.arange(len(H)), np.array(m0)[pred[:, m0].argmax(1)]].mean(),
        H[np.arange(len(H)), pred.argmax(1)].mean(), H.max(1).mean()), flush=True)
    joblib.dump(fit(X, Y), os.path.join(HERE, "results", f"blur_picker{TAG}.joblib"))


def evaluate():
    import joblib

    from eval_grid import full_sets

    s1 = S1()
    ms = joblib.load(os.path.join(HERE, "results", f"blur_picker{TAG}.joblib"))
    m0 = [PAIRS.index((0.0, m)) for m in METHODS]
    keys = ["s1 alone", "method picker (no blur)", "BLUR + METHOD PICKER", "best method alone (oracle)", "best blur + method (oracle)"]
    out = {}
    with Pool(22) as pool:
        for name, x, y, r in full_sets():
            acc = {k: [] for k in keys}
            choice = []
            pms = [np.random.default_rng([seed, len(x)]).permutation(len(x)) for seed in range(3)]
            got = score_many(s1, pool, [(x, y, pm[:min(NPTS, len(x))], pm[:min(REF, len(x))]) for pm in pms])
            for sc, f in got:
                s = np.array([sc[p] for p in PAIRS])
                pr = np.array([m.predict(f[None])[0] for m in ms])
                acc["s1 alone"].append(sc[(0.0, "s1")])
                acc["method picker (no blur)"].append(s[m0][int(np.argmax(pr[m0]))])
                acc["BLUR + METHOD PICKER"].append(s[int(np.argmax(pr))])
                acc["best method alone (oracle)"].append(s[m0].max())
                acc["best blur + method (oracle)"].append(s.max())
                choice.append(PAIRS[int(np.argmax(pr))])
            out[name] = {k: float(np.mean(v)) for k, v in acc.items()}
            out[name]["choices"] = [f"blur {b} + {m}" for b, m in choice]
            print(f"{name:<34} s1 {out[name]['s1 alone']:.3f}  blur+method picker {out[name]['BLUR + METHOD PICKER']:.3f} ({out[name]['choices'][0]})"
                  f"  oracle {out[name]['best blur + method (oracle)']:.3f}", flush=True)
    L = [f"# Asher: pick the blur, then pick the method (DEV data, 3 x {NPTS} + nearest neighbour; main model {CKPT})", "",
         f"Blur levels {BLURS} (x sqrt(features), one mean-shift step); methods {METHODS}. Pickers trained on synthetic puzzles only.", "",
         "| Version | Dev score | 2-D | higher-D |", "|---|---:|---:|---:|"]
    for k in keys:
        a = np.mean([v[k] for n, v in out.items() if n.endswith("(2-D)")])
        b = np.mean([v[k] for n, v in out.items() if not n.endswith("(2-D)")])
        L.append(f"| {k} | {(a + b) / 2:.3f} | {a:.3f} | {b:.3f} |")
    rb = np.random.default_rng(0)
    for k in ("method picker (no blur)", "BLUR + METHOD PICKER"):
        d2 = np.array([v[k] - v["s1 alone"] for n, v in out.items() if n.endswith("(2-D)")])
        dh = np.array([v[k] - v["s1 alone"] for n, v in out.items() if not n.endswith("(2-D)")])
        bs = [(rb.choice(d2, len(d2)).mean() + rb.choice(dh, len(dh)).mean()) / 2 for _ in range(4000)]
        L.append(f"\n{k} minus s1: {(d2.mean() + dh.mean()) / 2:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (higher-D {dh.mean():+.3f}, 2-D {d2.mean():+.3f})")
    ch = [c for v in out.values() for c in v["choices"]]
    top = sorted(set(ch), key=ch.count, reverse=True)[:8]
    L.append("\nMost chosen pairs on dev: " + ", ".join(f"{c} ({ch.count(c)})" for c in top))
    open(os.path.join(HERE, "results", f"blur_picker{TAG}.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", f"blur_picker{TAG}.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"gen": lambda: gen(int(sys.argv[2])), "train": train, "eval": evaluate}[sys.argv[1]]()

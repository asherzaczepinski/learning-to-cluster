"""Asher's hard picker (picker/PLAN.md): look at the data, pick ONE of five methods, use its answer as is.

    python pick.py smoke      # 6 practice problems, timing, estimated full cost
    python pick.py gen        # all practice problems -> results/practice.npz (saved every batch; MINUTES budget)
    python pick.py train      # leave-family-out CV, gate -> results/cv.md, cv.json; final picker -> results/picker.joblib
"""

import json
import os
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "proto"))
os.environ.setdefault("NPTS", "800")
RES = os.path.join(HERE, "results")
NS, NSUB, CAP, MAXK = 800, 500, 5000, 20
METHODS = ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH"]
SHAPES_CK = "ckpt_vbig_control_q2.pt"
KNN = 15
TESTS = ("final4", "final5", "final6", "final7")
# related sources stay in the same cross-validation fold (PLAN.md pre-mortem 1); anything not listed is its own family
FAMILY = {
    "cifar": ["cifar10", "cifar100_20"],
    "imagenet": ["stl10", "imagenette", "imagewoof"],
    "flowers": ["flowers102", "tf_flowers"],
    "digits": ["usps", "optdigits", "pendigits", "svhn", "kmnist"],
    "coil": ["coil20", "coil100"],
    "single-cell": ["zhengmix4eq", "koh2016", "kolodziejczyk", "cellbench3", "cellbench5", "kumar2014"],
    "cytometry": ["levine32_H1", "levine13", "samusik01"],
    "news": ["agnews", "bbcnews", "newsgroups20", "yahoo", "dbpedia"],
    "stack": ["stackoverflow", "stackexchange"],
    "grain": ["rice", "raisin"],
}
FAM = {n: f for f, ns in FAMILY.items() for n in ns}


def zs(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def as_int(y):
    y = np.asarray(y)
    if y.dtype.kind in "iu":
        return y.astype(int)
    return np.unique(y.astype(str), return_inverse=True)[1]


# ---------------------------------------------------------------- practice problems (lazy: specs, then materialize)

def specs():
    """Lightweight list of problem specs; the data are loaded when a batch needs them."""
    from eval_grid import full_sets

    out = []
    for t in TESTS:
        for m in json.load(open(os.path.join(ROOT, t, "data", "manifest.json"))):
            if m["kind"].startswith("synth"):
                continue
            K = int(m["K"]) if m.get("K") else None
            fam = "real:" + FAM.get(m["name"], m["name"])
            out += [dict(kind="real-whole", src=m["name"], fam=fam, test=t, seed=s, cls=None) for s in (0, 1, 2)]
            nsub = 24 if (K or 99) >= 4 else 6   # a 2-group set has only one subset: fewer copies, each a different sample
            out += [dict(kind="real-subset", src=m["name"], fam=fam, test=t, seed=j, sub=j) for j in range(nsub)]
            if K is not None and K > MAXK:
                out = [o for o in out if not (o["src"] == m["name"] and o["kind"] == "real-whole")]
    for name, x, y, _ in full_sets():
        base = name.split(" (")[0]
        out += [dict(kind="dev-whole", src=name, fam="dev:" + base, seed=0)]
        out += [dict(kind="dev-subset", src=name, fam="dev:" + base, seed=j, sub=j) for j in range(4)]
    for f in sorted(os.listdir(os.path.join(ROOT, "realpool", "cache"))):
        if f.endswith(".npz"):
            out.append(dict(kind="pool", src=f, fam="pool:" + f, seed=0))
    out += [dict(kind="synthetic", src=f"syn{20000 + i}", fam=f"syn:{i}", seed=0, i=i) for i in range(600)]
    order = np.random.default_rng(0).permutation(len(out))   # mixed batches: a cut-off run still has every kind
    return [out[i] for i in order]


_CACHE = {}


def _real(test, name):
    key = (test, name)
    if key not in _CACHE:
        z = np.load(os.path.join(ROOT, test, "data", name + ".npz"))
        _CACHE[key] = (z["X"].astype(float), as_int(z["y"]))
    return _CACHE[key]


def _dev(name):
    if not _CACHE.get("dev"):
        from eval_grid import full_sets

        _CACHE["dev"] = {n: (x.astype(float), as_int(y)) for n, x, y, _ in full_sets()}
    return _CACHE["dev"][name]


def _subset(x, y, r, scale):
    cls = np.unique(y[y >= 0])
    if len(cls) < 2:
        return None
    k = int(r.integers(2, min(MAXK, len(cls)) + 1))
    pick = r.choice(cls, k, replace=False)
    idx = np.where(np.isin(y, pick))[0]
    if len(idx) > CAP:
        idx = r.choice(idx, CAP, replace=False)
    xx = x[idx]
    xx = zs(xx) if scale == "feature" else (xx - xx.mean(0)) / (xx.std() + 1e-12)
    return xx, y[idx]


def materialize(s):
    """spec -> (x, y) or None. y is never passed to the clue code."""
    from hybrid import prep

    r = np.random.default_rng([zlib.crc32(s["src"].encode()), s.get("sub", 99), s.get("i", 0)])
    if s["kind"] == "real-whole":
        return _real(s["test"], s["src"])
    if s["kind"] == "real-subset":
        return _subset(*_real(s["test"], s["src"]), r, "feature")
    if s["kind"] == "dev-whole":
        x, y = _dev(s["src"])
        return (x, y) if len(np.unique(y[y >= 0])) <= MAXK else _subset(x, y, r, "global")
    if s["kind"] == "dev-subset":
        return _subset(*_dev(s["src"]), r, "global")
    if s["kind"] == "pool":
        d = np.load(os.path.join(ROOT, "realpool", "cache", s["src"]), allow_pickle=True)
        y = as_int(d["y"])
        if len(np.unique(y)) < 2 or d["X"].shape[1] < 2 or len(y) < 100:
            return None
        x, y = prep(d["X"], y, 5)
        if len(np.unique(y)) > MAXK:
            return _subset(x, y, r, "feature")
        if len(x) > CAP:
            i = r.choice(len(x), CAP, replace=False)
            x, y = zs(x[i]), y[i]
        return x, y
    from convention import sample

    D = int(np.random.default_rng(20000 + s["i"]).choice([2, 2, 2, 3, 4, 8]))
    x, y = sample(2000, np.random.default_rng(20000 + s["i"]), D, 1)
    return x[:, :D].astype(float), as_int(y)


# ---------------------------------------------------------------- the five methods

def hdbscan(xs):
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=10).fit_predict(xs)


def _gmm(xs):
    from hybrid import gmm_fit

    try:
        return gmm_fit(xs)
    except Exception:  # noqa: BLE001  (every k failed: one group)
        return np.zeros(len(xs), int), [1, 0.0, 1.0, 0.0, 0.0, 0.0]


def _refit(xs, k):
    from sklearn.mixture import GaussianMixture

    try:
        return GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit_predict(xs)
    except Exception:  # noqa: BLE001
        return np.zeros(len(xs), int)


def resamples(n):
    """3 resamples of the 800-point sample for stability: its first NSUB points (v1) and 2 random NSUB-point subsets"""
    nsub = min(NSUB, n * 5 // 8)
    return [np.arange(nsub)] + [np.sort(np.random.default_rng(r).choice(n, nsub, replace=False)) for r in (1, 2)]


def cpu_methods(xs):
    """GMM, SPHERE, HDBSCAN on the sample, and again on each resample (stability)."""
    dirs = xs - xs.mean(0)
    dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9)
    lg, fg = _gmm(xs)
    ls, fs = _gmm(dirs)
    lh = hdbscan(xs)
    full = {"GMM": np.asarray(lg), "SPHERE": np.asarray(ls), "HDBSCAN": np.asarray(lh)}
    sub = [{"GMM": _refit(xs[i], len(set(lg.tolist()))), "SPHERE": _refit(dirs[i], len(set(ls.tolist()))),
            "HDBSCAN": hdbscan(xs[i])} for i in resamples(len(xs))]
    return full, sub, list(fg), list(fs)


class GPU:
    """Pair matrices on the GPU; turning them into groups (decode) runs in the worker pool, not here."""

    def __init__(self):
        from train_convention import load_conv

        self.dev = "cuda"
        self.m = load_conv(os.path.join(ROOT, "proto", SHAPES_CK), self.dev).eval()

    def _t(self, xs):
        import torch

        from hd import DMAX

        x = np.zeros((1, len(xs), DMAX), np.float32)
        x[0, :, :xs.shape[1]] = (xs - xs.mean(0)) / (xs.std() + 1e-9)
        return torch.from_numpy(x).to(self.dev)

    def shapes(self, xs):
        """as blur_picker.S1 (the shape transformer alone): pair matrix + noise mask"""
        import torch

        t = self._t(xs)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, nl = self.m(t, torch.ones(t.shape[:2], device=self.dev))
        return torch.sigmoid(lg[0]).float().cpu().numpy(), torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5

    def graph(self, xs):
        """communities of the 15-nearest-neighbour graph, as experts_full.py"""
        import torch

        t = self._t(xs)[..., :xs.shape[1]]
        with torch.no_grad():
            d = torch.cdist(t, t)
            d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            idx = d.topk(min(KNN, len(xs) - 1), dim=-1, largest=False).indices
            A = torch.zeros(1, len(xs), len(xs), device=t.device).scatter_(2, idx, 1.0)
            W = torch.maximum(A, A.transpose(1, 2))
            Tm = W / W.sum(-1, keepdim=True)
            for _ in range(3):   # 8 steps
                Tm = Tm @ Tm
            Mn = Tm / (Tm.norm(dim=-1, keepdim=True) + 1e-9)
            P = (Mn @ Mn.transpose(1, 2)).clamp(1e-4, 1 - 1e-4)[0].cpu().numpy()
        return P, np.zeros(len(xs), bool)

    def run(self, xs):
        """-> 8 (P, noise) jobs [SHAPES, SHAPES on 3 resamples, GRAPH, GRAPH on 3 resamples] + shape model pair statistics"""
        rs = resamples(len(xs))
        P, N = self.shapes(xs)
        off = ~np.eye(len(xs), dtype=bool)
        q = np.clip(P[off], 1e-6, 1 - 1e-6)
        st = [P[off].mean(), P[off].std(), N.mean(), float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).mean())]
        return [(P, N)] + [self.shapes(xs[i]) for i in rs] + [self.graph(xs)] + [self.graph(xs[i]) for i in rs], st


def decode_job(a):
    from model import decode

    return np.asarray(decode(*a))


# ---------------------------------------------------------------- clues (no labels) and scores (labels)

def clues(xs, full, subs, extra, n_all):
    """Label-free clues. Never receives y. The first 57 are v1's exactly (so v1 can be rerun on the same problems);
    v2 adds a closer look at each method's answer and every per-method clue relative to the best method's."""
    from sklearn.metrics import adjusted_rand_score as AR
    from sklearn.metrics import silhouette_score

    f = [xs.shape[1], np.log(n_all), np.log(len(xs))]
    sv = np.linalg.svd(xs - xs.mean(0), compute_uv=False) ** 2
    f += list((sv / sv.sum())[:3]) + [0.0] * (3 - min(3, len(sv)))
    for m in METHODS:
        lab = full[m]
        keep = lab >= 0
        ks = np.unique(lab[keep])
        cnt = np.array([(lab == c).sum() for c in ks]) if len(ks) else np.array([len(lab)])
        try:
            sil = float(silhouette_score(xs[keep], lab[keep])) if 2 <= len(ks) < keep.sum() else 0.0
        except Exception:  # noqa: BLE001
            sil = 0.0
        nsub = len(subs[0][m])
        f += [np.log(max(len(ks), 1)), cnt.max() / len(lab), 1 - keep.mean(), sil, AR(lab[:nsub], subs[0][m])]
    for i in range(len(METHODS)):
        for j in range(i + 1, len(METHODS)):
            f.append(AR(full[METHODS[i]], full[METHODS[j]]))
    f += list(extra)
    return f + clues_v2(xs, full, subs, f)


def clues_v2(xs, full, subs, f1):
    """Per method: neighbour agreement (do a point's 10 nearest neighbours share its group?), stability on 3 resamples
    (mean, min), Calinski-Harabasz, Davies-Bouldin, evenness of group sizes, agreement with the other four. Then all 13
    per-method clues (v1's 5 + these 8) minus the best method's value, so the picker compares methods directly."""
    from sklearn.metrics import adjusted_rand_score as AR
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
    from sklearn.neighbors import NearestNeighbors

    nb = NearestNeighbors(n_neighbors=min(11, len(xs))).fit(xs).kneighbors(xs, return_distance=False)[:, 1:]
    rs = resamples(len(xs))
    pairs = {}
    for i in range(len(METHODS)):
        for j in range(i + 1, len(METHODS)):
            pairs[i, j] = pairs[j, i] = AR(full[METHODS[i]], full[METHODS[j]])
    C = []
    for mi, m in enumerate(METHODS):
        lab = full[m]
        keep = lab >= 0
        ks, cnt = np.unique(lab[keep], return_counts=True)
        same = ((lab[nb] == lab[:, None]) & keep[:, None]).mean(1)
        st = [AR(lab[i], s[m]) for i, s in zip(rs, subs)]
        ch = db = 0.0
        if 2 <= len(ks) < keep.sum():
            try:
                ch = float(np.log1p(calinski_harabasz_score(xs[keep], lab[keep])))
                db = float(davies_bouldin_score(xs[keep], lab[keep]))
            except Exception:  # noqa: BLE001
                pass
        p = cnt / cnt.sum() if len(cnt) else np.array([1.0])
        even = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
        v1 = f1[6 + 5 * mi:11 + 5 * mi]
        C.append(list(v1) + [same[keep].mean() if keep.any() else 0.0, np.mean(st), np.min(st), np.std(st), ch, db, even,
                             np.mean([pairs[mi, j] for j in range(len(METHODS)) if j != mi])])
    C = np.array(C, float)
    return list(C[:, 5:].ravel()) + list((C - C.max(0)).ravel())


def clues_and_scores(a):
    from hybrid import ari, spread

    x, y, xs, full, sub, extra = a
    return clues(xs, full, sub, extra, len(x)), [ari(y, spread(x, xs, full[m])) for m in METHODS]


# ---------------------------------------------------------------- generation

def gen(smoke=False):
    os.makedirs(RES, exist_ok=True)
    sp = specs()
    if smoke:
        by = {k: [s for s in sp if s["kind"] == k] for k in ("real-whole", "real-subset", "pool", "dev-whole", "synthetic")}
        sp = [by["real-whole"][0], by["real-subset"][0], by["real-subset"][5], by["pool"][0], by["dev-whole"][0], by["synthetic"][0]]
    else:
        json.dump(sorted({s["src"] for s in sp}), open(os.path.join(RES, "practice_sources.json"), "w"), indent=0)
    budget = float(os.environ.get("MINUTES", "75")) * 60
    pool = Pool(max(2, (os.cpu_count() or 4) - 2))   # workers start before CUDA (PLAN.md pre-mortem 9)
    gpu = GPU()
    F, S, META = [], [], []
    t0 = time.time()
    B = 6 if smoke else 48
    for b in range(0, len(sp), B):
        batch = []
        for s in sp[b:b + B]:
            try:
                got = materialize(s)
            except ModuleNotFoundError:   # one-group synthetic shapes need clusterability/prior2.py; out of scope anyway
                continue
            except Exception as e:  # noqa: BLE001
                print("skip", s["src"], repr(e)[:120], flush=True)
                continue
            if got is None or len(got[0]) < 40 or len(np.unique(got[1][got[1] >= 0])) < 2:   # scope: 2-20 groups
                continue
            x, y = got
            pm = np.random.default_rng([s["seed"], len(x)]).permutation(len(x))
            batch.append((s, x, y, x[pm[:min(NS, len(x))]]))
        if not batch:
            continue
        tb = time.time()
        cpu = pool.map_async(cpu_methods, [xs for _, _, _, xs in batch], chunksize=1)
        g = [gpu.run(xs) for _, _, _, xs in batch]
        tg = time.time() - tb
        dec = pool.map(decode_job, [j for jobs, _ in g for j in jobs], chunksize=1)
        c = cpu.get()
        args = []
        for i, ((s, x, y, xs), (_, st), (cf, cs, fg, fs)) in enumerate(zip(batch, g, c)):
            d8 = dec[8 * i:8 * i + 8]
            gf = {"SHAPES": d8[0], "GRAPH": d8[4]}
            subs = [{**c_r, "SHAPES": d8[1 + r], "GRAPH": d8[5 + r]} for r, c_r in enumerate(cs)]
            args.append((x, y, xs, {**cf, **gf}, subs, fg + fs + st))
        for (s, *_), (f, sc) in zip(batch, pool.map(clues_and_scores, args, chunksize=1)):
            F.append(f), S.append(sc), META.append({k: s[k] for k in ("kind", "src", "fam", "seed")} | {"sub": s.get("sub", s.get("i", -1))})
        el = time.time() - t0
        Sa = np.array(S)
        print(f"{el:6.0f}s {len(F):5d}/{len(sp)} problems (batch {time.time() - tb:4.1f}s, GPU {tg:4.1f}s) | mean ARI "
              + " ".join(f"{m} {v:.3f}" for m, v in zip(METHODS, Sa.mean(0))) + f" | perfect pick {Sa.max(1).mean():.3f}", flush=True)
        np.savez(os.path.join(RES, "practice_smoke.npz" if smoke else "practice.npz"), F=np.array(F, float), S=Sa,
                 META=np.array([json.dumps(m) for m in META]))
        if el > budget:
            print(f"time budget reached after {len(F)} problems; stopping (saved)", flush=True)
            break
    pool.close()
    if smoke:
        print(f"SMOKE OK: {len(F)} problems in {time.time() - t0:.0f}s (one batch of 6)", flush=True)
        for m, f, s in zip(META, F, S):
            print(m["kind"], m["src"], len(f), "clues | ARI", " ".join(f"{v:.2f}" for v in s), flush=True)


# ---------------------------------------------------------------- picker: leave-family-out CV, gate, final fit

def _model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)


def fit_predict(Ftr, Str, Fte, w=None):
    rel = Str - Str.mean(1, keepdims=True)
    return np.stack([_model().fit(Ftr, rel[:, j], sample_weight=w).predict(Fte) for j in range(len(METHODS))], 1)


# v3 (Asher, Dec 21; fixed before running): (a) practice problems count by how much they look like the real data the
# picker is for; (b) start from GMM and switch only when another method is predicted clearly better.
KIND_W = {"real-whole": 1.0, "real-subset": 1.0, "dev-whole": 1.0, "dev-subset": 1.0, "synthetic": 0.5, "pool": 0.25}
MARGIN3 = 0.05   # switch away from GMM only if predicted gain over GMM > 0.05 (the H4 margin of tests 7-8)


def pick_with_margin(pred, margin):
    gi = METHODS.index("GMM")
    best = pred.argmax(1)
    return np.where(pred[np.arange(len(pred)), best] - pred[:, gi] > margin, best, gi)


def boot(d, seed=0):
    rb = np.random.default_rng(seed)
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cv(F, S, fam):
    from sklearn.model_selection import GroupKFold

    pred = np.zeros_like(S)
    for tr, te in GroupKFold(5).split(F, S, fam):
        pred[te] = fit_predict(F[tr], S[tr], F[te])
    pick = pred.argmax(1)
    return pick, S[np.arange(len(S)), pick]


def train3():
    """v2 vs v3a (weights) vs v3b (GMM default, margin) vs v3 (both): same problems and folds as cv_v2.md."""
    from sklearn.model_selection import GroupKFold

    d = np.load(os.path.join(RES, "practice.npz"))
    F, S = d["F"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    w = np.array([KIND_W[k] for k in kind])
    gi = METHODS.index("GMM")
    P = {"plain": np.zeros_like(S), "weighted": np.zeros_like(S)}
    for tr, te in GroupKFold(5).split(F, S, fam):
        P["plain"][te] = fit_predict(F[tr], S[tr], F[te])
        P["weighted"][te] = fit_predict(F[tr], S[tr], F[te], w[tr])
    picks = {"v2": P["plain"].argmax(1), "v3a weights": P["weighted"].argmax(1),
             "v3b GMM default": pick_with_margin(P["plain"], MARGIN3), "v3 both": pick_with_margin(P["weighted"], MARGIN3)}
    for mg in (0.02, 0.1):   # sensitivity only; not used to choose
        picks[f"(v3 both, margin {mg})"] = pick_with_margin(P["weighted"], mg)
    wr = kind == "real-whole"
    names = sorted(set(src[wr]))
    syn = kind == "synthetic"
    gmm = np.array([S[wr & (src == n), gi].mean() for n in names])
    L = ["# Picker v3 (Asher's weighting + GMM default) vs v2: leave-family-out CV, same problems and folds", "",
         f"Weights by kind {KIND_W}; margin {MARGIN3} (fixed before the run). Whole real sets: {len(names)}.", "",
         "| Version | whole real | vs GMM [95% CI] | vs v2 [95% CI] | worst loss to GMM | shapes | GMM picked |", "|---|---:|---:|---:|---:|---:|---:|"]
    per = {}
    for v, pk in picks.items():
        got = S[np.arange(len(S)), pk]
        per[v] = np.array([got[wr & (src == n)].mean() for n in names])
    out = {}
    for v, pk in picks.items():
        got = S[np.arange(len(S)), pk]
        m, lo, hi = boot(per[v] - gmm)
        m2, lo2, hi2 = boot(per[v] - per["v2"])
        out[v] = {"real": float(per[v].mean()), "vs_gmm": [m, lo, hi], "vs_v2": [m2, lo2, hi2], "syn": float(got[syn].mean()),
                  "gate": bool(lo > 0 and got[syn].mean() >= S[syn, gi].mean())}
        L.append(f"| {v} | {per[v].mean():.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] | "
                 f"{(per[v] - gmm).min():+.3f} | {got[syn].mean():.3f} | {np.mean(pk == gi):.0%} |")
    best = "v3 both" if out["v3 both"]["gate"] and out["v3 both"]["real"] > out["v2"]["real"] else "v2"
    L += ["", f"GMM + BIC alone: whole real {gmm.mean():.3f}.", "",
          f"**Adoption rule (fixed before the run): v3 ('both') replaces v2 for the NEXT test only if it passes the gate and beats v2 "
          f"on whole real sets: {best}.** Test 8 uses v2 regardless (frozen)."]
    open(os.path.join(RES, "cv_v3.md"), "w").write("\n".join(L) + "\n")
    json.dump(out | {"use_next": best}, open(os.path.join(RES, "cv_v3.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


def train():
    """Leave-family-out CV of v1 (first 57 clues) and v2 (all clues) on the same problems and folds; gate; adoption."""
    import joblib

    d = np.load(os.path.join(RES, "practice.npz"))
    F, S = d["F"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    gi = METHODS.index("GMM")
    runs = {"v1": cv(F[:, :57], S, fam), "v2": cv(F, S, fam)}
    w = kind == "real-whole"
    names = sorted(set(src[w]))
    syn = kind == "synthetic"
    L = ["# Hard picker v1 vs v2: leave-family-out cross-validation (plan, gate, adoption rule: picker/PLAN.md)", "",
         f"{len(S)} practice problems; v1 = {57} clues, v2 = {F.shape[1]} clues. Mean ARI on held-out problems.", "",
         "| Problems | n | v1 | v2 | " + " | ".join(METHODS) + " | perfect pick |", "|---|---:|---:|---:|" + "---:|" * (len(METHODS) + 1)]
    for k in ("real-whole", "real-subset", "dev-whole", "dev-subset", "pool", "synthetic"):
        kk = kind == k
        if kk.any():
            L.append(f"| {k} | {kk.sum()} | {runs['v1'][1][kk].mean():.3f} | **{runs['v2'][1][kk].mean():.3f}** | "
                     + " | ".join(f"{S[kk, j].mean():.3f}" for j in range(len(METHODS))) + f" | {S[kk].max(1).mean():.3f} |")
    res = {}
    for v, (pick, got) in runs.items():
        per = np.array([got[w & (src == n)].mean() for n in names])
        gmm = np.array([S[w & (src == n), gi].mean() for n in names])
        m, lo, hi = boot(per - gmm)
        ok = lo > 0 and got[syn].mean() >= S[syn, gi].mean()
        res[v] = {"real": float(per.mean()), "gmm": float(gmm.mean()), "diff": m, "lo": lo, "hi": hi, "gate": bool(ok),
                  "syn": float(got[syn].mean()), "per": per}
        L += ["", f"**{v}: whole real sets ({len(names)}) {per.mean():.3f} vs GMM {gmm.mean():.3f}, {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; "
              f"shapes {got[syn].mean():.3f} vs GMM {S[syn, gi].mean():.3f}. Gate: {'PASS' if ok else 'FAIL'}.** Picks: "
              + ", ".join(f"{mm} {np.mean(pick == j):.0%}" for j, mm in enumerate(METHODS))]
    dm, dlo, dhi = boot(res["v2"]["per"] - res["v1"]["per"])
    use = "v2" if res["v2"]["gate"] and res["v2"]["real"] > res["v1"]["real"] else "v1"
    L += ["", f"v2 minus v1 on whole real sets: {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}].", "",
          f"**Adoption rule (v2 only if it passes the gate and beats v1 on whole real sets): use {use} for test 8.**", "",
          "## Whole real sets (held out)", "", "| Set | v1 | v2 | GMM | best single | v2 picks |", "|---|---:|---:|---:|---:|---|"]
    for i, n in enumerate(names):
        ms = [S[w & (src == n), j].mean() for j in range(len(METHODS))]
        L.append(f"| {n} | {res['v1']['per'][i]:.3f} | {res['v2']['per'][i]:.3f} | {ms[gi]:.3f} | {max(ms):.3f} ({METHODS[int(np.argmax(ms))]}) | "
                 + " ".join(METHODS[p] for p in runs["v2"][0][w & (src == n)]) + " |")
    open(os.path.join(RES, "cv_v2.md"), "w").write("\n".join(L) + "\n")
    json.dump({v: {k: x for k, x in r.items() if k != "per"} for v, r in res.items()} | {"v2_minus_v1": [dm, dlo, dhi], "use": use},
              open(os.path.join(RES, "cv_v2.json"), "w"), indent=1)
    rel = S - S.mean(1, keepdims=True)
    for v, FF in (("v1", F[:, :57]), ("v2", F)):
        joblib.dump([_model().fit(FF, rel[:, j]) for j in range(len(METHODS))], os.path.join(RES, f"picker_{v}.joblib"))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"smoke": lambda: gen(True), "gen": gen, "train": train, "train3": train3}[sys.argv[1]]()

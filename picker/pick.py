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


def cpu_methods(xs):
    """GMM, SPHERE, HDBSCAN on the sample, and again on its first NSUB points (stability)."""
    nsub = min(NSUB, len(xs) * 5 // 8)
    dirs = xs - xs.mean(0)
    dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9)
    lg, fg = _gmm(xs)
    ls, fs = _gmm(dirs)
    lh = hdbscan(xs)
    full = {"GMM": np.asarray(lg), "SPHERE": np.asarray(ls), "HDBSCAN": np.asarray(lh)}
    sub = {"GMM": _refit(xs[:nsub], len(set(lg.tolist()))), "SPHERE": _refit(dirs[:nsub], len(set(ls.tolist()))),
           "HDBSCAN": hdbscan(xs[:nsub])}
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
        """-> 4 (P, noise) jobs [SHAPES, SHAPES sub, GRAPH, GRAPH sub] and the shape model's pair statistics"""
        nsub = min(NSUB, len(xs) * 5 // 8)
        P, N = self.shapes(xs)
        off = ~np.eye(len(xs), dtype=bool)
        q = np.clip(P[off], 1e-6, 1 - 1e-6)
        st = [P[off].mean(), P[off].std(), N.mean(), float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).mean())]
        return [(P, N), self.shapes(xs[:nsub]), self.graph(xs), self.graph(xs[:nsub])], st


def decode_job(a):
    from model import decode

    return np.asarray(decode(*a))


# ---------------------------------------------------------------- clues (no labels) and scores (labels)

def clues(xs, full, sub, extra, n_all):
    """Label-free clues. Never receives y."""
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
        nsub = len(sub[m])
        f += [np.log(max(len(ks), 1)), cnt.max() / len(lab), 1 - keep.mean(), sil, AR(lab[:nsub], sub[m])]
    for i in range(len(METHODS)):
        for j in range(i + 1, len(METHODS)):
            f.append(AR(full[METHODS[i]], full[METHODS[j]]))
    return f + list(extra)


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
            except Exception as e:  # noqa: BLE001
                print("skip", s["src"], repr(e)[:120], flush=True)
                continue
            if got is None or len(got[0]) < 40:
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
            ls, ls_sub, lgr, lgr_sub = dec[4 * i:4 * i + 4]
            gf, gs = {"SHAPES": ls, "GRAPH": lgr}, {"SHAPES": ls_sub, "GRAPH": lgr_sub}
            args.append((x, y, xs, {**cf, **gf}, {**cs, **gs}, fg + fs + st))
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


def fit_predict(Ftr, Str, Fte):
    rel = Str - Str.mean(1, keepdims=True)
    return np.stack([_model().fit(Ftr, rel[:, j]).predict(Fte) for j in range(len(METHODS))], 1)


def boot(d, seed=0):
    rb = np.random.default_rng(seed)
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def train():
    import joblib
    from sklearn.model_selection import GroupKFold

    d = np.load(os.path.join(RES, "practice.npz"))
    F, S = d["F"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    pred = np.zeros_like(S)
    for tr, te in GroupKFold(5).split(F, S, fam):
        pred[te] = fit_predict(F[tr], S[tr], F[te])
    pick = pred.argmax(1)
    got = S[np.arange(len(S)), pick]
    gi = METHODS.index("GMM")
    L = ["# Hard picker: leave-family-out cross-validation (plan and gate: picker/PLAN.md)", "",
         f"{len(S)} practice problems. Each row: mean ARI on held-out problems (the picker never saw that family).", "",
         "| Problems | n | PICKER | " + " | ".join(METHODS) + " | perfect pick |", "|---|---:|---:|" + "---:|" * (len(METHODS) + 1)]
    for k in ("real-whole", "real-subset", "dev-whole", "dev-subset", "pool", "synthetic"):
        w = kind == k
        if w.any():
            L.append(f"| {k} | {w.sum()} | **{got[w].mean():.3f}** | " + " | ".join(f"{S[w, j].mean():.3f}" for j in range(len(METHODS)))
                     + f" | {S[w].max(1).mean():.3f} |")
    w = kind == "real-whole"
    names = sorted(set(src[w]))
    per = {n: (got[w & (src == n)].mean(), S[w & (src == n), gi].mean(), [S[w & (src == n), j].mean() for j in range(len(METHODS))],
               [METHODS[p] for p in pick[w & (src == n)]]) for n in names}
    diff = np.array([per[n][0] - per[n][1] for n in names])
    m, lo, hi = boot(diff)
    syn = kind == "synthetic"
    syn_ok = got[syn].mean() >= S[syn, gi].mean()
    ok = lo > 0 and syn_ok
    L += ["", f"**Whole real sets ({len(names)}, one vote each): picker {np.mean([per[n][0] for n in names]):.3f} vs GMM "
          f"{np.mean([per[n][1] for n in names]):.3f}; difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}].**",
          f"Synthetic shapes: picker {got[syn].mean():.3f} vs GMM {S[syn, gi].mean():.3f}.", "",
          f"**Gate (whole interval above 0 on real, not below GMM on shapes): {'PASS' if ok else 'FAIL'}**", "",
          "Picks on held-out problems: " + ", ".join(f"{mm} {np.mean(pick == j):.0%}" for j, mm in enumerate(METHODS)), "",
          "## Whole real sets (held out)", "", "| Set | PICKER | GMM | best single | picks |", "|---|---:|---:|---:|---|"]
    for n in names:
        p, g, ms, pk = per[n]
        L.append(f"| {n} | {p:.3f} | {g:.3f} | {max(ms):.3f} ({METHODS[int(np.argmax(ms))]}) | {' '.join(pk)} |")
    open(os.path.join(RES, "cv.md"), "w").write("\n".join(L) + "\n")
    json.dump({"diff": m, "lo": lo, "hi": hi, "gate": bool(ok), "per_set": {n: [float(per[n][0]), float(per[n][1])] for n in names}},
              open(os.path.join(RES, "cv.json"), "w"), indent=1)
    rel = S - S.mean(1, keepdims=True)
    joblib.dump([_model().fit(F, rel[:, j]) for j in range(len(METHODS))], os.path.join(RES, "picker.joblib"))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"smoke": lambda: gen(True), "gen": gen, "train": train}[sys.argv[1]]()

"""Size test (final3/PREREGISTRATION.md): does the model hold up on FULL datasets of 5,000 to 1,000,000 points?
Runs on the rented GPU only.

    python scale.py run          # -> final3/raw_scale.json (one record per dataset: ARI + seconds per method)
    python scale.py analyze      # -> final3/RESULTS.md, final3/results_tests.json
    SMOKE=1 python scale.py run  # crash check on two small synthetic sets that are not in the test

Methods (all fixed in the pre-registration):
  grid model           Asher's cubes: every point in, at most 1,024 occupied cubes as tokens, points inherit (GRID_CKPT)
  winner + NN          the second test's model on 400 random points, the rest get their nearest sampled point's group
  HDBSCAN default      min_cluster_size=10 (as in both earlier tests), all points
  HDBSCAN scaled       min_cluster_size=max(10, n // 1000), all points
HDBSCAN runs in a child process with a time limit; a run past the limit is recorded as did-not-finish (DNF).
"""

import json
import multiprocessing as mp
import os
import re
import sys
import time
import warnings

import torch  # noqa: F401  (before sklearn)
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("final", "final2", "proto"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from run import DMAX, ari, load_file  # noqa: E402

GAG = os.path.join(ROOT, "testsets", "gagolewski")
T2 = os.path.join(ROOT, "testsets2")
HDB_LIMIT = int(os.environ.get("HDB_LIMIT", 900))  # seconds per HDBSCAN run
NJOBS = int(os.environ.get("NJOBS", -1))  # CPU cores for HDBSCAN and nearest neighbour (-1 = all)
G = "grid model (all points)"
W = "winner, 400 pts + nearest neighbour"
HD = "HDBSCAN default (mcs=10, all points)"
HS = "HDBSCAN scaled (mcs=max(10, n/1000), all points)"
METHODS = [G, W, HD, HS]


# ------------------------------------------------------------------ data
def standardize(x):
    """Same preprocessing as every table: >2 features -> z-score each, >16 -> PCA to 16; then one global scale."""
    from sklearn.decomposition import PCA

    x = x[:, np.nanstd(x, 0) > 0]
    if x.shape[1] > 2:
        x = (x - x.mean(0)) / (x.std(0) + 1e-9)
        if x.shape[1] > DMAX:
            x = PCA(DMAX, random_state=0).fit_transform(x)
    return (x - x.mean(0)) / (x.std() + 1e-12)


def gmix(n, D, seed, k=6):
    r = np.random.default_rng(seed)
    w = np.maximum(r.dirichlet(np.ones(k) * 2), 0.05)
    w /= w.sum()
    C = r.normal(size=(k, D)) * 4.0
    As = [(np.eye(D) + 0.5 * r.normal(size=(D, D)) * r.uniform(0, 1)) * r.uniform(0.5, 1.5) for _ in range(k)]
    y = r.choice(k, n, p=w)
    x = np.zeros((n, D))
    for c in range(k):
        m = y == c
        x[m] = C[c] + r.normal(size=(m.sum(), D)) @ As[c].T
    return x, y


def shapes(n, seed):
    """Two moons, a ring with a blob in its middle, and 3% uniform background noise (label -1)."""
    r = np.random.default_rng(seed)
    nn = int(0.03 * n)
    parts = np.array_split(np.arange(n - nn), 4)
    xs, ys = [], []
    t = r.uniform(0, np.pi, len(parts[0]))
    xs.append(np.c_[np.cos(t), np.sin(t)] + r.normal(0, 0.08, (len(t), 2)))
    t = r.uniform(0, np.pi, len(parts[1]))
    xs.append(np.c_[1 - np.cos(t), 0.5 - np.sin(t)] + r.normal(0, 0.08, (len(t), 2)))
    t = r.uniform(0, 2 * np.pi, len(parts[2]))
    xs.append(np.c_[5 + 1.6 * np.cos(t), 1.6 * np.sin(t)] + r.normal(0, 0.08, (len(t), 2)))
    xs.append(np.array([5, 0]) + r.normal(0, 0.3, (len(parts[3]), 2)))
    for c, p in enumerate(parts):
        ys.append(np.full(len(p), c))
    lo, hi = np.concatenate(xs).min(0) - 0.5, np.concatenate(xs).max(0) + 0.5
    xs.append(r.uniform(lo, hi, (nn, 2)))
    ys.append(np.full(nn, -1))
    return np.concatenate(xs), np.concatenate(ys)


def items():
    """(name, family, loader) in a fixed order, smallest first. Loaders return the raw (x, y)."""
    out = []
    for f in ("sipu__worms_2", "sipu__worms_64", "sipu__birch1", "sipu__birch2", "mnist__digits70k", "mnist__fashion70k"):
        fam = {"sipu__worms_2": "worms", "sipu__worms_64": "worms", "sipu__birch1": "birch", "sipu__birch2": "birch"}.get(f, "mnist")
        out.append((f, fam, lambda f=f: load_file(os.path.join(GAG, f + ".data.gz"))[:2]))
    for m in json.load(open(os.path.join(T2, "manifest.json"))):
        if m["n"] >= 4000:
            fam = "elki snn" if "snn_" in m["name"] else re.sub(r"[-_]?\d+[nd]?$", "", m["name"].split("__", 1)[1])
            fam = re.sub(r"[-_]?\d+[nd]?$", "", fam)
            out.append((m["name"] + " (full)", fam, lambda p=os.path.join(T2, m["file"]): load_file(p)[:2]))
    for n in (10_000, 100_000, 1_000_000):
        out.append((f"gmix 2-D, n={n}", "gmix 2-D", lambda n=n: gmix(n, 2, 101)))
        out.append((f"gmix 8-D, n={n}", "gmix 8-D", lambda n=n: gmix(n, 8, 202)))
        out.append((f"shapes 2-D, n={n}", "shapes 2-D", lambda n=n: shapes(n, 303)))
    return out


# ------------------------------------------------------------------ methods
def hdb_child(x, mcs, q):
    try:
        t = time.time()
        try:
            import hdbscan

            lab = hdbscan.HDBSCAN(min_cluster_size=mcs, core_dist_n_jobs=NJOBS).fit_predict(x)
        except ImportError:
            from sklearn.cluster import HDBSCAN

            lab = HDBSCAN(min_cluster_size=mcs, n_jobs=NJOBS).fit_predict(x)
        q.put((lab.astype(np.int32), time.time() - t))  # timed inside the child: process start-up is not counted
    except Exception as e:  # a crash is not a time-out: report it
        q.put(f"error: {e!r}")


def hdbscan_timed(x, mcs):
    """-> (labels or None if past HDB_LIMIT, seconds)."""
    ctx = mp.get_context("spawn" if sys.platform == "darwin" else "fork")  # macOS: fork after torch/MPS is unsafe
    q = ctx.Queue()
    p = ctx.Process(target=hdb_child, args=(x, mcs, q))
    t = time.time()
    p.start()
    try:
        lab = q.get(timeout=HDB_LIMIT + 60)
    except Exception:
        lab = None
    sec = time.time() - t
    if isinstance(lab, str):
        raise RuntimeError("HDBSCAN " + lab)
    if lab is not None:
        lab, sec = lab
        if sec > HDB_LIMIT:
            lab = None
    p.join(5)
    if p.is_alive():
        p.kill()
        p.join()
    return lab, sec


class WinnerNN:
    def __init__(self):
        from run2 import WINNER, Ens

        self.ens = Ens(WINNER)

    def __call__(self, x, seed):
        from sklearn.neighbors import KNeighborsClassifier

        r = np.random.default_rng(seed)
        i = r.choice(len(x), min(400, len(x)), replace=False)
        xs = x[i]
        lab = self.ens.auto((xs - xs.mean(0)) / (xs.std() + 1e-12))
        keep = lab >= 0
        if keep.sum() == 0:
            return np.zeros(len(x), int)
        return KNeighborsClassifier(1, n_jobs=NJOBS).fit(xs[keep], lab[keep]).predict(x)


def run():
    from grid import GridClusterer, tokens

    grid_ck = os.environ.get("GRID_CKPT", "ckpt_grid.pt")
    g = GridClusterer(grid_ck)
    w = WinnerNN()
    try:
        import hdbscan  # noqa: F401
        impl = "hdbscan (McInnes et al.)"
    except ImportError:
        impl = "sklearn.cluster.HDBSCAN"
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:  # crash check on two small synthetic sets that are NOT in the test (other seeds and sizes)
        todo = [("smoke gmix", "s", lambda: gmix(5000, 3, 7)), ("smoke shapes", "s", lambda: shapes(5000, 8))]
    else:
        todo = items()
    out_path = os.path.join(HERE, "raw_scale_smoke.json" if smoke else "raw_scale.json")
    out = {"_meta": {"grid_ckpt": grid_ck, "hdbscan_impl": impl, "hdb_limit_s": HDB_LIMIT, "cpus": os.cpu_count(), "njobs": NJOBS,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "none")}}
    if not smoke and os.path.exists(out_path):  # resume after a crash: keep finished items
        old = json.load(open(out_path))
        out.update({k: v for k, v in old.items() if k != "_meta"})
    x0 = standardize(gmix(2000, 2, 1)[0])  # warm up the GPU so the first timed call is fair
    g.auto(x0), w(x0, 0)
    t0 = time.time()
    for name, fam, loader in todo:
        if name in out:
            continue
        x, y = loader()
        ok = np.isfinite(x).all(1)
        x, y = standardize(x[ok].astype(float)), y[ok]
        rec = {"family": fam, "n": int(len(x)), "D": int(x.shape[1]), "K": int(len(set(y[y >= 0].tolist())))}
        t = time.time()
        T = len(tokens((x - x.mean(0)) / (x.std() + 1e-9), 32, g.max_cells)[1])
        rec["grid cubes"] = int(T)
        rec[G] = ari(y, g.auto(x)) if T <= g.max_cells else None  # cannot run: too many cubes (DEVIATIONS.md 3)
        rec["sec " + G] = time.time() - t
        t = time.time()
        rec[W] = ari(y, w(x, sum(map(ord, name))))
        rec["sec " + W] = time.time() - t
        for key, mcs in ((HD, 10), (HS, max(10, len(x) // 1000))):
            lab, sec = hdbscan_timed(x, mcs)
            rec[key] = None if lab is None else ari(y, lab)
            rec["sec " + key] = sec
        out[name] = rec
        json.dump(out, open(out_path, "w"), indent=1)  # after every item, so a crash keeps what is done
        f = lambda v: "DNF " if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{time.time() - t0:7.0f}s {name:<40} n {len(x):8d}  grid {f(rec[G])} ({rec['sec ' + G]:.1f}s)  win {f(rec[W])} ({rec['sec ' + W]:.1f}s)"
              f"  hdb {f(rec[HD])} ({rec['sec ' + HD]:.0f}s)  hdbS {f(rec[HS])} ({rec['sec ' + HS]:.0f}s)", flush=True)
    print("saved", out_path)


# ------------------------------------------------------------------ analysis
def boot_ci(d, B=4000, seed=0):  # same as zoom/paired.py
    r = np.random.default_rng(seed)
    m = [r.choice(d, len(d)).mean() for _ in range(B)]
    return float(np.mean(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def verdict(lo, hi):
    if lo > 0:
        return "**better**"
    if lo > -0.05:
        return "not worse (within 0.05)"
    return "worse" if hi < 0 else "inconclusive"


def compare(raw, names, a, b):
    ns = [n for n in names if raw[n][a] is not None and raw[n][b] is not None]
    fams = sorted({raw[n]["family"] for n in ns})
    d = np.array([np.mean([raw[n][a] - raw[n][b] for n in ns if raw[n]["family"] == f]) for f in fams])
    m, lo, hi = boot_ci(d)
    return {"a": a, "b": b, "diff": m, "ci": [lo, hi], "verdict": verdict(lo, hi), "items": len(ns), "families": len(fams),
            "dnf_dropped": len(names) - len(ns)}


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw_scale.json")))
    meta = raw.pop("_meta")
    names = list(raw)
    L = ["# Size test: results", "", "Plan fixed in final3/PREREGISTRATION.md before any run. ARI on non-noise points, full datasets.",
         f"Run: {meta}", ""]
    hyp = [("S1", G, HD), ("S2", G, HS), ("S3", W, HD), ("S4", W, HS), ("S5", G, W)]
    res = {}
    L += ["## Pre-registered comparisons (family-weighted, paired bootstrap over families)", "",
          "| | Comparison | Difference [95% CI] | Verdict | items (DNF dropped) | families |", "|---|---|---:|---|---:|---:|"]
    for hid, a, b in hyp:
        r = compare(raw, names, a, b)
        res[hid] = r
        L.append(f"| {hid} | {a} minus {b} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['verdict']} | {r['items']} ({r['dnf_dropped']}) | {r['families']} |")
    fails = [n for n in names if raw[n][G] is None]
    if fails:  # DEVIATIONS.md 3: the same comparisons with the grid model's cannot-run items scored as ARI 0
        L += ["", f"Grid model could not run on {len(fails)} items (too many occupied cubes even at 2 slices per axis): "
              + ", ".join(f"{n} ({raw[n]['grid cubes']:,} cubes)" for n in fails), "",
              "Same comparisons with those items scored as ARI 0 for the grid model:", "", "| | Difference [95% CI] | Verdict |", "|---|---:|---|"]
        raw0 = {n: dict(r, **{G: 0.0 if r[G] is None else r[G]}) for n, r in raw.items()}
        for hid, a, b in hyp:
            if G in (a, b):
                r = compare(raw0, names, a, b)
                res[hid + " (fails = 0)"] = r
                L.append(f"| {hid} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['verdict']} |")
    L += ["", "## Mean ARI (family-weighted, items where the method finished)", "", "| Method | mean ARI | DNF |", "|---|---:|---:|"]
    for k in METHODS:
        ns = [n for n in names if raw[n][k] is not None]
        fams = sorted({raw[n]["family"] for n in ns})
        v = np.mean([np.mean([raw[n][k] for n in ns if raw[n]["family"] == f]) for f in fams])
        L.append(f"| {k} | {v:.3f} | {len(names) - len(ns)} |")
    L += ["", "## Speed: seconds per dataset", "", "| n | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for lo, hi in ((0, 20_000), (20_000, 200_000), (200_000, 10**9)):
        ns = [n for n in names if lo <= raw[n]["n"] < hi]
        if ns:
            L.append(f"| {lo:,}-{min(hi, 10**6):,} ({len(ns)} sets) | " + " | ".join(f"{np.median([raw[n]['sec ' + k] for n in ns]):.1f}" for k in METHODS) + " |")
    L += ["", "## Every dataset", "", "| Dataset | n | D | K | " + " | ".join(METHODS) + " |", "|---|---:|---:|---:|" + "---:|" * len(METHODS)]
    f = lambda v: "DNF" if v is None else f"{v:.3f}"  # noqa: E731
    for n in names:
        r = raw[n]
        L.append(f"| {n} | {r['n']:,} | {r['D']} | {r['K']} | " + " | ".join(f"{f(r[k])} ({r['sec ' + k]:.1f}s)" for k in METHODS) + " |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()

"""Picker v4 (picker4/PLAN.md): 11 options, more practice data, the same hard pick (argmax, no mixing).
Reuses the frozen v2 code (picker/pick.py) for the five old options, the samples and the problem builders.

    python pick4.py smoke     # one problem of every kind, time per option, estimated full cost
    python pick4.py gen       # all practice problems -> results/practice4.npz (saved every batch; MINUTES budget)
    python pick4.py train     # versions A / B / C, leave-family-out CV, gate, adoption -> results/cv4.md, picker_v4.joblib
"""

import json
import os
import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker"))
sys.path.insert(0, os.path.join(ROOT, "proto"))
import pick  # noqa: E402  (frozen v2 code)

RES = os.path.join(HERE, "results")
OLD = pick.METHODS                                     # GMM, SPHERE, HDBSCAN, SHAPES, GRAPH
NEW = ["KMEANS", "WARD", "SPECTRAL", "LEIDEN", "UMAP-HDBSCAN", "UMAP-GMM"]
OPTIONS = OLD + NEW
KMAX, CAPSEC, KNN = 20, 60, 15
NB = 12                                               # stored clues per option (agreement is added at assembly)
SYN_NEW = 1400                                        # fresh shapes, seeds 30000+ (pick.materialize adds 20000)
EMB = {"image": ["clipL", "clipB", "dino"], "text": ["mpnet", "minilm", "e5"], "table": ["table"]}
STANDARD = {"clipL", "mpnet", "table"}                # the embedding tests use; only these count as whole real sets
# test 8's sets (spent after test 8): each its own family except the three aerial-scene sets (final8/CANDIDATES.md)
FAM8 = {"whu_rs19": "aerial", "rsscn7": "aerial", "siri_whu": "aerial"}


# ---------------------------------------------------------------- the six new options (settings fixed in PLAN.md 3)

class _Late(Exception):
    pass


def _alarm(*_):
    raise _Late()


def capped(fn, xs, *a):
    """Run one option; a crash or more than CAPSEC seconds gives one group (PLAN.md 3)."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CAPSEC)
    try:
        lab = np.asarray(fn(xs, *a))
        ok = True
    except Exception:  # noqa: BLE001  (_Late included)
        lab, ok = np.zeros(len(xs), int), False
    finally:
        signal.alarm(0)
    return lab, ok


def _ks(n):
    return range(2, min(KMAX, n - 1) + 1)


def _sil(xs, lab):
    from sklearn.metrics import silhouette_score

    return silhouette_score(xs, lab) if 1 < len(set(lab.tolist())) < len(xs) else -1.0


def kmeans(xs, k=None):
    from sklearn.cluster import KMeans

    fit = lambda kk: KMeans(kk, n_init=4, random_state=0).fit_predict(xs)  # noqa: E731
    if k is not None:
        return fit(k)
    return max((fit(kk) for kk in _ks(len(xs))), key=lambda lb: _sil(xs, lb))


def ward(xs, k=None):
    from scipy.cluster.hierarchy import fcluster, linkage

    Z = linkage(xs, "ward")
    cut = lambda kk: fcluster(Z, kk, "maxclust") - 1  # noqa: E731
    if k is not None:
        return cut(k)
    return max((cut(kk) for kk in _ks(len(xs))), key=lambda lb: _sil(xs, lb))


def knn_graph(xs):
    from sklearn.neighbors import NearestNeighbors

    nb = NearestNeighbors(n_neighbors=min(KNN + 1, len(xs))).fit(xs).kneighbors(xs, return_distance=False)[:, 1:]
    W = np.zeros((len(xs), len(xs)))
    W[np.repeat(np.arange(len(xs)), nb.shape[1]), nb.ravel()] = 1.0
    return np.maximum(W, W.T)


def spectral(xs, k=None):
    """Ng-Jordan-Weiss on the symmetric 15-NN graph; k by the largest eigengap of the normalised Laplacian."""
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans

    W = knn_graph(xs)
    d = 1 / np.sqrt(W.sum(1) + 1e-12)
    L = np.eye(len(W)) - d[:, None] * W * d[None, :]
    ev, vec = eigh(L, subset_by_index=[0, min(KMAX + 1, len(W) - 1)])
    if k is None:
        gaps = np.diff(ev)                          # gaps[i] = ev[i+1] - ev[i]; k groups <-> gap after the k-th value
        ks = np.array(list(_ks(len(xs))))
        k = int(ks[np.argmax(gaps[ks - 1])])
    U = vec[:, :k]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    return KMeans(k, n_init=4, random_state=0).fit_predict(U)


def leiden(xs):
    import igraph as ig
    import leidenalg

    W = np.triu(knn_graph(xs), 1)
    g = ig.Graph(n=len(xs), edges=list(zip(*[a.tolist() for a in np.nonzero(W)])))
    return np.array(leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, seed=0).membership)


def umap5(xs):
    import umap

    return umap.UMAP(n_neighbors=15, n_components=5, min_dist=0.0, random_state=0).fit_transform(xs)


def warm():
    """Pool initializer: compile UMAP's numba code once per worker, outside the 60 s cap (a first call can take ~20 s)."""
    umap5(np.random.default_rng(0).normal(size=(300, 8)))


def _gmm_labels(z):
    return pick._gmm(z)[0]


def nk(lab):
    return len(set(np.asarray(lab).tolist()))


def new_options(xs):
    """The six new options on the sample and on its 3 resamples (stability). k-chosen options keep their k on the
    resamples, as v2 did for GMM. Returns (full, subs, ok, seconds per option)."""
    rs = pick.resamples(len(xs))
    full, subs, ok, sec = {}, [{} for _ in rs], {}, {}
    for name, fn in (("KMEANS", kmeans), ("WARD", ward), ("SPECTRAL", spectral)):
        t = time.time()
        full[name], ok[name] = capped(fn, xs)
        for s, i in zip(subs, rs):
            s[name] = capped(fn, xs[i], max(2, nk(full[name])))[0] if ok[name] else np.zeros(len(i), int)
        sec[name] = time.time() - t
    t = time.time()
    full["LEIDEN"], ok["LEIDEN"] = capped(leiden, xs)
    for s, i in zip(subs, rs):
        s["LEIDEN"] = capped(leiden, xs[i])[0]
    sec["LEIDEN"] = time.time() - t
    t = time.time()
    zs = [capped(umap5, xs)] + [capped(umap5, xs[i]) for i in rs]
    ok["UMAP-HDBSCAN"] = ok["UMAP-GMM"] = zs[0][1]
    for name, fn in (("UMAP-HDBSCAN", pick.hdbscan), ("UMAP-GMM", _gmm_labels)):
        run = lambda z, good: capped(fn, z)[0] if good else np.zeros(len(z), int)  # noqa: E731
        full[name] = run(*zs[0])
        for s, (z, good) in zip(subs, zs[1:]):
            s[name] = run(z, good)
    sec["UMAP-HDBSCAN"] = sec["UMAP-GMM"] = (time.time() - t) / 2
    return full, subs, ok, sec


def cpu_job(xs):
    t = time.time()
    f0, s0, fg, fs = pick.cpu_methods(xs)
    t_old = time.time() - t
    f1, s1, ok, sec = new_options(xs)
    return {**f0, **f1}, [{**a, **b} for a, b in zip(s0, s1)], list(fg) + list(fs), ok, sec | {"GMM+SPHERE+HDBSCAN": t_old}


# ---------------------------------------------------------------- clues (no labels): stored per option, assembled later

def blocks(xs, full, subs, extra, n_all):
    """-> D (data clues), B (options x NB), PA (options x options agreement). Never receives y."""
    from sklearn.metrics import adjusted_rand_score as AR
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
    from sklearn.neighbors import NearestNeighbors

    D = [xs.shape[1], np.log(n_all), np.log(len(xs))]
    sv = np.linalg.svd(xs - xs.mean(0), compute_uv=False) ** 2
    D += list((sv / sv.sum())[:3]) + [0.0] * (3 - min(3, len(sv))) + list(extra)
    nb = NearestNeighbors(n_neighbors=min(11, len(xs))).fit(xs).kneighbors(xs, return_distance=False)[:, 1:]
    rs = pick.resamples(len(xs))
    B = []
    for m in OPTIONS:
        lab = np.asarray(full[m])
        keep = lab >= 0
        ks, cnt = np.unique(lab[keep], return_counts=True)
        sil = ch = db = 0.0
        if 2 <= len(ks) < keep.sum():
            try:
                sil = float(_sil(xs[keep], lab[keep]))
                ch = float(np.log1p(calinski_harabasz_score(xs[keep], lab[keep])))
                db = float(davies_bouldin_score(xs[keep], lab[keep]))
            except Exception:  # noqa: BLE001
                pass
        st = [AR(lab[i], s[m]) for i, s in zip(rs, subs)]
        same = ((lab[nb] == lab[:, None]) & keep[:, None]).mean(1)
        p = cnt / cnt.sum() if len(cnt) else np.array([1.0])
        even = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
        B.append([np.log(max(len(ks), 1)), (cnt.max() if len(cnt) else len(lab)) / len(lab), 1 - keep.mean(), sil,
                  st[0], same[keep].mean() if keep.any() else 0.0, np.mean(st), np.min(st), np.std(st), ch, db, even])
    PA = np.eye(len(OPTIONS))
    for i in range(len(OPTIONS)):
        for j in range(i + 1, len(OPTIONS)):
            PA[i, j] = PA[j, i] = AR(full[OPTIONS[i]], full[OPTIONS[j]])
    return np.array(D, float), np.array(B, float), PA


def assemble(D, B, PA, opts):
    """Feature rows for a subset of options (indices into OPTIONS): data clues, each option's clues + its mean agreement
    with the other chosen options, every clue minus the best chosen option's, and the pairwise agreements.
    D: (n, d), B: (n, 11, NB), PA: (n, 11, 11)."""
    o = np.asarray(opts)
    Bs, P = B[:, o], PA[:, o][:, :, o]
    agree = (P.sum(2) - 1) / (len(o) - 1)
    C = np.concatenate([Bs, agree[:, :, None]], 2)
    iu = np.triu_indices(len(o), 1)
    return np.concatenate([D, C.reshape(len(D), -1), (C - C.max(1, keepdims=True)).reshape(len(D), -1), P[:, iu[0], iu[1]]], 1)


def clues_and_scores(a):
    from hybrid import ari, spread

    x, y, xs, full, subs, extra, n_all = a
    D, B, PA = blocks(xs, full, subs, extra, n_all)
    return D, B, PA, [ari(y, spread(x, xs, full[m])) for m in OPTIONS]


# ---------------------------------------------------------------- practice problems

def specs():
    """v2's problems (minus nothing), test 8's sets (spent), the new practice half in 3 embeddings, fresh shapes."""
    out = [s | {"emb": "v2"} for s in pick.specs()]
    for m in json.load(open(os.path.join(ROOT, "final8", "data", "manifest.json"))):
        if m["kind"].startswith("synth"):
            continue
        fam = "real:" + FAM8.get(m["name"], m["name"])
        out += [dict(kind="real-whole", src=m["name"], fam=fam, test="final8", seed=s, emb="t8") for s in (0, 1, 2)]
        nsub = 24 if m["K"] >= 4 else 6
        out += [dict(kind="real-subset", src=m["name"], fam=fam, test="final8", seed=j, sub=j, emb="t8") for j in range(nsub)]
    for i, m in enumerate(json.load(open(os.path.join(ROOT, "final8", "data", "manifest_synth.json")))):
        out.append(dict(kind="synthetic8", src=m["name"], fam="syn8:" + m["name"], seed=0, emb="t8"))
    man = os.path.join(HERE, "practice", "manifest.json")
    for m in (json.load(open(man)) if os.path.exists(man) else []):   # written by prep4.py
        fam = "new:" + m["family"]
        std = m["emb"] in STANDARD
        where = os.path.join("picker4", "practice", m["emb"])
        if std and m["K"] <= pick.MAXK:
            out += [dict(kind="real-whole", src=m["name"], fam=fam, test=where, seed=s, emb=m["emb"]) for s in (0, 1, 2)]
        elif m["K"] <= pick.MAXK:
            out += [dict(kind="alt-whole", src=m["name"], fam=fam, test=where, seed=0, emb=m["emb"])]
        nsub = 24 if m["K"] >= 4 else 6
        k2 = "real-subset" if std else "alt-subset"
        out += [dict(kind=k2, src=m["name"], fam=fam, test=where, seed=j, sub=j, emb=m["emb"]) for j in range(nsub)]
    out += [dict(kind="synthetic", src=f"syn{30000 + i}", fam=f"syn4:{i}", seed=0, i=10000 + i, emb="syn") for i in range(SYN_NEW)]
    order = np.random.default_rng(0).permutation(len(out))
    return [out[i] for i in order]


def materialize(s):
    if s["kind"] in ("alt-whole", "alt-subset"):
        x, y = pick._real(s["test"], s["src"])
        if s["kind"] == "alt-whole":
            return x, y
        import zlib

        return pick._subset(x, y, np.random.default_rng([zlib.crc32(s["src"].encode()), s["sub"], 0]), "feature")
    if s["kind"] == "synthetic8":
        z = np.load(os.path.join(ROOT, "final8", "data", s["src"] + ".npz"))
        return z["X"].astype(float), pick.as_int(z["y"])
    return pick.materialize(s)


def ncpu():
    """CPUs this container may really use (box 1 showed 128 cores but had a 16-core quota)."""
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(2, int(int(q) / int(per)))
    except Exception:  # noqa: BLE001
        pass
    return os.cpu_count() or 4


def versions():
    import importlib.metadata as md

    v = {}
    for p in ("numpy", "scipy", "scikit-learn", "umap-learn", "leidenalg", "igraph", "torch", "numba"):
        try:
            v[p] = md.version(p)
        except Exception:  # noqa: BLE001
            v[p] = "missing"
    return v


def gen(smoke=False):
    os.makedirs(RES, exist_ok=True)
    print("versions", json.dumps(versions()), flush=True)
    sp = specs()
    if smoke:
        seen, keep = set(), []
        for s in sp:
            key = (s["kind"], s["emb"])
            if key not in seen:
                seen.add(key), keep.append(s)
        sp = keep[:16]
    else:
        json.dump(sorted({s["src"] for s in sp}), open(os.path.join(RES, "practice4_sources.json"), "w"), indent=0)
    budget = float(os.environ.get("MINUTES", "120")) * 60
    workers = max(2, ncpu() - 2)
    print(f"workers {workers} (cpu quota {ncpu()}, nominal {os.cpu_count()})", flush=True)
    pool = Pool(workers, initializer=warm)   # workers start before CUDA (v2 pre-mortem 9)
    gpu = pick.GPU()
    D, B, PA, S, META, SEC = [], [], [], [], [], []
    t0 = time.time()
    BS = len(sp) if smoke else 96
    for b in range(0, len(sp), BS):
        batch = []
        for s in sp[b:b + BS]:
            try:
                got = materialize(s)
            except ModuleNotFoundError:   # one-group shapes need clusterability/prior2.py: out of scope (2-20 groups)
                continue
            except Exception as e:  # noqa: BLE001
                print("skip", s["src"], repr(e)[:120], flush=True)
                continue
            if got is None or len(got[0]) < 40 or len(np.unique(got[1][got[1] >= 0])) < 2:
                continue
            x, y = got
            pm = np.random.default_rng([s["seed"], len(x)]).permutation(len(x))
            batch.append((s, x, y, x[pm[:min(pick.NS, len(x))]]))
        if not batch:
            continue
        tb = time.time()
        cpu = pool.map_async(cpu_job, [xs for *_, xs in batch], chunksize=1)
        g = [gpu.run(xs) for *_, xs in batch]
        dec = pool.map(pick.decode_job, [j for jobs, _ in g for j in jobs], chunksize=1)
        c = cpu.get()
        args = []
        for i, ((s, x, y, xs), (_, st), (cf, cs, fgs, ok, sec)) in enumerate(zip(batch, g, c)):
            d8 = dec[8 * i:8 * i + 8]
            full = {**cf, "SHAPES": d8[0], "GRAPH": d8[4]}
            subs = [{**c_r, "SHAPES": d8[1 + r], "GRAPH": d8[5 + r]} for r, c_r in enumerate(cs)]
            args.append((x, y, xs, full, subs, fgs + list(st), len(x)))
            SEC.append(sec | {"fails": [k for k, v in ok.items() if not v]})
        for (s, *_), (d, bb, pa, sc) in zip(batch, pool.map(clues_and_scores, args, chunksize=1)):
            D.append(d), B.append(bb), PA.append(pa), S.append(sc)
            META.append({k: s.get(k) for k in ("kind", "src", "fam", "seed", "emb")} | {"sub": s.get("sub", s.get("i", -1))})
        el = time.time() - t0
        Sa = np.array(S)
        print(f"{el:6.0f}s {len(S):5d}/{len(sp)} problems (batch {time.time() - tb:5.1f}s) | mean ARI "
              + " ".join(f"{m} {v:.3f}" for m, v in zip(OPTIONS, Sa.mean(0))) + f" | perfect {Sa.max(1).mean():.3f}", flush=True)
        np.savez(os.path.join(RES, "practice4_smoke.npz" if smoke else "practice4.npz"), D=np.array(D), B=np.array(B),
                 PA=np.array(PA), S=Sa, META=np.array([json.dumps(m) for m in META]), SEC=np.array([json.dumps(s) for s in SEC]))
        if el > budget:
            print(f"time budget reached after {len(S)} problems; stopping (saved)", flush=True)
            break
    pool.close()
    if smoke:
        el = time.time() - t0
        print(f"SMOKE OK: {len(S)} problems in {el:.0f}s", flush=True)
        for m, sec, sc in zip(META, SEC, S):
            print(m["kind"], m["emb"], m["src"], "| s:", " ".join(f"{k} {v:.1f}" for k, v in sec.items() if k != "fails"),
                  "| fails", sec["fails"], "| ARI", " ".join(f"{v:.2f}" for v in sc), flush=True)
        n_full = len(specs())
        cpu_s = np.mean([sum(v for k, v in sec.items() if k != "fails" and k != "UMAP-GMM") for sec in SEC]) * 1.25  # + clues, decode
        print(f"full run: {n_full} problems x ~{cpu_s:.0f} CPU-s each / {workers} workers = about "
              f"{n_full * cpu_s / workers / 3600:.1f} h on this box ({ncpu()} usable cores)", flush=True)


# ---------------------------------------------------------------- versions A / B / C, CV, gate, adoption (PLAN.md 5)

def boot(d, seed=0):
    rb = np.random.default_rng(seed)
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _model():
    return pick._model()


def fit_predict(F, S, tr, te):
    rel = S[tr] - S[tr].mean(1, keepdims=True)
    return np.stack([_model().fit(F[tr], rel[:, j]).predict(F[te]) for j in range(S.shape[1])], 1)


def train():
    import joblib
    from sklearn.model_selection import GroupKFold

    d = np.load(os.path.join(RES, "practice4.npz"))
    D, B, PA, S = d["D"], d["B"], d["PA"], d["S"]
    META = [json.loads(m) for m in d["META"]]
    kind = np.array([m["kind"] for m in META])
    fam = np.array([m["fam"] for m in META])
    src = np.array([m["src"] for m in META])
    old = np.array([m["emb"] == "v2" for m in META])
    five = [OPTIONS.index(o) for o in OLD]
    allo = list(range(len(OPTIONS)))
    V = {"A (v2 recipe)": (five, old), "B (5 options, v4 data)": (five, np.ones(len(S), bool)),
         "C (11 options, v4 data)": (allo, np.ones(len(S), bool))}
    folds = list(GroupKFold(5).split(D, S, fam))
    wr = kind == "real-whole"
    names = sorted(set(src[wr]))
    syn = np.isin(kind, ["synthetic", "synthetic8"])
    gi = OPTIONS.index("GMM")
    gmm = np.array([S[wr & (src == n), gi].mean() for n in names])
    per, got_all, picks = {}, {}, {}
    for v, (opts, use) in V.items():
        F = assemble(D, B, PA, opts)
        pk = np.zeros(len(S), int)
        for tr, te in folds:
            tr = tr[use[tr]]
            pk[te] = np.array(opts)[fit_predict(F, S[:, opts], tr, te).argmax(1)]
        picks[v] = pk
        got_all[v] = S[np.arange(len(S)), pk]
        per[v] = np.array([got_all[v][wr & (src == n)].mean() for n in names])
    L = ["# Picker v4: versions A / B / C, leave-family-out CV (plan, gate, adoption rule: picker4/PLAN.md)", "",
         f"{len(S)} practice problems, {len(set(fam))} families; whole real sets scored: {len(names)} (one vote each).", "",
         "| Version | whole real | vs GMM [95% CI] | vs A [95% CI] | worst loss to GMM | shapes | gate |", "|---|---:|---:|---:|---:|---:|---|"]
    out = {}
    for v in V:
        m, lo, hi = boot(per[v] - gmm)
        ma, loa, hia = boot(per[v] - per["A (v2 recipe)"])
        sy = got_all[v][syn].mean()
        ok = bool(lo > 0 and sy >= S[syn, gi].mean())
        out[v] = {"real": float(per[v].mean()), "vs_gmm": [m, lo, hi], "vs_A": [ma, loa, hia], "syn": float(sy), "gate": ok}
        L.append(f"| {v} | {per[v].mean():.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {ma:+.3f} [{loa:+.3f}, {hia:+.3f}] | "
                 f"{(per[v] - gmm).min():+.3f} | {sy:.3f} | {'PASS' if ok else 'fail'} |")
    cand = max(["B (5 options, v4 data)", "C (11 options, v4 data)"], key=lambda v: out[v]["real"])
    use = cand if out[cand]["gate"] and out[cand]["real"] > out["A (v2 recipe)"]["real"] else "v2 (keep)"
    L += ["", f"GMM + BIC alone on whole real sets: {gmm.mean():.3f}; perfect pick among 5: "
          f"{np.mean([S[wr & (src == n)][:, five].max(1).mean() for n in names]):.3f}, among 11: "
          f"{np.mean([S[wr & (src == n)].max(1).mean() for n in names]):.3f}.", "",
          f"**Adoption rule (fixed before the run): the better of B and C if it passes the gate and beats A: {use}.**", "",
          "## Every option alone and the picks (held out)", "", "| Problems | n | " + " | ".join(OPTIONS) + " | C | perfect |",
          "|---|---:|" + "---:|" * (len(OPTIONS) + 2)]
    for k in sorted(set(kind)):
        kk = kind == k
        L.append(f"| {k} | {kk.sum()} | " + " | ".join(f"{S[kk, j].mean():.3f}" for j in range(len(OPTIONS)))
                 + f" | {got_all['C (11 options, v4 data)'][kk].mean():.3f} | {S[kk].max(1).mean():.3f} |")
    L += ["", "How often C picks each option: " + ", ".join(f"{o} {np.mean(picks['C (11 options, v4 data)'] == j):.0%}" for j, o in enumerate(OPTIONS))]
    # learning curve (descriptive only, never chooses): train on a fraction of the training families
    L += ["", "## Learning curve (descriptive; PLAN.md 7.9)", "", "| Families used | B | C |", "|---:|---:|---:|"]
    rng = np.random.default_rng(0)
    for frac in (0.25, 0.5):
        row = []
        for v in ("B (5 options, v4 data)", "C (11 options, v4 data)"):
            opts = V[v][0]
            F = assemble(D, B, PA, opts)
            pk = np.zeros(len(S), int)
            for tr, te in folds:
                fams = np.unique(fam[tr])
                keepf = set(rng.choice(fams, int(len(fams) * frac), replace=False).tolist())
                tr = tr[np.isin(fam[tr], list(keepf))]
                pk[te] = np.array(opts)[fit_predict(F, S[:, opts], tr, te).argmax(1)]
            g = S[np.arange(len(S)), pk]
            row.append(np.mean([g[wr & (src == n)].mean() for n in names]))
        L.append(f"| {frac:.0%} | {row[0]:.3f} | {row[1]:.3f} |")
    L.append(f"| 100% | {out['B (5 options, v4 data)']['real']:.3f} | {out['C (11 options, v4 data)']['real']:.3f} |")
    L += ["", "## Whole real sets (held out)", "", "| Set | A | B | C | GMM | best option | C picks |", "|---|---:|---:|---:|---:|---:|---|"]
    for i, n in enumerate(names):
        ms = S[wr & (src == n)].mean(0)
        L.append(f"| {n} | {per['A (v2 recipe)'][i]:.3f} | {per['B (5 options, v4 data)'][i]:.3f} | {per['C (11 options, v4 data)'][i]:.3f} | "
                 f"{gmm[i]:.3f} | {ms.max():.3f} ({OPTIONS[int(ms.argmax())]}) | "
                 + " ".join(OPTIONS[p] for p in picks["C (11 options, v4 data)"][wr & (src == n)]) + " |")
    open(os.path.join(RES, "cv4.md"), "w").write("\n".join(L) + "\n")
    json.dump(out | {"use": use}, open(os.path.join(RES, "cv4.json"), "w"), indent=1)
    if use != "v2 (keep)":
        opts = V[use][0]
        F = assemble(D, B, PA, opts)
        rel = S[:, opts] - S[:, opts].mean(1, keepdims=True)
        joblib.dump({"options": [OPTIONS[j] for j in opts], "version": use, "models": [_model().fit(F, rel[:, j]) for j in range(len(opts))]},
                    os.path.join(RES, "picker_v4.joblib"))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"smoke": lambda: gen(True), "gen": gen, "train": train}[sys.argv[1]]()

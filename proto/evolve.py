"""Asher's evolving clustering pipeline (Dec 20): breed pipelines built from our trained models; the fittest survive,
the worst die, survivors mutate and cross. Version 1 evolves HOW the models are used (no training per candidate).

Genome: trust weight per model in the pool, sample size (400 / 800), test-time views (1 / 8), the "same group" cut
(average linkage stops merging when the average probability drops below it; 0.5 in every earlier table), noise cut, and
how labels spread to the other points (nearest sampled point, or a vote of the 5 nearest).
Fitness: dev score (mean of the 2-D and higher-D averages, ARI on all points) on dev HALF A, minus 0.01 x log2(cost),
cost = forward passes relative to one model, one view, 400 points. The champion is then scored on dev HALF B, which
evolution never sees. Half A / B: dev datasets split by family (source/name prefix), fixed seed.

    python evolve.py cache       # every model's pair probabilities on every dev sample (GPU, once)
    python evolve.py run         # evolution on half A (CPU), champion checked on half B
"""

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "results", "evolve_cache")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# pool: label -> (checkpoint, kind). "conv" = s1-style point model; "views" = needs all points (views / graphs models)
POOL = {"s1": ("ckpt_conv_s1.pt", "conv"), "big": ("ckpt_big.pt", "conv"), "gauss": ("ckpt_gauss.pt", "conv"),
        "ab_control": ("ckpt_ab_control.pt", "conv"), "ens1": ("ckpt_ens1.pt", "conv"), "ens2": ("ckpt_ens2.pt", "conv"),
        "ens3": ("ckpt_ens3.pt", "conv"), "big_control_8h": ("ckpt_vbig_control.pt", "conv"),
        "views_8h": ("ckpt_vbig.pt", "views"), "graphs_4h": ("ckpt_graphs.pt", "views")}
SIZES, TTAS, SEEDS = (400, 800), (1, 8), (0, 1)


def family(name):
    return name.split("/")[0] + "/" + name.split("/")[1].split(" ")[0].rstrip("0123456789_-")


def halves(names):
    fams = sorted({family(n) for n in names})
    r = np.random.default_rng(2026)
    a = set(r.permutation(fams)[: len(fams) // 2].tolist())
    return [n for n in names if family(n) in a], [n for n in names if family(n) not in a]


# ------------------------------------------------------------------ cache (GPU)
def cache():
    from eval_grid import full_sets
    from eval_views_model import load_views
    from hd import DMAX
    from train_convention import load_conv

    os.makedirs(CACHE, exist_ok=True)
    pool = {}
    for lab, (ck, kind) in POOL.items():
        if os.path.exists(os.path.join(HERE, ck)):
            pool[lab] = (load_views(ck) if kind == "views" else load_conv(os.path.join(HERE, ck), DEV), kind)
    print("pool:", list(pool), flush=True)
    meta = {}
    for name, x, y, r in full_sets():
        pad = np.zeros((len(x), DMAX), np.float32)
        pad[:, :x.shape[1]] = x
        D = x.shape[1]
        entry = {"y": y.tolist(), "D": D, "samples": {}}
        for n in SIZES:
            for seed in SEEDS:
                pm = np.random.default_rng([seed, len(x), n]).permutation(len(x))
                i = pm[:min(n, len(x))]
                xa = torch.from_numpy(pad[pm[:min(len(x), 50000)]][None]).to(DEV)
                out = {}
                for lab, (m, kind) in pool.items():
                    for tta in TTAS:
                        rr = np.random.default_rng(1234)
                        P, N = 0.0, 0.0
                        for t in range(tta):
                            Q = np.eye(D) if t == 0 else np.linalg.qr(rr.normal(size=(D, D)))[0]
                            xs = x[i] @ Q
                            xs = (xs - xs.mean(0)) / (xs.std() + 1e-9)
                            xp = np.zeros((1, len(i), DMAX), np.float32)
                            xp[0, :, :D] = xs
                            t_xp = torch.from_numpy(xp).to(DEV)
                            f = torch.ones(t_xp.shape[:2], device=DEV)
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                                if kind == "views":
                                    xr = np.zeros_like(pad[pm[:min(len(x), 50000)]])
                                    xr[:, :D] = pad[pm[:min(len(x), 50000)], :D] @ Q
                                    lg, nl = m(t_xp, f, torch.from_numpy(xr[None]).to(DEV), torch.ones(1, len(xr), dtype=torch.bool, device=DEV))
                                else:
                                    lg, nl = m(t_xp, f)
                            P = P + torch.sigmoid(lg[0]).float().cpu().numpy()
                            N = N + torch.sigmoid(nl[0]).float().cpu().numpy()
                        out[f"{lab}|{tta}"] = ((P / tta).astype(np.float16), (N / tta).astype(np.float16))
                key = f"{n}_{seed}"
                np.savez_compressed(os.path.join(CACHE, f"{abs(hash(name)) % 10**10}_{key}.npz"), idx=i,
                                    **{k + "#P": v[0] for k, v in out.items()}, **{k + "#N": v[1] for k, v in out.items()})
                entry["samples"][key] = f"{abs(hash(name)) % 10**10}_{key}.npz"
        np.save(os.path.join(CACHE, f"{abs(hash(name)) % 10**10}_x.npy"), x.astype(np.float32))
        entry["x"] = f"{abs(hash(name)) % 10**10}_x.npy"
        meta[name] = entry
        print(f"cached {name}", flush=True)
    json.dump({"pool": list(pool), "datasets": meta}, open(os.path.join(CACHE, "meta.json"), "w"))


# ------------------------------------------------------------------ evolution (CPU)
def random_genome(r, pool):
    w = {m: float(r.random() < 0.3) * r.random() for m in pool}
    if not any(w.values()):
        w[pool[int(r.integers(len(pool)))]] = 1.0
    return {"w": w, "n": int(r.choice(SIZES)), "tta": int(r.choice(TTAS)), "cut": float(r.uniform(0.35, 0.65)),
            "noise": float(r.uniform(0.4, 0.8)), "spread": int(r.choice([1, 5]))}


def mutate(g, r, pool):
    g = json.loads(json.dumps(g))
    for _ in range(int(r.integers(1, 3))):
        k = r.choice(["w", "w", "n", "tta", "cut", "noise", "spread"])
        if k == "w":
            m = pool[int(r.integers(len(pool)))]
            g["w"][m] = float(max(0.0, g["w"][m] + r.normal(0, 0.4))) if r.random() < 0.7 else float(r.random() < 0.5)
            if not any(g["w"].values()):
                g["w"][m] = 1.0
        elif k == "n":
            g["n"] = int(r.choice(SIZES))
        elif k == "tta":
            g["tta"] = int(r.choice(TTAS))
        elif k == "cut":
            g["cut"] = float(np.clip(g["cut"] + r.normal(0, 0.05), 0.2, 0.8))
        elif k == "noise":
            g["noise"] = float(np.clip(g["noise"] + r.normal(0, 0.08), 0.2, 0.95))
        else:
            g["spread"] = 6 - g["spread"]
    return g


def cross(a, b, r, pool):
    c = {k: (a if r.random() < 0.5 else b)[k] for k in ("n", "tta", "cut", "noise", "spread")}
    c["w"] = {m: (a if r.random() < 0.5 else b)["w"][m] for m in pool}
    if not any(c["w"].values()):
        c["w"] = dict(a["w"])
    return c


def cost(g):
    return sum(v > 0 for v in g["w"].values()) * g["tta"] * (g["n"] / 400) ** 2


_META = None


def _score_one(args):
    """ARI on all points of one dataset sample for one genome."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import KNeighborsClassifier

    name, key, g = args
    e = _META["datasets"][name]
    z = np.load(os.path.join(CACHE, e["samples"][key]))
    x = np.load(os.path.join(CACHE, e["x"]))
    y = np.array(e["y"])
    tot = sum(g["w"].values())
    P = sum(w * z[f"{m}|{g['tta']}#P"].astype(np.float32) for m, w in g["w"].items() if w > 0) / tot
    N = sum(w * z[f"{m}|{g['tta']}#N"].astype(np.float32) for m, w in g["w"].items() if w > 0) / tot
    i = z["idx"]
    keep = np.where(N < g["noise"])[0]
    lab = np.full(len(i), -1)
    if len(keep) == 1:
        lab[keep] = 0
    elif len(keep) > 1:
        Dm = 1 - (P[np.ix_(keep, keep)] + P[np.ix_(keep, keep)].T) / 2
        np.fill_diagonal(Dm, 0)
        lab[keep] = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                            distance_threshold=1 - g["cut"]).fit_predict(Dm)
    k = lab >= 0
    full = KNeighborsClassifier(min(g["spread"], int(k.sum()))).fit(x[i][k], lab[k]).predict(x) if k.any() else np.zeros(len(x), int)
    m = y >= 0
    return name, float(adjusted_rand_score(y[m], full[m])) if m.any() else 0.0


def _init(meta):
    global _META
    _META = meta


def fitness(g, names, pool_proc):
    jobs = [(n, f"{g['n']}_{s}", g) for n in names for s in SEEDS]
    res = {}
    for name, a in pool_proc.map(_score_one, jobs, chunksize=4):
        res.setdefault(name, []).append(a)
    two = [np.mean(v) for n, v in res.items() if n.endswith("(2-D)")]
    hi = [np.mean(v) for n, v in res.items() if not n.endswith("(2-D)")]
    dev = (np.mean(two) + np.mean(hi)) / 2
    return dev - 0.01 * np.log2(max(cost(g), 1)), dev, {n: float(np.mean(v)) for n, v in res.items()}


def run(pop_size=24, gens=30):
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    pool = meta["pool"]
    A, B = halves(list(meta["datasets"]))
    print(f"pool {pool}\nhalf A: {len(A)} datasets, half B: {len(B)} datasets (B never used by evolution)", flush=True)
    r = np.random.default_rng(7)
    # seeds: the second test's winner (big + 6 s1-family, 8 views) and s1 alone, so evolution starts from known pipelines
    fam6 = ["s1", "gauss", "ab_control", "ens1", "ens2", "ens3"]
    known = [{"w": {m: (0.5 if m == "big" else (0.5 / 6 if m in fam6 else 0.0)) for m in pool}, "n": 400, "tta": 8, "cut": 0.5, "noise": 0.5, "spread": 1},
             {"w": {m: float(m == "s1") for m in pool}, "n": 400, "tta": 8, "cut": 0.5, "noise": 0.5, "spread": 1}]
    popn = known + [random_genome(r, pool) for _ in range(pop_size - len(known))]
    hist = []
    with Pool(20, initializer=_init, initargs=(meta,)) as pp:
        base = {name: fitness(g, A, pp)[1] for name, g in (("winner (second test)", known[0]), ("s1 + 8 views", known[1]))}
        print("half A reference: " + "  ".join(f"{k} {v:.3f}" for k, v in base.items()), flush=True)
        scored = [(fitness(g, A, pp), g) for g in popn]
        for gen in range(gens):
            scored.sort(key=lambda t: -t[0][0])
            best = scored[0]
            hist.append({"gen": gen, "fitness": best[0][0], "dev_A": best[0][1], "genome": best[1]})
            print(f"gen {gen:2d}  best fitness {best[0][0]:.4f}  dev A {best[0][1]:.3f}  cost {cost(best[1]):.0f}  "
                  f"n {best[1]['n']} tta {best[1]['tta']} cut {best[1]['cut']:.2f} noise {best[1]['noise']:.2f} spread {best[1]['spread']}  "
                  f"models {{{', '.join(f'{m}: {w:.2f}' for m, w in best[1]['w'].items() if w > 0)}}}", flush=True)
            survivors = [g for _, g in scored[: pop_size // 3]]                 # the best third survives, the rest dies
            kids = []
            while len(kids) < pop_size - len(survivors):
                a, b = survivors[int(r.integers(len(survivors)))], survivors[int(r.integers(len(survivors)))]
                kids.append(mutate(cross(a, b, r, pool) if r.random() < 0.5 else a, r, pool))
            scored = scored[: len(survivors)] + [(fitness(g, A, pp), g) for g in kids]
        scored.sort(key=lambda t: -t[0][0])
        champ = scored[0][1]
        fa, devA, _ = scored[0][0]
        _, devB, perB = fitness(champ, B, pp)
        refB = {name: fitness(g, B, pp)[1] for name, g in (("winner (second test)", known[0]), ("s1 + 8 views", known[1]))}
    L = ["# Asher's evolving clustering pipeline, version 1 (no training per candidate): DEV data", "",
         f"Population {pop_size}, {gens} generations; best third survives; mutation + crossover. Fitness = dev score on half A",
         "minus 0.01 x log2(cost). Half B (other families) never used by evolution.", "",
         "| Pipeline | dev half A (evolved on) | dev half B (held out) | cost |", "|---|---:|---:|---:|",
         f"| winner of the second test | {base['winner (second test)']:.3f} | {refB['winner (second test)']:.3f} | {cost(known[0]):.0f} |",
         f"| s1 + 8 views | {base['s1 + 8 views']:.3f} | {refB['s1 + 8 views']:.3f} | {cost(known[1]):.0f} |",
         f"| **evolved champion** | {devA:.3f} | {devB:.3f} | {cost(champ):.0f} |", "",
         "Champion genome: " + json.dumps({k: v for k, v in champ.items() if k != "w"}) + "  models: " +
         ", ".join(f"{m} {w:.2f}" for m, w in champ["w"].items() if w > 0)]
    open(os.path.join(HERE, "results", "evolve.md"), "w").write("\n".join(L) + "\n")
    json.dump({"history": hist, "champion": champ, "dev_A": devA, "dev_B": devB, "ref_A": base, "ref_B": refB, "per_dataset_B": perB},
              open(os.path.join(HERE, "results", "evolve.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    cache() if sys.argv[1] == "cache" else run()
    print(f"done in {(time.time() - t0) / 60:.1f} min")

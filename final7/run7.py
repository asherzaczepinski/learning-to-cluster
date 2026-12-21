"""Test 7 (PREREGISTRATION.md): Asher's five-experts model (ckpt_full_q1.pt, primary) vs GMM + BIC and vs its own
graph expert alone, on the frozen test-7 data; secondary: the other experts alone, the old model, HDBSCAN, TabClustPFN.

    python run7.py smoke     # 2 DEV datasets only (never test data)
    python run7.py run       # -> raw7.json
    python run7.py analyze   # -> RESULTS.md, results_tests.json
"""

import json
import os
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

os.environ.setdefault("NPTS", "800")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "final", "final2", "final4"):
    sys.path.insert(0, os.path.join(ROOT, sub))
SEEDS = (0, 1, 2)
CK = "ckpt_full_q1.pt"
OLD = "ckpt_vbig_control_q2.pt"
EXPERTS = ["shapes", "bells", "sphere", "neighbours", "graph"]   # proto/experts_full.py NAMES; 0 = shapes (inside the model)
METHODS = ["FULL", "GRAPH", "GMM + BIC", "OLD MODEL", "expert alone: bells", "expert alone: sphere",
           "expert alone: neighbours", "HDBSCAN", "TabClustPFN"]
MARGIN = 0.05


def datasets(smoke=False):
    if smoke:
        from eval_grid import full_sets

        return [(n, x.astype(np.float64), y, "dev") for n, x, y, r in full_sets() if n.startswith(("fcps/hepta", "uci/wine"))]
    man = json.load(open(os.path.join(HERE, "data", "manifest.json")))
    out = []
    for m in man:
        z = np.load(os.path.join(HERE, "data", m["name"] + ".npz"))
        out.append((m["name"], z["X"].astype(np.float64), z["y"], "synthetic" if m["kind"].startswith("synthetic") else "real"))
    return out


def run(smoke=False):
    import blur_picker as bp
    from experts_full import NAMES
    from hybrid import NS, ari, gmm_fit, spread
    from overlap_check import ExpertsRunner
    import run4

    assert NAMES == EXPERTS, NAMES
    data = datasets(smoke)
    samples = {}
    for name, x, y, grp in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            samples[f"{name}|{seed}"] = x[pm[:min(NS, len(x))]]
    fin, fout = os.path.join(HERE, "tab_in.npz"), os.path.join(HERE, "tab_out.npz")
    np.savez(fin, **samples)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "final4", "run4.py"), "tabclust", fin, fout], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    if r.returncode != 0:
        raise RuntimeError("TabClustPFN process failed")
    tout = np.load(fout)

    models = {"FULL": ExpertsRunner(CK, None), "GRAPH": ExpertsRunner(CK, EXPERTS.index("graph"))}
    for e in ("bells", "sphere", "neighbours"):
        models[f"expert alone: {e}"] = ExpertsRunner(CK, EXPERTS.index(e))
    bp.CKPT = OLD
    models["OLD MODEL"] = bp.S1()
    out = {}
    t0 = time.time()
    with Pool(22) as pool:
        for name, x, y, grp in data:
            keys = [f"{name}|{seed}" for seed in SEEDS]
            xss = [samples[k] for k in keys]
            gm = pool.map(gmm_fit, xss, chunksize=1)
            rec = {m: [] for m in METHODS}
            ks = {m: [] for m in METHODS}
            for k, xs, (lg, _) in zip(keys, xss, gm):
                labs = {"GMM + BIC": lg, "HDBSCAN": run4.hdbscan(xs)}
                for m, runner in models.items():
                    labs[m] = runner([xs])[0][0]
                for m, lab in labs.items():
                    rec[m].append(ari(y, spread(x, xs, lab)))
                    ks[m].append(len(set(np.asarray(lab)[np.asarray(lab) >= 0].tolist())) or 1)
                lab = tout[f"{k}|lab"]
                used = int(tout[f"{k}|used"])
                rec["TabClustPFN"].append(ari(y, spread(x, xs[:used], lab[:used])))
                ks["TabClustPFN"].append(len(set(lab[:used].tolist())))
            out[name] = {**{m: float(np.mean(rec[m])) for m in METHODS}, "groups found": {m: float(np.mean(ks[m])) for m in METHODS},
                         "true groups": int(len(set(y[y >= 0].tolist()))), "group": grp, "n": int(len(x))}
            print(f"{time.time() - t0:6.0f}s {name:<20} {grp:<9} " + "  ".join(f"{m}: {out[name][m]:.3f}" for m in METHODS), flush=True)
    json.dump(out, open(os.path.join(HERE, "raw7_smoke.json" if smoke else "raw7.json"), "w"), indent=1)


def boot(d, rb):
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(lo, hi):
    return "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw7.json")))
    real = {n: v for n, v in raw.items() if v["group"] == "real"}
    syn = {n: v for n, v in raw.items() if v["group"] == "synthetic"}
    rb = np.random.default_rng(0)
    res = {}
    for h, grp, a, b in (("H1", real, "FULL", "GMM + BIC"), ("H2", syn, "FULL", "GMM + BIC"), ("H3", real, "FULL", "GRAPH")):
        m, lo, hi = boot(np.array([v[a] - v[b] for v in grp.values()]), rb)
        res[h] = {"diff": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi)}
    res["H4"] = {**res["H1"], "verdict": "**not worse**" if res["H1"]["lo"] > -MARGIN else "not shown"}
    mean = lambda grp, m: np.mean([v[m] for v in grp.values()])  # noqa: E731
    if res["H1"]["lo"] > 0 and res["H2"]["lo"] > 0:
        claim = "Claim met: beats the Gaussian mixture on real data with 2-20 groups and on shapes."
    elif res["H4"]["lo"] > -MARGIN and res["H2"]["lo"] > 0:
        claim = "Weaker claim met: as good as the Gaussian mixture on real data and better on shapes (H1 not shown)."
    else:
        claim = "Claim not met."
    claim += " The gate adds more than its best expert." if res["H3"]["lo"] > 0 else " H3 (more than its best expert) not shown."
    r = res
    L = ["# Test 7 results (plan in PREREGISTRATION.md, committed and pushed before the run)", "",
         f"{len(real)} real datasets, {len(syn)} fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.", "",
         "| | Question | Five experts | Other | Difference [95% CI] | Verdict |", "|---|---|---:|---:|---:|---|",
         f"| H1 | better than GMM on real data | {mean(real, 'FULL'):.3f} | {mean(real, 'GMM + BIC'):.3f} | {r['H1']['diff']:+.3f} [{r['H1']['lo']:+.3f}, {r['H1']['hi']:+.3f}] | {r['H1']['verdict']} |",
         f"| H2 | better than GMM on fresh shapes | {mean(syn, 'FULL'):.3f} | {mean(syn, 'GMM + BIC'):.3f} | {r['H2']['diff']:+.3f} [{r['H2']['lo']:+.3f}, {r['H2']['hi']:+.3f}] | {r['H2']['verdict']} |",
         f"| H3 | better than its graph expert alone on real data | {mean(real, 'FULL'):.3f} | {mean(real, 'GRAPH'):.3f} | {r['H3']['diff']:+.3f} [{r['H3']['lo']:+.3f}, {r['H3']['hi']:+.3f}] | {r['H3']['verdict']} |",
         f"| H4 | not worse than GMM on real data (margin {MARGIN}) | | | {r['H1']['diff']:+.3f} [{r['H1']['lo']:+.3f}, {r['H1']['hi']:+.3f}] | {r['H4']['verdict']} |",
         "", f"**{claim}**", "", "## Every method (secondary)", "", "| Method | Real | Shapes |", "|---|---:|---:|"]
    for meth in METHODS:
        L.append(f"| {meth} | {mean(real, meth):.3f} | {mean(syn, meth):.3f} |")
    L += ["", "## Real datasets (ARI; groups found in brackets)", "", "| Dataset | n | true groups | " + " | ".join(METHODS) + " |",
          "|---|---:|---:|" + "---:|" * len(METHODS)]
    for n, v in real.items():
        L.append(f"| {n} | {v['n']:,} | {v['true groups']} | " + " | ".join(f"{v[m]:.3f} ({v['groups found'][m]:.0f})" for m in METHODS) + " |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

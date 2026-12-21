"""Test 6 (PREREGISTRATION.md): the hybrid (v1, proto/hybrid.py switch; primary) and hybrid v2 (secondary) vs GMM + BIC
(and the rest) on the frozen test-6 data. Both switches decide on the same GMM and OURS answers; v1 reads its 35
features out of v2's 41 (v2 = v1 + entropies + sample size).

    python run6.py smoke     # 2 DEV datasets only (never test data)
    python run6.py run       # -> raw5.json
    python run6.py analyze   # -> RESULTS.md, results_tests.json
"""

import json
import os
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

os.environ.setdefault("CKPT", "ckpt_vbig_control_q2.pt")
os.environ.setdefault("NPTS", "800")
os.environ.setdefault("TAG", "_big4h800")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "final", "final2", "final4"):
    sys.path.insert(0, os.path.join(ROOT, sub))
SEEDS = (0, 1, 2)
METHODS = ["HYBRID", "HYBRID v2", "GMM + BIC", "OURS (test 4 method)", "TabClustPFN", "HDBSCAN"]
V1_IDX = [0, 1] + list(range(3, 9)) + list(range(10, 36)) + [40]   # v1 features inside v2's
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
    import joblib

    import hybrid2 as hy
    from hybrid import NS, ari, spread
    import run4

    data = datasets(smoke)
    tin = {}
    for name, x, y, grp in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            tin[f"{name}|{seed}"] = x[pm[:min(NS, len(x))]]
    fin, fout = os.path.join(HERE, "tab_in.npz"), os.path.join(HERE, "tab_out.npz")
    np.savez(fin, **tin)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "final4", "run4.py"), "tabclust", fin, fout], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    if r.returncode != 0:
        raise RuntimeError("TabClustPFN process failed")
    tout = np.load(fout)

    ours = hy.Ours2()
    sw = joblib.load(os.path.join(ROOT, "proto", "results", "hybrid2_switch.joblib"))
    sw1 = joblib.load(os.path.join(ROOT, "proto", "results", "hybrid_switch.joblib"))
    out = {}
    t0 = time.time()
    with Pool(22) as pool:
        for name, x, y, grp in data:
            rows = hy.rows_for(ours, pool, [(x, y, name)], SEEDS)   # same seeds -> same samples as tab_in
            rec = {m: [] for m in METHODS}
            rec["uses ours"] = []
            for (tag, seed, feat, a_ours, a_gmm) in rows:
                use = sw1.predict(np.array(feat)[V1_IDX][None])[0] > 0
                use2 = sw["model"].predict(np.array(feat)[None])[0] > sw["margin"]
                rec["HYBRID"].append(a_ours if use else a_gmm)
                rec["HYBRID v2"].append(a_ours if use2 else a_gmm)
                rec["GMM + BIC"].append(a_gmm)
                rec["OURS (test 4 method)"].append(a_ours)
                rec["uses ours"].append(bool(use))
                pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
                xs = x[pm[:min(NS, len(x))]]
                lab = tout[f"{name}|{seed}|lab"]
                used = int(tout[f"{name}|{seed}|used"])
                rec["TabClustPFN"].append(ari(y, spread(x, xs[:used], lab[:used])))
                rec["HDBSCAN"].append(ari(y, spread(x, xs, run4.hdbscan(xs))))
            out[name] = {**{m: float(np.mean(rec[m])) for m in METHODS}, "uses ours": rec["uses ours"], "group": grp, "n": int(len(x))}
            print(f"{time.time() - t0:6.0f}s {name:<16} {grp:<9} " + "  ".join(f"{m}: {out[name][m]:.3f}" for m in METHODS)
                  + f"  | switch -> ours {sum(rec['uses ours'])}/3", flush=True)
    json.dump(out, open(os.path.join(HERE, "raw6_smoke.json" if smoke else "raw6.json"), "w"), indent=1)


def boot(d, rb):
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw6.json")))
    real = {n: v for n, v in raw.items() if v["group"] == "real"}
    syn = {n: v for n, v in raw.items() if v["group"] == "synthetic"}
    rb = np.random.default_rng(0)
    res = {}
    d = np.array([v["HYBRID"] - v["GMM + BIC"] for v in real.values()])
    m, lo, hi = boot(d, rb)
    res["H1"] = {"diff": m, "lo": lo, "hi": hi, "verdict": "**not worse**" if lo > -MARGIN else "not shown"}
    d = np.array([v["HYBRID"] - v["GMM + BIC"] for v in syn.values()])
    m2, lo2, hi2 = boot(d, rb)
    res["H2"] = {"diff": m2, "lo": lo2, "hi": hi2, "verdict": "**better**" if lo2 > 0 else ("**worse**" if hi2 < 0 else "not significant")}
    res["H3"] = {"diff": m, "lo": lo, "hi": hi, "verdict": "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")}
    L = ["# Test 6 results (plan in PREREGISTRATION.md, committed and pushed before the run)", "",
         f"{len(real)} real datasets, {len(syn)} fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.", "",
         "| | Question | Hybrid | GMM | Difference [95% CI] | Verdict |", "|---|---|---:|---:|---:|---|",
         f"| H1 | not worse than GMM on real data (margin {MARGIN}) | {np.mean([v['HYBRID'] for v in real.values()]):.3f} | {np.mean([v['GMM + BIC'] for v in real.values()]):.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {res['H1']['verdict']} |",
         f"| H2 | better than GMM on fresh shapes | {np.mean([v['HYBRID'] for v in syn.values()]):.3f} | {np.mean([v['GMM + BIC'] for v in syn.values()]):.3f} | {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] | {res['H2']['verdict']} |",
         f"| H3 | better than GMM on real data | | | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {res['H3']['verdict']} |", "",
         "## Every method (secondary)", "", "| Method | Real | Shapes |", "|---|---:|---:|"]
    for meth in METHODS:
        L.append(f"| {meth} | {np.mean([v[meth] for v in real.values()]):.3f} | {np.mean([v[meth] for v in syn.values()]):.3f} |")
    L += ["", f"Switch chose ours on {np.mean([u for v in real.values() for u in v['uses ours']]):.0%} of real samples and "
          f"{np.mean([u for v in syn.values() for u in v['uses ours']]):.0%} of shape samples.", "", "## Real datasets", "",
          "| Dataset | n | " + " | ".join(METHODS) + " |", "|---|---:|" + "---:|" * len(METHODS)]
    for n, v in real.items():
        L.append(f"| {n} | {v['n']:,} | " + " | ".join(f"{v[m]:.3f}" for m in METHODS) + " |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

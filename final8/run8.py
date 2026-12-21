"""Test 8 (PREREGISTRATION.md): Asher's hard picker v2 vs GMM + BIC and vs ClustRecNet on the frozen test-8 data;
secondary: each of the picker's five options alone and the perfect pick (a ceiling that uses labels).

    python run8.py smoke     # 2 DEV datasets only (never test data)
    python run8.py run       # -> raw8.json
    python run8.py analyze   # -> RESULTS.md, results_tests.json
"""

import json
import os
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker"))
SEEDS = (0, 1, 2)
OPTIONS = ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH"]
METHODS = ["PICKER", "GMM + BIC", "ClustRecNet", "TabClustPFN"] + [f"alone: {o}" for o in OPTIONS if o != "GMM"]
# TabClustPFN: added Dec 21 before any run (DEVIATIONS.md 4), secondary, no claims; auto K exactly as tests 4-7
MARGIN = 0.05
CRN = os.path.join(ROOT, "baselines", "ClustRecNet")


def datasets(smoke=False):
    if smoke:
        sys.path.insert(0, os.path.join(ROOT, "proto"))
        from eval_grid import full_sets

        return [(n, x.astype(np.float64), y, "dev") for n, x, y, r in full_sets() if n.startswith(("fcps/hepta", "uci/wine"))]
    out = []
    for m in json.load(open(os.path.join(HERE, "data", "manifest.json"))):
        z = np.load(os.path.join(HERE, "data", m["name"] + ".npz"))
        out.append((m["name"], z["X"].astype(np.float64), z["y"], "synthetic" if m["kind"].startswith("synthetic") else "real"))
    return out


def run(smoke=False):
    import joblib

    import pick
    from hybrid import ari, spread

    assert pick.METHODS == OPTIONS, pick.METHODS
    data = datasets(smoke)
    items = []   # (name, seed, x, y, xs)
    for name, x, y, grp in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            items.append((name, seed, x, y, x[pm[:min(pick.NS, len(x))]]))
    fin, fout = os.path.join(HERE, "crn_in.npz"), os.path.join(HERE, "crn_out.npz")
    key = {(n, s): f"s{i}" for i, (n, s, _, _, _) in enumerate(items)}   # plain keys: names contain "/"
    np.savez(fin, **{key[n, s]: xs for n, s, _, _, xs in items})
    r = subprocess.run([sys.executable, os.path.join(HERE, "clustrecnet_run.py"), CRN, fin, fout], capture_output=True, text=True, cwd=CRN)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    crn = dict(np.load(fout)) if r.returncode == 0 and os.path.exists(fout) else None
    if crn is None:
        print("!! ClustRecNet failed: recorded as a deviation, its column is empty", flush=True)
    tout = os.path.join(HERE, "tab_out.npz")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "final4", "run4.py"), "tabclust", fin, tout], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    tab = dict(np.load(tout)) if r.returncode == 0 and os.path.exists(tout) else None
    if tab is None:
        print("!! TabClustPFN failed: its column is empty", flush=True)
    models = joblib.load(os.path.join(ROOT, "picker", "results", "picker_v2.joblib"))
    pool = Pool(max(2, (os.cpu_count() or 4) - 2))   # before CUDA
    gpu = pick.GPU()
    res = {}
    t0 = time.time()
    for name, x, y, grp in data:
        its = [it for it in items if it[0] == name]
        cpu = pool.map_async(pick.cpu_methods, [it[4] for it in its], chunksize=1)
        g = [gpu.run(it[4]) for it in its]
        dec = pool.map(pick.decode_job, [j for jobs, _ in g for j in jobs], chunksize=1)
        c = cpu.get()
        rec = {m: [] for m in METHODS + ["perfect pick"]}
        picks = []
        for i, ((_, seed, _, _, xs), (_, st), (cf, cs, fg, fs)) in enumerate(zip(its, g, c)):
            d8 = dec[8 * i:8 * i + 8]
            full = {**cf, "SHAPES": d8[0], "GRAPH": d8[4]}
            subs = [{**c_r, "SHAPES": d8[1 + rr], "GRAPH": d8[5 + rr]} for rr, c_r in enumerate(cs)]
            f = np.array(pick.clues(xs, full, subs, fg + fs + st, len(x)), float)[None]
            choice = OPTIONS[int(np.argmax([m.predict(f)[0] for m in models]))]
            picks.append(choice)
            sc = {o: ari(y, spread(x, xs, full[o])) for o in OPTIONS}
            rec["PICKER"].append(sc[choice])
            rec["GMM + BIC"].append(sc["GMM"])
            for o in OPTIONS[1:]:
                rec[f"alone: {o}"].append(sc[o])
            rec["perfect pick"].append(max(sc.values()))
            if tab is not None and f"{key[name, seed]}|lab" in tab:
                u = int(tab[f"{key[name, seed]}|used"])
                rec["TabClustPFN"].append(ari(y, spread(x, xs[:u], tab[f"{key[name, seed]}|lab"][:u])))
            if crn is not None and f"{key[name, seed]}|lab" in crn:
                rec["ClustRecNet"].append(ari(y, spread(x, xs, crn[f"{key[name, seed]}|lab"])))
        res[name] = {m: (float(np.mean(v)) if v else None) for m, v in rec.items()}
        res[name].update({"group": grp, "n": int(len(x)), "true groups": int(len(set(y[y >= 0].tolist()))), "picks": picks,
                          "ClustRecNet algos": [str(crn[f"{key[name, s]}|algo"]) for s in SEEDS] if crn is not None else []})
        print(f"{time.time() - t0:6.0f}s {name:<20} {grp:<9} picks {' '.join(picks):<24} "
              + "  ".join(f"{m}: {res[name][m]:.3f}" for m in METHODS if res[name][m] is not None), flush=True)
    pool.close()
    json.dump(res, open(os.path.join(HERE, "raw8_smoke.json" if smoke else "raw8.json"), "w"), indent=1)


def boot(d, rb):
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(lo, hi):
    return "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw8.json")))
    real = {n: v for n, v in raw.items() if v["group"] == "real"}
    syn = {n: v for n, v in raw.items() if v["group"] == "synthetic"}
    rb = np.random.default_rng(0)
    res = {}
    for h, grp, a, b in (("H1", real, "PICKER", "GMM + BIC"), ("H2", syn, "PICKER", "GMM + BIC"), ("H3", real, "PICKER", "ClustRecNet")):
        d = np.array([v[a] - v[b] for v in grp.values() if v[b] is not None])
        if len(d) == 0:
            res[h] = {"diff": None, "lo": None, "hi": None, "verdict": "not run (deviation)"}
            continue
        m, lo, hi = boot(d, rb)
        res[h] = {"diff": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi), "n": int(len(d))}
    res["H4"] = {**res["H1"], "verdict": "**not worse**" if res["H1"]["lo"] > -MARGIN else "not shown"}
    if res["H1"]["lo"] > 0 and res["H2"]["lo"] > 0:
        claim = "Claim met: beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes."
    elif res["H4"]["lo"] > -MARGIN:
        claim = "H1 not shown; as good as the Gaussian mixture on real data (H4)."
    else:
        claim = "Claim not met."
    claim += " Beats an existing published picker (ClustRecNet)." if (res["H3"]["lo"] or -1) > 0 else " H3 (beats ClustRecNet) not shown."
    mean = lambda grp, m: np.mean([v[m] for v in grp.values() if v[m] is not None])  # noqa: E731
    fmt = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" if r["diff"] is not None else "-"  # noqa: E731
    L = ["# Test 8 results (plan in PREREGISTRATION.md, committed and pushed before any download)", "",
         f"{len(real)} fresh real datasets, {len(syn)} fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.", "",
         "| | Question | Picker | Other | Difference [95% CI] | Verdict |", "|---|---|---:|---:|---:|---|",
         f"| H1 | better than GMM on real data | {mean(real, 'PICKER'):.3f} | {mean(real, 'GMM + BIC'):.3f} | {fmt(res['H1'])} | {res['H1']['verdict']} |",
         f"| H2 | better than GMM on fresh shapes | {mean(syn, 'PICKER'):.3f} | {mean(syn, 'GMM + BIC'):.3f} | {fmt(res['H2'])} | {res['H2']['verdict']} |",
         f"| H3 | better than ClustRecNet on real data | {mean(real, 'PICKER'):.3f} | {mean(real, 'ClustRecNet') if res['H3']['diff'] is not None else float('nan'):.3f} | {fmt(res['H3'])} | {res['H3']['verdict']} |",
         f"| H4 | not worse than GMM on real data (margin {MARGIN}) | | | {fmt(res['H1'])} | {res['H4']['verdict']} |",
         "", f"**{claim}**", "", "## Every method (secondary)", "", "| Method | Real | Shapes |", "|---|---:|---:|"]
    for m in METHODS + ["perfect pick"]:
        try:
            L.append(f"| {m} | {mean(real, m):.3f} | {mean(syn, m):.3f} |")
        except Exception:  # noqa: BLE001
            L.append(f"| {m} | - | - |")
    L += ["", "## Real datasets (ARI)", "", "| Dataset | n | groups | PICKER | picks | GMM + BIC | ClustRecNet | TabClustPFN | best option | perfect |",
          "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for n, v in real.items():
        best = max(OPTIONS[1:], key=lambda o: v[f"alone: {o}"])
        L.append(f"| {n} | {v['n']:,} | {v['true groups']} | {v['PICKER']:.3f} | {' '.join(v['picks'])} | {v['GMM + BIC']:.3f} | "
                 + (f"{v['ClustRecNet']:.3f}" if v["ClustRecNet"] is not None else "-") + " | "
                 + (f"{v['TabClustPFN']:.3f}" if v["TabClustPFN"] is not None else "-")
                 + f" | {max(v['GMM + BIC'], v[f'alone: {best}']):.3f} | {v['perfect pick']:.3f} |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

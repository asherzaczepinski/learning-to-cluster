"""Test 9 (PREREGISTRATION.md): picker v4 vs GMM + BIC, vs ClustRecNet, vs picker v2, on the frozen test-9 data;
secondary: every option alone (incl. k-means + silhouette and UMAP + HDBSCAN), TabClustPFN, perfect pick.

    python run9.py smoke     # 2 DEV datasets only (never test data)
    python run9.py run       # -> raw9.json
    python run9.py analyze   # -> RESULTS.md, results_tests.json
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
sys.path.insert(0, os.path.join(ROOT, "picker4"))
SEEDS = (0, 1, 2)
MARGIN = 0.05
CRN = os.path.join(ROOT, "baselines", "ClustRecNet")


def datasets(smoke=False):
    if smoke:
        sys.path.insert(0, os.path.join(ROOT, "proto"))
        from eval_grid import full_sets

        return [(n, x.astype(np.float64), y, "dev") for n, x, y, r in full_sets() if n.startswith(("fcps/hepta", "uci/wine"))]
    out = []
    for f in ("manifest.json", "manifest_synth.json"):
        for m in json.load(open(os.path.join(HERE, "data", f))):
            z = np.load(os.path.join(HERE, "data", m["name"] + ".npz"))
            out.append((m["name"], z["X"].astype(np.float64), z["y"], "synthetic" if m["kind"].startswith("synthetic") else "real"))
    return out


def run(smoke=False):
    import joblib

    import pick4  # first: it puts picker/ and proto/ on the path
    import pick
    from hybrid import ari, spread

    V4 = joblib.load(os.path.join(ROOT, "picker4", "results", "picker_v4.joblib"))
    V2 = joblib.load(os.path.join(ROOT, "picker", "results", "picker_v2.joblib"))
    opts = [pick4.OPTIONS.index(o) for o in V4["options"]]
    data = datasets(smoke)
    items = []
    for name, x, y, grp in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            items.append((name, seed, x, y, x[pm[:min(pick.NS, len(x))]]))
    fin = os.path.join(HERE, "crn_in.npz")
    key = {(n, s): f"s{i}" for i, (n, s, _, _, _) in enumerate(items)}
    np.savez(fin, **{key[n, s]: xs for n, s, _, _, xs in items})
    ext = {}
    for label, cmd, out in (("ClustRecNet", [os.path.join(ROOT, "final8", "clustrecnet_run.py"), CRN], "crn_out.npz"),
                            ("TabClustPFN", [os.path.join(ROOT, "final4", "run4.py"), "tabclust"], "tab_out.npz")):
        fo = os.path.join(HERE, out)
        r = subprocess.run([sys.executable, *cmd, fin, fo], capture_output=True, text=True, cwd=CRN if label == "ClustRecNet" else None)
        print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
        ext[label] = dict(np.load(fo)) if r.returncode == 0 and os.path.exists(fo) else None
        if ext[label] is None:
            print(f"!! {label} failed: its column is empty (deviation)", flush=True)
    pool = Pool(max(2, (os.cpu_count() or 4) - 2), initializer=pick4.warm)   # before CUDA
    gpu = pick.GPU()
    METHODS = ["PICKER v4", "GMM + BIC", "ClustRecNet", "PICKER v2", "TabClustPFN"] + [f"alone: {o}" for o in pick4.OPTIONS if o != "GMM"]
    res, t0 = {}, time.time()
    for name, x, y, grp in data:
        its = [it for it in items if it[0] == name]
        cpu = pool.map_async(pick4.cpu_job, [it[4] for it in its], chunksize=1)
        g = [gpu.run(it[4]) for it in its]
        dec = pool.map(pick.decode_job, [j for jobs, _ in g for j in jobs], chunksize=1)
        c = cpu.get()
        rec = {m: [] for m in METHODS + ["perfect pick"]}
        picks, picks2 = [], []
        for i, ((_, seed, _, _, xs), (_, st), (cf, cs, fgs, ok, sec)) in enumerate(zip(its, g, c)):
            d8 = dec[8 * i:8 * i + 8]
            full = {**cf, "SHAPES": d8[0], "GRAPH": d8[4]}
            subs = [{**c_r, "SHAPES": d8[1 + r], "GRAPH": d8[5 + r]} for r, c_r in enumerate(cs)]
            D, B, PA = pick4.blocks(xs, full, subs, fgs + list(st), len(x))
            F4 = pick4.assemble(D[None], B[None], PA[None], opts)
            ch = V4["options"][int(np.argmax([m.predict(F4)[0] for m in V4["models"]]))]
            F2 = np.array(pick.clues(xs, full, subs, fgs + list(st), len(x)), float)[None]
            ch2 = pick.METHODS[int(np.argmax([m.predict(F2)[0] for m in V2]))]
            picks.append(ch), picks2.append(ch2)
            sc = {o: ari(y, spread(x, xs, full[o])) for o in pick4.OPTIONS}
            rec["PICKER v4"].append(sc[ch])
            rec["PICKER v2"].append(sc[ch2])
            rec["GMM + BIC"].append(sc["GMM"])
            for o in pick4.OPTIONS[1:]:
                rec[f"alone: {o}"].append(sc[o])
            rec["perfect pick"].append(max(sc[o] for o in V4["options"]))
            for label in ("ClustRecNet", "TabClustPFN"):
                e, k = ext[label], key[name, seed]
                if e is not None and f"{k}|lab" in e:
                    u = int(e[f"{k}|used"]) if f"{k}|used" in e else len(xs)
                    rec[label].append(ari(y, spread(x, xs[:u], e[f"{k}|lab"][:u])))
        res[name] = {m: (float(np.mean(v)) if v else None) for m, v in rec.items()}
        res[name].update({"group": grp, "n": int(len(x)), "true groups": int(len(set(y[y >= 0].tolist()))), "picks": picks,
                          "picks v2": picks2, "fails": sorted({k for s in c for k, v in s[3].items() if not v}),
                          "ClustRecNet algos": [str(ext["ClustRecNet"][f"{key[name, s]}|algo"]) for s in SEEDS] if ext["ClustRecNet"] else []})
        print(f"{time.time() - t0:6.0f}s {name:<26} {grp:<9} v4 {' '.join(picks):<36} "
              + "  ".join(f"{m}: {res[name][m]:.3f}" for m in METHODS[:5] if res[name][m] is not None), flush=True)
    pool.close()
    json.dump(res, open(os.path.join(HERE, "raw9_smoke.json" if smoke else "raw9.json"), "w"), indent=1)


def boot(d, rb):
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(lo, hi):
    return "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw9.json")))
    real = {n: v for n, v in raw.items() if v["group"] == "real"}
    syn = {n: v for n, v in raw.items() if v["group"] == "synthetic"}
    rb = np.random.default_rng(0)
    res = {}
    H = (("H1", real, "GMM + BIC"), ("H2", syn, "GMM + BIC"), ("H3", real, "ClustRecNet"), ("H5", real, "PICKER v2"))
    for h, grp, b in H:
        d = np.array([v["PICKER v4"] - v[b] for v in grp.values() if v[b] is not None])
        if len(d) == 0:
            res[h] = {"diff": None, "lo": None, "hi": None, "verdict": "not run (deviation)"}
            continue
        m, lo, hi = boot(d, rb)
        res[h] = {"diff": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi), "n": int(len(d))}
    res["H4"] = {**res["H1"], "verdict": "**not worse**" if res["H1"]["lo"] > -MARGIN else "not shown"}
    if res["H1"]["lo"] > 0 and res["H2"]["lo"] > 0:
        claim = "Claim met: picker v4 beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes."
    elif res["H4"]["lo"] > -MARGIN:
        claim = "H1 not shown; as good as the Gaussian mixture on real data (H4)."
    else:
        claim = "Claim not met."
    claim += " Beats ClustRecNet." if (res["H3"]["lo"] or -1) > 0 else " H3 (beats ClustRecNet) not shown."
    mean = lambda grp, m: np.mean([v[m] for v in grp.values() if v[m] is not None])  # noqa: E731
    fmt = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" if r["diff"] is not None else "-"  # noqa: E731
    L = ["# Test 9 results (plan in PREREGISTRATION.md, committed and pushed before any test-9 download)", "",
         f"{len(real)} fresh real datasets, {len(syn)} fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.", "",
         "| | Question | Picker v4 | Other | Difference [95% CI] | Verdict |", "|---|---|---:|---:|---:|---|"]
    for h, grp, b in H:
        q = {"H1": "better than GMM on real data", "H2": "better than GMM on fresh shapes", "H3": "better than ClustRecNet on real data",
             "H5": "better than picker v2 on real data (secondary)"}[h]
        other = mean(grp, b) if res[h]["diff"] is not None else float("nan")
        L.append(f"| {h} | {q} | {mean(grp, 'PICKER v4'):.3f} | {other:.3f} | {fmt(res[h])} | {res[h]['verdict']} |")
    L += [f"| H4 | not worse than GMM on real data (margin {MARGIN}) | | | {fmt(res['H1'])} | {res['H4']['verdict']} |",
          "", f"**{claim}**", "", "## Every method (secondary)", "", "| Method | Real | Shapes |", "|---|---:|---:|"]
    for m in next(iter(raw.values())):
        if m in ("group", "n", "true groups", "picks", "picks v2", "fails", "ClustRecNet algos"):
            continue
        try:
            L.append(f"| {m} | {mean(real, m):.3f} | {mean(syn, m):.3f} |")
        except Exception:  # noqa: BLE001
            L.append(f"| {m} | - | - |")
    L += ["", "## Real datasets (ARI)", "", "| Dataset | n | groups | v4 | v4 picks | v2 | GMM + BIC | ClustRecNet | perfect |",
          "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for n, v in real.items():
        crn = f"{v['ClustRecNet']:.3f}" if v["ClustRecNet"] is not None else "-"
        L.append(f"| {n} | {v['n']:,} | {v['true groups']} | {v['PICKER v4']:.3f} | {' '.join(v['picks'])} | {v['PICKER v2']:.3f} | "
                 f"{v['GMM + BIC']:.3f} | {crn} | {v['perfect pick']:.3f} |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

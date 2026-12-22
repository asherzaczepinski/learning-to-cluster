"""Test 10 (PREREGISTRATION.md): picker v5 (pairwise models + one vote over the 3 samples) vs GMM + BIC, vs LEIDEN
alone, vs picker v4, on the frozen test-10 data; secondary: every option alone, ClustRecNet, TabClustPFN, perfect pick.
Same protocol as test 9 (final9/run9.py): 3 samples of 800, every method on the same samples, spread, ARI on all points.

    python run10.py smoke     # 2 DEV datasets only (never test data)
    python run10.py run       # -> raw10.json
    python run10.py analyze   # -> RESULTS.md, results_tests.json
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
sys.path.insert(0, os.path.join(ROOT, "picker5"))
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


# Amendment 1 (PREREGISTRATION.md, before any test-10 download): label-free "pick by an internal index" baselines,
# the standard way to choose among clusterings without labels. Read from the same clues the pickers see (pick4.blocks:
# B columns 3 silhouette, 6 mean stability over resamples, 9 log Calinski-Harabasz, 10 Davies-Bouldin; PA agreement).
# An answer with ONE group cannot be scored by these indices and is never picked by them (it would win stability).
INDEX_PICKERS = ("pick by silhouette", "pick by Calinski-Harabasz", "pick by Davies-Bouldin", "pick by stability",
                 "pick by agreement")


def index_picks(B, PA):
    one = B[:, 0] <= 1e-9                                   # log(groups) == 0 -> one group
    bad = np.where(one, -np.inf, 0.0)
    return {"pick by silhouette": int(np.argmax(B[:, 3] + bad)),
            "pick by Calinski-Harabasz": int(np.argmax(B[:, 9] + bad)),
            "pick by Davies-Bouldin": int(np.argmin(B[:, 10] - bad)),
            "pick by stability": int(np.argmax(B[:, 6] + bad)),
            "pick by agreement": int(np.argmax(PA.sum(1) - 1 + bad))}


def ami(y, lab):
    from sklearn.metrics import adjusted_mutual_info_score

    k = y >= 0
    return float(adjusted_mutual_info_score(y[k], np.asarray(lab)[k]))


def run(smoke=False):
    import joblib

    import pick4  # first: it puts picker/ and proto/ on the path
    import pick
    from hybrid import ari, spread

    import pick5

    V5 = joblib.load(os.path.join(ROOT, "picker5", "results", "picker_v5.joblib"))
    V4 = joblib.load(os.path.join(ROOT, "picker4", "results", "picker_v4.joblib"))
    assert V5["options"] == pick4.OPTIONS == V4["options"]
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
    METHODS = ["PICKER v5", "GMM + BIC", "alone: LEIDEN", "PICKER v4", "ClustRecNet", "TabClustPFN"] + [
        f"alone: {o}" for o in pick4.OPTIONS if o not in ("GMM", "LEIDEN")] + list(INDEX_PICKERS)
    res, t0 = {}, time.time()
    for name, x, y, grp in data:
        its = [it for it in items if it[0] == name]
        cpu = pool.map_async(pick4.cpu_job, [it[4] for it in its], chunksize=1)
        g = [gpu.run(it[4]) for it in its]
        dec = pool.map(pick.decode_job, [j for jobs, _ in g for j in jobs], chunksize=1)
        c = cpu.get()
        rec = {m: [] for m in METHODS + ["perfect pick"]}
        picks4, rows, scs, amis, secs, ipk = [], [], [], [], [], []
        for i, ((_, seed, _, _, xs), (_, st), (cf, cs, fgs, ok, sec)) in enumerate(zip(its, g, c)):
            d8 = dec[8 * i:8 * i + 8]
            full = {**cf, "SHAPES": d8[0], "GRAPH": d8[4]}
            subs = [{**c_r, "SHAPES": d8[1 + r], "GRAPH": d8[5 + r]} for r, c_r in enumerate(cs)]
            D, B, PA = pick4.blocks(xs, full, subs, fgs + list(st), len(x))
            rows.append(pick5.predict(V5, D[None], B[None], PA[None])[0])   # v5 scores this sample; the vote comes after
            F4 = pick4.assemble(D[None], B[None], PA[None], opts)
            ch4 = V4["options"][int(np.argmax([m.predict(F4)[0] for m in V4["models"]]))]
            picks4.append(ch4)
            lab = {o: spread(x, xs, full[o]) for o in pick4.OPTIONS}
            sc = {o: ari(y, lab[o]) for o in pick4.OPTIONS}
            am = {o: ami(y, lab[o]) for o in pick4.OPTIONS}     # Amendment 1: AMI as a second score (secondary)
            scs.append(sc), amis.append(am), secs.append(float(sum(sec.values())))
            ip = {k: pick4.OPTIONS[j] for k, j in index_picks(B, PA).items()}
            ipk.append(ip)
            for k, o in ip.items():
                rec[k].append(sc[o])
            rec["PICKER v4"].append(sc[ch4])
            rec["GMM + BIC"].append(sc["GMM"])
            for o in pick4.OPTIONS[1:]:
                rec[f"alone: {o}"].append(sc[o])
            rec["perfect pick"].append(max(sc.values()))
            for label in ("ClustRecNet", "TabClustPFN"):
                e, k = ext[label], key[name, seed]
                if e is not None and f"{k}|lab" in e:
                    u = int(e[f"{k}|used"]) if f"{k}|used" in e else len(xs)
                    rec[label].append(ari(y, spread(x, xs[:u], e[f"{k}|lab"][:u])))
        ch5 = pick5.OPTIONS[pick5.pick_vote(rows)]                           # ONE pick for the dataset (PLAN.md 1, V3)
        rec["PICKER v5"] = [sc[ch5] for sc in scs]
        AM = {"PICKER v5": [a[ch5] for a in amis], "PICKER v4": [a[o] for a, o in zip(amis, picks4)],
              "GMM + BIC": [a["GMM"] for a in amis], "alone: LEIDEN": [a["LEIDEN"] for a in amis],
              "perfect pick (AMI)": [max(a.values()) for a in amis]}
        AM.update({k: [a[p[k]] for a, p in zip(amis, ipk)] for k in INDEX_PICKERS})
        res[name] = {m: (float(np.mean(v)) if v else None) for m, v in rec.items()}
        res[name].update({"group": grp, "n": int(len(x)), "true groups": int(len(set(y[y >= 0].tolist()))), "pick v5": ch5,
                          "picks v4": picks4, "AMI": {k: float(np.mean(v)) for k, v in AM.items()},
                          "index picks": ipk, "CPU seconds per sample (all 11 options)": float(np.mean(secs)), "fails": sorted({k for s in c for k, v in s[3].items() if not v}),
                          "ClustRecNet algos": [str(ext["ClustRecNet"][f"{key[name, s]}|algo"]) for s in SEEDS] if ext["ClustRecNet"] else []})
        print(f"{time.time() - t0:6.0f}s {name:<26} {grp:<9} v5 {ch5:<13} "
              + "  ".join(f"{m}: {res[name][m]:.3f}" for m in METHODS[:6] if res[name][m] is not None), flush=True)
    pool.close()
    json.dump(res, open(os.path.join(HERE, "raw10_smoke.json" if smoke else "raw10.json"), "w"), indent=1)


def boot(d, rb):
    bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def verdict(lo, hi):
    return "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")


META = ("group", "n", "true groups", "pick v5", "picks v4", "fails", "ClustRecNet algos", "AMI", "index picks",
        "CPU seconds per sample (all 11 options)")


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw10.json")))
    real = {n: v for n, v in raw.items() if v["group"] == "real"}
    syn = {n: v for n, v in raw.items() if v["group"] == "synthetic"}
    rb = np.random.default_rng(0)
    res = {}
    H = (("H1", real, "GMM + BIC"), ("H2", syn, "GMM + BIC"), ("H3", real, "alone: LEIDEN"), ("H5", real, "PICKER v4"))
    for h, grp, b in H:
        d = np.array([v["PICKER v5"] - v[b] for v in grp.values() if v[b] is not None])
        m, lo, hi = boot(d, rb)
        from scipy.stats import wilcoxon

        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0   # Amendment 1: reported next to the bootstrap, decides nothing
        res[h] = {"diff": m, "lo": lo, "hi": hi, "verdict": verdict(lo, hi), "n": int(len(d)),
                  "wins": int((d > 0.005).sum()), "losses": int((d < -0.005).sum()), "wilcoxon_p": p}
    res["H4"] = {**res["H1"], "verdict": "**not worse**" if res["H1"]["lo"] > -MARGIN else "not shown"}
    if res["H1"]["lo"] > 0 and res["H2"]["lo"] > 0:
        claim = "Picker v5 beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes (H1, H2)."
    elif res["H4"]["lo"] > -MARGIN:
        claim = "H1 not shown; as good as the Gaussian mixture on real data (H4)."
    else:
        claim = "H1-H2 not met."
    claim += (" **It beats Leiden alone, the best single method (H3).**" if res["H3"]["lo"] > 0
              else " It does NOT beat Leiden alone (H3 not shown).")
    mean = lambda grp, m: np.mean([v[m] for v in grp.values() if v[m] is not None])  # noqa: E731
    fmt = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"  # noqa: E731
    L = ["# Test 10 results (plan in PREREGISTRATION.md, committed and pushed before any test-10 download)", "",
         f"{len(real)} fresh real datasets, {len(syn)} fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.", "",
         "| | Question | Picker v5 | Other | Difference [95% CI] | wins / losses | Wilcoxon p | Verdict |", "|---|---|---:|---:|---:|---|---:|---|"]
    for h, grp, b in H:
        q = {"H1": "better than GMM on real data", "H2": "better than GMM on fresh shapes",
             "H3": "better than Leiden alone on real data", "H5": "better than picker v4 on real data (secondary)"}[h]
        L.append(f"| {h} | {q} | {mean(grp, 'PICKER v5'):.3f} | {mean(grp, b):.3f} | {fmt(res[h])} | "
                 f"{res[h]['wins']} / {res[h]['losses']} | {res[h]['wilcoxon_p']:.3g} | {res[h]['verdict']} |")
    L += [f"| H4 | not worse than GMM on real data (margin {MARGIN}) | | | {fmt(res['H1'])} | | | {res['H4']['verdict']} |",
          "", f"**{claim}**", "", "## Every method (secondary)", "", "| Method | Real | Shapes |", "|---|---:|---:|"]
    for m in next(iter(raw.values())):
        if m in META:
            continue
        try:
            L.append(f"| {m} | {mean(real, m):.3f} | {mean(syn, m):.3f} |")
        except Exception:  # noqa: BLE001
            L.append(f"| {m} | - | - |")
    # Amendment 1 (secondary, decides nothing): v5 vs picking by an internal index; AMI; time
    L += ["", "## Picker v5 vs choosing by an internal index (secondary; Amendment 1)", "",
          "| Label-free way to choose among the 11 options | Real | v5 - it, real [95% CI] | Shapes | v5 - it, shapes [95% CI] |",
          "|---|---:|---:|---:|---:|"]
    sec = {}
    for k in INDEX_PICKERS:
        dr = np.array([v["PICKER v5"] - v[k] for v in real.values()])
        ds = np.array([v["PICKER v5"] - v[k] for v in syn.values()])
        r_, s_ = boot(dr, rb), boot(ds, rb)
        sec[k] = {"real": r_, "shapes": s_}
        L.append(f"| {k} | {mean(real, k):.3f} | {r_[0]:+.3f} [{r_[1]:+.3f}, {r_[2]:+.3f}] | {mean(syn, k):.3f} | "
                 f"{s_[0]:+.3f} [{s_[1]:+.3f}, {s_[2]:+.3f}] |")
    am = lambda grp, m: np.mean([v["AMI"][m] for v in grp.values()])  # noqa: E731
    L += ["", "## Same comparison scored by AMI instead of ARI (secondary; Amendment 1)", "",
          "| Method | Real (AMI) | Shapes (AMI) |", "|---|---:|---:|"]
    L += [f"| {m} | {am(real, m):.3f} | {am(syn, m):.3f} |" for m in next(iter(raw.values()))["AMI"]]
    for h, b in (("H1 by AMI", "GMM + BIC"), ("H3 by AMI", "alone: LEIDEN")):
        d = np.array([v["AMI"]["PICKER v5"] - v["AMI"][b] for v in real.values()])
        sec[h] = boot(d, rb)
        L.append(f"\n{h}: v5 - {b} = {sec[h][0]:+.3f} [{sec[h][1]:+.3f}, {sec[h][2]:+.3f}] (real data)")
    t = np.array([v["CPU seconds per sample (all 11 options)"] for v in raw.values()])
    L += ["", f"Cost: running all 11 options takes {np.median(t):.0f} CPU-seconds per 800-point sample (median; max "
          f"{t.max():.0f}), plus the shape model on the GPU; the picker itself adds well under a second."]
    res["secondary"] = sec
    L += ["", "## Real datasets (ARI)", "", "| Dataset | n | groups | v5 | v5 pick | v4 | v4 picks | Leiden | GMM + BIC | perfect |",
          "|---|---:|---:|---:|---|---:|---|---:|---:|---:|"]
    for n, v in real.items():
        L.append(f"| {n} | {v['n']:,} | {v['true groups']} | {v['PICKER v5']:.3f} | {v['pick v5']} | {v['PICKER v4']:.3f} | "
                 f"{' '.join(v['picks v4'])} | {v['alone: LEIDEN']:.3f} | {v['GMM + BIC']:.3f} | {v['perfect pick']:.3f} |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

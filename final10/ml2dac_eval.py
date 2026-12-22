"""EXPLORATORY, NOT PRE-REGISTERED, run after test 10's results were known: ML2DAC (Treder-Tschechlov et al.,
SIGMOD 2023), the standard AutoML-for-clustering system, on test 10's frozen data. Decides nothing.

Same protocol as run10.py: the same 3 samples of 800 per dataset (np.random.default_rng([seed, len(x)]).permutation,
seeds 0, 1, 2), ML2DAC's answer spread to all points (hybrid.spread), ARI on all points (hybrid.ari), mean of the 3
samples. Compared, per dataset, with raw10.json's PICKER v5, GMM + BIC, alone: LEIDEN and alone: SPHERE; paired
bootstrap 95% intervals (4,000 resamples, seed 0) for real data and shapes separately.

ML2DAC runs in its own venv (cloud/ml2dac.sh) through ml2dac_run.py (settings and budget there).

    ML2DAC_PY=/root/ml2dac_venv/bin/python python ml2dac_eval.py   # -> ML2DAC_EXPLORATORY.md, ml2dac_results.json
"""

import collections
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "picker"))
sys.path.insert(0, os.path.join(ROOT, "proto"))
from run10 import SEEDS, boot, datasets  # noqa: E402

import pick  # noqa: E402  (pick.NS = 800, as run10.py)
from hybrid import ari, spread  # noqa: E402

PY = os.environ.get("ML2DAC_PY", "/root/ml2dac_venv/bin/python")
REPO = os.environ.get("ML2DAC_REPO", os.path.join(ROOT, "baselines", "ml2dac"))
BASE = ("PICKER v5", "GMM + BIC", "alone: LEIDEN", "alone: SPHERE")
CONTEXT = ("ClustRecNet", "TabClustPFN", "perfect pick")
GROUPS = (("real", "real data"), ("synthetic", "shapes"))
MD = os.path.join(HERE, "ML2DAC_EXPLORATORY.md")
JS = os.path.join(HERE, "ml2dac_results.json")
LOG = os.path.join(HERE, "ml2dac_log.txt")
HEAD = ["# ML2DAC on test 10's data: exploratory, not pre-registered, run after test 10's results were known", "",
        "> This comparison was NOT in PREREGISTRATION.md. It was planned and run after test 10's results (RESULTS.md) "
        "were known, decides nothing, and must not be reported as a confirmatory test. Test 10's data, samples and "
        "scoring are reused unchanged; only ML2DAC is new.", ""]


def fail(why, extra=None):
    L = HEAD + [f"**ML2DAC run FAILED: {why}.** No comparison was made. See ml2dac_log.txt.", ""]
    open(MD, "w").write("\n".join(L) + "\n")
    json.dump({"failed": why, **(extra or {})}, open(JS, "w"), indent=1)
    print("\n".join(L), flush=True)
    sys.exit(1)


def main():
    raw = json.load(open(os.path.join(HERE, "raw10.json")))
    data = datasets()
    items = []
    for name, x, y, grp in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            items.append((name, seed, x, y, x[pm[:min(pick.NS, len(x))]]))
    key = {(n, s): f"s{i}" for i, (n, s, _, _, _) in enumerate(items)}
    fin, fo = os.path.join(HERE, "ml2dac_in.npz"), os.path.join(HERE, "ml2dac_out.npz")
    np.savez(fin, **{key[n, s]: xs for n, s, _, _, xs in items})
    print(f"{len(data)} datasets, {len(items)} samples -> {fin}", flush=True)
    if os.path.exists(fo):
        os.remove(fo)
    t0 = time.time()
    with open(LOG, "w") as fh:
        try:
            r = subprocess.run([PY, os.path.join(HERE, "ml2dac_run.py"), REPO, fin, fo], stdout=fh,
                               stderr=subprocess.STDOUT, cwd=HERE)
            code = r.returncode
        except OSError as e:
            fh.write(f"could not start {PY}: {e}\n")
            code = -1
    wall = time.time() - t0
    if code != 0 or not os.path.exists(fo):
        fail(f"ml2dac_run.py exited with code {code} after {wall:.0f} s")
    e = dict(np.load(fo))
    meta = json.loads(str(e["_meta"]))

    res = {}
    for name, x, y, grp in data:
        sc, info = [], []
        for seed in SEEDS:
            k = key[name, seed]
            xs = next(it[4] for it in items if it[0] == name and it[1] == seed)
            if f"{k}|lab" in e:
                u = int(e[f"{k}|used"]) if f"{k}|used" in e else len(xs)
                lab = e[f"{k}|lab"][:u]
                inf = json.loads(str(e[f"{k}|info"]))
            else:   # never expected: the run script writes every key; fail soft as one group
                u, lab, inf = len(xs), np.zeros(len(xs), int), {"ok": False, "algo": "FAILED", "cvi": "-",
                                                                "error": "missing from the output", "groups": 1}
            sc.append(ari(y, spread(x, xs[:u], lab)))
            info.append({"seed": seed, "ari": sc[-1], **inf})
        res[name] = {"group": grp, "n": int(len(x)), "true groups": raw[name]["true groups"],
                     "ML2DAC": float(np.mean(sc)), "samples": info}
        res[name].update({m: raw[name].get(m) for m in BASE + CONTEXT})
        print(f"{name:<28} {grp:<9} ML2DAC {res[name]['ML2DAC']:.3f}  "
              + "  ".join(f"{m}: {raw[name][m]:.3f}" for m in BASE) + "  | "
              + ", ".join(f"{i['algo']}/{i['cvi']}" for i in info), flush=True)

    # paired bootstrap, ML2DAC minus each comparison, real and shapes separately
    comp = {}
    for g, gname in GROUPS:
        sets = {n: v for n, v in res.items() if v["group"] == g}
        for b in BASE:
            d = np.array([v["ML2DAC"] - v[b] for v in sets.values()])
            m, lo, hi = boot(d, np.random.default_rng(0))
            comp[f"{gname}: ML2DAC - {b}"] = {"ML2DAC": float(np.mean([v["ML2DAC"] for v in sets.values()])),
                                              "other": float(np.mean([v[b] for v in sets.values()])), "diff": m,
                                              "lo": lo, "hi": hi, "n": int(len(d)), "wins": int((d > 0.005).sum()),
                                              "losses": int((d < -0.005).sum())}

    S = [s for v in res.values() for s in v["samples"]]
    fails = [(n, s["seed"], s.get("error", "")) for n, v in res.items() for s in v["samples"] if not s.get("ok")]
    ok = [s for s in S if s.get("ok")]
    secs = np.array([s.get("seconds", 0.0) for s in S])
    cpu = np.array([s.get("cpu_seconds", 0.0) for s in ok]) if ok else np.zeros(1)
    trials = np.array([s.get("trials", 0) for s in ok]) if ok else np.zeros(1)
    hit = sum(bool(s.get("hit_time_limit")) for s in ok)
    vs = meta["versions"]
    pre = meta["preset"]
    fmt = lambda c: f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"  # noqa: E731
    word = lambda c: "ML2DAC better" if c["lo"] > 0 else ("ML2DAC worse" if c["hi"] < 0 else "no clear difference")  # noqa: E731

    L = HEAD + [
        "## What was run", "",
        f"- **ML2DAC**: github.com/tschechlovdev/ml2dac, branch `main`, commit `{vs.get('ml2dac commit')}`: the "
        "authors' modernised Python 3.11+ re-implementation. It is NOT the paper's exact code (that is the `paper` "
        "branch: Python 3.9, scikit-learn 0.24, SMAC 1.4). Differences the authors list: Optuna TPE instead of SMAC, "
        "the meta-knowledge rebuilt by the library from the paper's 78 synthetic meta-datasets (not a bit-exact copy "
        "of the paper's), search-space pruning user-set instead of meta-learned.",
        f"- **Meta-knowledge**: `{vs['MKR']}` as shipped (sha256 `{vs['MKR sha256']}`), nothing built or trained here.",
        "- **Settings**: the README's `--preset paper` (SIGMOD '23 application settings): CVI predicted by the "
        f"meta-knowledge's random forest (`cvi={pre['cvi']}`), {pre['n_warmstarts']} warm starts from the "
        f"{pre['n_similar']} most similar meta-dataset, search space limited to the warm starts' algorithms, k up to "
        f"{pre['max_clusters']} (= 200 here), clustering on a standardised copy, Optuna TPE, seed {pre['seed']}. "
        "No labels are used (the preset's `max(k, true k + 2)` floor was dropped: it needs labels, and 200 > 20 anyway).",
        f"- **Budget per sample**: {pre['n_trials']} trials or {pre['time_limit']:.0f} s, whichever came first "
        f"(ML2DAC's own time limit, checked between trials; the paper allowed 2 h, the preset 15 min); a worker still "
        f"running after {meta['hard_kill_seconds']:.0f} s is killed (one group). {meta['parallel_jobs']} samples in "
        "parallel, one BLAS thread each.",
        f"- **Samples and scoring**: exactly run10.py's: {len(items)} samples (3 of {pick.NS} per dataset, seeds 0-2), "
        "answer spread to all points by 1-nearest neighbour, ARI on all points, mean of the 3 samples. Comparison "
        "columns are read from raw10.json (test 10's run); nothing else was re-run.",
        "- **Versions** (ML2DAC venv): " + ", ".join(f"{k} {v}" for k, v in vs.items() if k not in ("MKR", "MKR sha256", "ml2dac commit")) + ".",
        "",
        "## Results (ARI; paired bootstrap 95% CI, 4,000 resamples, seed 0)", "",
        "| Data | Compared with | ML2DAC | Other | ML2DAC - other [95% CI] | wins / losses | Reading |",
        "|---|---|---:|---:|---:|---|---|"]
    for g, gname in GROUPS:
        for b in BASE:
            c = comp[f"{gname}: ML2DAC - {b}"]
            L.append(f"| {gname} ({c['n']}) | {b} | {c['ML2DAC']:.3f} | {c['other']:.3f} | {fmt(c)} | "
                     f"{c['wins']} / {c['losses']} | {word(c)} |")
    L += ["", "Context (means only, from raw10.json): "]
    for g, gname in GROUPS:
        sets = [v for v in res.values() if v["group"] == g]
        parts = [f"ML2DAC {np.mean([v['ML2DAC'] for v in sets]):.3f}"]
        for m in CONTEXT:
            vals = [v[m] for v in sets if v[m] is not None]
            parts.append(f"{m} {np.mean(vals):.3f}" if vals else f"{m} -")
        L.append(f"- {gname}: " + ", ".join(parts))
    L += ["", "## What ML2DAC chose (over all samples)", ""]
    for g, gname in GROUPS:
        ss = [s for v in res.values() if v["group"] == g for s in v["samples"]]
        L.append(f"- {gname}: CVI " + ", ".join(f"{k} {c}" for k, c in collections.Counter(s["cvi"] for s in ss).most_common())
                 + "; algorithm " + ", ".join(f"{k} {c}" for k, c in collections.Counter(s["algo"] for s in ss).most_common())
                 + f"; groups found, median {np.median([s.get('groups', 1) for s in ss]):.0f}")
    L += ["", "## Budget use and failures", "",
          f"- Wall time of the whole ML2DAC run: {wall / 60:.1f} min ({meta['parallel_jobs']} in parallel).",
          f"- Per sample: median {np.median(secs):.0f} s (max {secs.max():.0f} s), median {np.median(cpu):.0f} "
          f"CPU-seconds; trials done median {np.median(trials):.0f} of {pre['n_trials']}; {hit} of {len(ok)} "
          f"successful samples stopped at the {pre['time_limit']:.0f} s limit.",
          f"- Failures (scored as one group, ARI 0): {len(fails)} of {len(S)} samples."]
    L += [f"  - {n} seed {s}: {err}" for n, s, err in fails]
    L += ["", "## Per dataset (ARI)", "",
          "| Dataset | kind | n | groups | ML2DAC | ML2DAC chose (algorithm / CVI, 3 samples) | v5 | GMM + BIC | Leiden | Sphere |",
          "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for n, v in res.items():
        ch = "; ".join(f"{s['algo']}/{s['cvi']}" for s in v["samples"])
        L.append(f"| {n} | {'real' if v['group'] == 'real' else 'shape'} | {v['n']:,} | {v['true groups']} | "
                 f"{v['ML2DAC']:.3f} | {ch} | {v['PICKER v5']:.3f} | {v['GMM + BIC']:.3f} | {v['alone: LEIDEN']:.3f} | "
                 f"{v['alone: SPHERE']:.3f} |")
    open(MD, "w").write("\n".join(L) + "\n")
    json.dump({"exploratory": "not pre-registered; run after test 10's results were known", "meta": meta,
               "wall_seconds": wall, "comparisons": comp, "failures": fails, "datasets": res},
              open(JS, "w"), indent=1, default=str)
    print("\n".join(L), "\nML2DAC EVAL DONE", flush=True)


if __name__ == "__main__":
    main()

"""Second pre-registered test: analysis exactly as in final2/PREREGISTRATION.md. Writes final2/RESULTS.md.

Unit of analysis = FAMILY: datasets that are variants of one generator or one source (e.g. square1..square5,
disk-1000n..disk-6000n, the nine ELKI SNN sets) are averaged first, so near-copies do not count many times.
Paired bootstrap over families (4000 resamples, seed 0); "better" only if the whole 95% CI is above 0.
"""

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "zoom"))
from paired import boot_ci  # noqa: E402

W = "winner: big + ens-all + TTA (auto K)"
WK = "winner: big + ens-all + TTA (given K)"
HD = "HDBSCAN (default, min_cluster_size=10)"
HYP = [("H1", W, HD), ("H2", W, "GMM + BIC"), ("H3", W, "TabClustPFN auto K"), ("H4", W, "s1 + TTA (auto K)")]
REAL = ("uci__", "rdatasets__")  # + every cran__ set except the synthetic mclust cross


def family(name):
    n = name.split(" (")[0].split("__", 1)[-1].lower()
    if n.startswith("snn_"):
        return "elki snn"
    prev = None
    while prev != n:
        prev, n = n, re.sub(r"[-_]?\d+[nd]?$", "", n)
    return n


def is_real(name):
    return name.startswith(REAL) or (name.startswith("cran__") and "mclust" not in name)


def load_all():
    raw = json.load(open(os.path.join(HERE, "raw_t2_ours.json")))
    p = os.path.join(ROOT, "baselines", "raw_tabclustpfn_t2.json")
    if os.path.exists(p):
        for rec in json.load(open(p))["files"]:
            if rec["name"] in raw:
                for v, a in rec["ari"].items():
                    raw[rec["name"]][f"TabClustPFN {v}"] = float(np.mean(a))
    else:
        print("missing", p)
    return raw


def fam_scores(raw, names, meths):
    fams = sorted({family(n) for n in names})
    return fams, {m: np.array([np.mean([raw[n][m] for n in names if family(n) == f]) for f in fams]) for m in meths}


def table(raw, names, title, tests):
    meths = [m for m in raw[names[0]] if all(m in raw[n] for n in names)]
    fams, S = fam_scores(raw, names, meths)
    L = [f"\n### {title} ({len(names)} datasets, {len(fams)} families)\n", "| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |", "|---|---:|---:|"]
    for m in sorted(meths, key=lambda m: -S[m].mean()):
        b = m in (W, WK)
        L.append(f"| {'**' + m + '**' if b else m} | {S[m].mean():.3f} | {np.mean([raw[n][m] for n in names]):.3f} |")
    res = {}
    if tests:
        L += ["", "| Comparison | Difference [95% CI], families | Verdict |", "|---|---:|---|"]
        for hid, a, b in tests:
            if a not in S or b not in S:
                L.append(f"| {hid}: {a} vs {b} | missing | |")
                continue
            m, lo, hi = boot_ci(S[a] - S[b])
            v = "**better**" if lo > 0 else ("worse" if hi < 0 else "no significant difference")
            res[hid] = {"a": a, "b": b, "diff": m, "ci": [lo, hi], "verdict": v, "families": len(fams), "datasets": len(names)}
            L.append(f"| {hid}: {a} minus {b} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {v} |")
    return L, res


def main():
    raw = load_all()
    names = sorted(raw)
    L = ["# Second pre-registered test: results", "", "Plan, model and analysis fixed in final2/PREREGISTRATION.md before any run on this data.",
         "ARI on non-noise points, mean over 3 subsamples of <= 400 points; family-weighted means; paired bootstrap over families."]
    l, res = table(raw, names, "ALL 99 (primary)", HYP)
    L += l
    two = [n for n in names if n.endswith("(2-D)")]
    hi = [n for n in names if not n.endswith("(2-D)")]
    real = [n for n in names if is_real(n)]
    for title, ns in (("Real-world data only (secondary)", real), ("2-D (secondary)", two), ("3+ features (secondary)", hi)):
        if ns:
            L += table(raw, ns, title, [(h + "-sec", a, b) for h, a, b in HYP])[0]
    for src in ("barton", "sipu", "elki"):
        ns = [n for n in names if n.startswith(src + "__")]
        if ns:
            L += table(raw, ns, f"source: {src} (secondary)", [])[0]
    L += ["\n### Families\n", ", ".join(f"{f} ({sum(family(n) == f for n in names)})" for f in sorted({family(n) for n in names}))]
    L += ["\n### Per dataset: winner vs HDBSCAN vs s1 + TTA\n", "| Dataset | winner | HDBSCAN | s1 + TTA |", "|---|---:|---:|---:|"]
    L += [f"| {n} | {raw[n][W]:.3f} | {raw[n][HD]:.3f} | {raw[n]['s1 + TTA (auto K)']:.3f} |" for n in names]
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()

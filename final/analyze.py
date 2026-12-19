"""Final analysis, exactly as pre-registered (PREREGISTRATION.md). Writes final/RESULTS.md.

    ../.venv/bin/python analyze.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zoom"))
from paired import boot_ci  # noqa: E402

PRIMARY = "s1 + TTA (auto K)"
PRIMARY_K = "s1 + TTA (given K)"
GROUPS = ["real_untouched_gagolewski", "tabclustpfn_clean", "clusterpfn", "g2mg", "h2mg"]
POOLED = ["real_untouched_gagolewski", "tabclustpfn_clean", "clusterpfn"]
COMP = {"tabclustpfn": "TabClustPFN", "clusterpfn": "Cluster-PFN"}


def load(group):
    raw = json.load(open(os.path.join(HERE, f"raw_{group}_ours.json")))
    for c, label in COMP.items():
        p = os.path.join(HERE, "..", "baselines", f"raw_{c}_{group}.json")
        if not os.path.exists(p):
            print("missing", p)
            continue
        for rec in json.load(open(p))["files"]:
            if rec["name"] in raw:
                for v, a in rec["ari"].items():
                    raw[rec["name"]][f"{label} {v}"] = float(np.mean(a))
    return raw


def table(raw, names, title, tests):
    meths = [m for m in raw[names[0]] if all(m in raw[n] for n in names)]
    L = [f"\n### {title} ({len(names)} datasets)\n", "| Method | Mean ARI |", "|---|---:|"]
    for m in sorted(meths, key=lambda m: -np.mean([raw[n][m] for n in names])):
        v = np.mean([raw[n][m] for n in names])
        L.append(f"| {'**' + m + '**' if m in (PRIMARY, PRIMARY_K) else m} | {v:.3f} |")
    res = {}
    if tests:
        L += ["", "| Comparison | Difference [95% CI] | Verdict |", "|---|---:|---|"]
        for hid, a, b in tests:
            if a not in meths or b not in meths:
                L.append(f"| {hid}: {a} vs {b} | missing | |")
                continue
            d = np.array([raw[n][a] - raw[n][b] for n in names])
            m, lo, hi = boot_ci(d)
            verdict = "**better**" if lo > 0 else ("worse" if hi < 0 else "no significant difference")
            res[hid] = {"a": a, "b": b, "diff": m, "ci": [lo, hi], "verdict": verdict, "n": len(names)}
            L.append(f"| {hid}: {a} minus {b} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {verdict} |")
    return L, res


def main():
    raws = {g: load(g) for g in GROUPS}
    pooled = {}
    for g in POOLED:
        for n, rec in raws[g].items():
            if g == "tabclustpfn_clean" and n.startswith("iris "):
                continue  # same data as other/iris (pre-registered)
            pooled[f"{g}: {n}"] = rec
    names = sorted(pooled)
    L = ["# Final pre-registered results", "", "Model and tests fixed in PREREGISTRATION.md before any run on this data.",
         "ARI, mean over 3 subsamples then datasets; paired bootstrap 95% CI over datasets."]
    out = {}
    hd = "HDBSCAN (default, min_cluster_size=10)"
    l, r = table(pooled, names, "POOLED REAL (primary)", [
        ("H1", PRIMARY, hd),
        ("H3", PRIMARY, "Cluster-PFN auto K (hard)"),
        ("H4a", PRIMARY_K, "Spectral (given K)"),
        ("H4b", PRIMARY_K, "Genie (given K)"),
    ])
    L += l
    out.update(r)
    tc = sorted(raws["tabclustpfn_clean"])
    l, r = table(raws["tabclustpfn_clean"], tc, "TabClustPFN's own benchmark, clean subset", [("H2", PRIMARY, "TabClustPFN auto K")])
    L += l
    out.update(r)
    two = [n for n in names if n.endswith("(2-D)")]
    hi = [n for n in names if not n.endswith("(2-D)")]
    for title, ns in (("Pooled real, 2-D only (secondary)", two), ("Pooled real, 3+ features (secondary)", hi)):
        if ns:
            L += table(pooled, ns, title, [("vs HDBSCAN", PRIMARY, hd)])[0]
    for g in ("real_untouched_gagolewski", "clusterpfn", "g2mg", "h2mg"):
        ns = sorted(raws[g])
        L += table(raws[g], ns, f"{g} (secondary)", [("vs HDBSCAN", PRIMARY, hd)])[0]
    oc = os.path.join(HERE, "one_cluster.md")
    if os.path.exists(oc):
        L += ["\n### One-cluster capability test\n", open(oc).read()]
    L += ["\n### Per-dataset (pooled real): primary vs HDBSCAN\n", "| Dataset | s1 + TTA | HDBSCAN |", "|---|---:|---:|"]
    L += [f"| {n} | {pooled[n][PRIMARY]:.3f} | {pooled[n][hd]:.3f} |" for n in names]
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()

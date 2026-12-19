"""Overlap / leak check for testsets2 (no model is run, nothing is scored).

    cd testsets2 && OMP_NUM_THREADS=2 nice -n 15 ../.venv/bin/python overlap_check.py

Run after `fetch.py --keep-all` (all candidates on disk). Every candidate .npz is compared with everything this
project has already used:
  dev   ../realdata/data (71 Gagolewski sets)          test  ../testsets (gagolewski, tabclustpfn, clusterpfn)
  pool  ../realpool/cache (training pool, OpenML)      banned ../realpool/cache_banned
and with the other candidates (internal duplicates). Tests, after removing constant columns:
  name     normalised-name / alias match against all of the above and ../realpool/openml_keep.json;
  rows     identical rows (values sorted within a row, rounded to 2 dp), > 20% of the first 300 rows of one
           side found in the other (both directions; same d);
  zrows    the same after z-scoring every column (catches rescaled / shifted copies), > 50%, same d;
  cols     precise-value columns (values with > 2 decimals, compared at 4 dp; >= 20 such values): >= 90% of a
           column's values inside one column of the other set; >= half of that side's precise columns (and
           >= 1) matched (both directions). This is leak_check.py's test, made symmetric;
  near     (d <= 3 only) > 30% of one side's points have a point of the other within 0.005 (max-norm) and
           that is > 2x the rate after shifting by ~0.015 (catches subsets / copies stored at 2 dp, e.g. cdc);
  sizes    same n and the same multiset of cluster sizes (a hint only, never a drop on its own).
Verdict: any rows/zrows/cols hit against dev/test/pool/banned = drop. Name or size hints are reviewed by hand
in MANUAL below. Writes overlap.json (+ prints a log).
"""

import gzip
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
GROUPS = ["barton", "sipu", "elki", "synthetic", "real"]

# lower-case alias substrings for the name test (the candidate's own normalised name is always used too)
ALIAS = {
    "barton__s-set1": ["s1"], "barton__s-set2": ["s2"], "barton__3-spiral": ["spiral"],
    "barton__cluto-t4-8k": ["t48k"], "barton__cluto-t5-8k": ["t58k"], "barton__cluto-t7-10k": ["t710k"],
    "barton__cluto-t8-8k": ["t88k"], "barton__D31": ["d31"], "barton__R15": ["r15"],
    "cran__fcps_lsun3d": ["lsun"], "cran__swiss_banknote": ["banknote"], "rdatasets__olive": ["olive"],
    "rdatasets__diabetes_reaven_miller": ["diabetes"], "rdatasets__crabs": ["crab"],
    "uci__anuran_calls": ["anuran", "frog", "mfcc"], "uci__wifi_localization": ["wifi", "wireless", "indoor"],
    "uci__dry_bean": ["drybean", "bean"], "rdatasets__hawks": ["hawk"], "cran__flea": ["flea"],
    "cran__coffee": ["coffee"], "cran__mclust_cross": ["cross"], "elki__mouse": ["mouse"], "elki__pov": ["pov"],
}

# Hand decisions (after reading overlap_log.txt; the evidence is in README.md). They override the automatic verdict.
_NAME_ONLY = "name hint only; content tests find no shared points (different data)"
MANUAL = {
    # probable partial copies of used data that the automatic thresholds miss
    "barton__ds2c2sc13": ("drop", "probable source of testsets cdc__DS16: 56% of DS16 points have a ds2c2sc13 point "
                                  "within 0.005 (chance 33%), same bounding box"),
    "barton__dpb": ("drop", "contains 41% of the points of barton__dpc, which is testsets cdc__DS13/DS17"),
    # internal near-duplicates: keep one per family (drop if >= 50% of its points are exactly in a kept set)
    "barton__2d-4c": ("drop", "internal: 97% of its points are in barton__2d-10c (kept)"),
    "barton__DS-577": ("drop", "internal: all its points are in barton__DS-850 (kept)"),
    "barton__curves2": ("drop", "internal: shares 50% of points with barton__curves1 (kept)"),
    "barton__donut2": ("drop", "internal: shares 50% of points with barton__donut1 (kept)"),
    "barton__long2": ("drop", "internal: shares 90% of points with barton__long1 (kept)"),
    "barton__long3": ("drop", "internal: shares 70% of points with barton__long1 (kept)"),
    "barton__sizes1": ("drop", "internal: shares 70% of points with barton__square1 (kept)"),
    "barton__sizes2": ("drop", "internal: shares 66% of points with barton__sizes5 (kept)"),
    "barton__sizes3": ("drop", "internal: shares 80% of points with barton__sizes5 (kept)"),
    "barton__sizes4": ("drop", "internal: shares 92% of points with barton__sizes5 (kept)"),
    "barton__spiral": ("drop", "internal: all its points are in barton__spiralsquare (kept); name also = dev sipu spiral"),
    "elki__snn_10-relevant_10d": ("drop", "internal: identical to elki__snn_all-relevant_10d (families differ only "
                                          "after column 10)"),
    "elki__snn_all-dependent_10d": ("drop", "internal: identical to elki__snn_all-relevant_10d"),
    "elki__snn_10-dependent_10d": ("drop", "internal: identical to elki__snn_all-relevant_10d"),
    # name-only hints, checked and kept
    "barton__banana": ("keep", "name = pool OpenML 1460 banana, but different points (<= 0.6% near-matches after "
                               "raw / min-max / z-score scaling); same 'two bananas' design, so note as a doubt"),
    "barton__circle": ("keep", _NAME_ONLY + " (dev wut__circles)"),
    "barton__dense-disk-3000": ("keep", _NAME_ONLY + " (dev graves__dense)"),
    "barton__dense-disk-5000": ("keep", _NAME_ONLY + " (dev graves__dense)"),
    "barton__longsquare": ("keep", _NAME_ONLY + " (dev other__square); shares 39% of points with spiralsquare"),
    "barton__rings": ("keep", _NAME_ONLY + " (dev graves__ring)"),
    "barton__smile1": ("keep", _NAME_ONLY + " (dev wut__smile)"),
    "barton__smile2": ("keep", _NAME_ONLY + " (dev wut__smile); shares 25% of points with smile3"),
    "barton__smile3": ("keep", _NAME_ONLY + " (dev wut__smile)"),
    "barton__spiralsquare": ("keep", _NAME_ONLY + " (dev other__square, sipu__spiral)"),
    "barton__square1": ("keep", _NAME_ONLY + " (dev other__square)"),
    "barton__square2": ("keep", _NAME_ONLY + " (dev other__square)"),
    "barton__square3": ("keep", _NAME_ONLY + " (dev other__square)"),
    "barton__square4": ("keep", _NAME_ONLY + " (dev other__square)"),
    "barton__square5": ("keep", _NAME_ONLY + " (dev other__square)"),
    "cran__mclust_cross": ("keep", _NAME_ONLY + " (dev wut__cross)"),
    "cran__swiss_banknote": ("keep", "Swiss banknotes (Flury & Riedwyl 1988, 6 size measurements); not the UCI "
                                     "banknote-authentication wavelet data in the pool / TabClustPFN"),
    "rdatasets__diabetes_reaven_miller": ("keep", "Reaven & Miller (1979) chemical diabetes, 145 x 5; not the Pima "
                                                  "'diabetes' (OpenML 37) in the pool"),
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def prep(X):
    X = np.asarray(X, np.float64)
    X = np.nan_to_num(X, nan=-9999.0)
    return X[:, X.std(0) > 0] if X.shape[0] > 1 else X


def rowhash(R):
    """int64 hash of each row of an integer matrix."""
    h = np.zeros(len(R), np.uint64)
    for j in range(R.shape[1]):
        h = h * np.uint64(1000003) + R[:, j].astype(np.int64).view(np.uint64)
    return h


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def rows_sig(X, shift=0.0):
    R = np.round((np.sort(X, axis=1) + shift) * 100).astype(np.int64)
    return rowhash(R)


def precise_cols(X):
    out = []
    for j in range(X.shape[1]):
        v = np.unique(np.round(X[:, j], 4))
        v = v[np.abs(v * 100 - np.round(v * 100)) > 1e-6]
        v = np.unique(np.round(v * 1e4).astype(np.int64))
        out.append(v if len(v) >= 20 else None)
    return out


def sig(X, y=None):
    X = prep(X)
    Z = zscore(X)
    pc = [c for c in precise_cols(X) if c is not None]
    s = dict(d=X.shape[1], n=X.shape[0], rows=np.unique(rows_sig(X)), zrows=np.unique(rows_sig(Z)),
             X300=X[:300], Z300=Z[:300], pcols=pc, Xall=X if X.shape[1] <= 3 else None,
             punion=np.unique(np.concatenate(pc)) if pc else np.zeros(0, np.int64))
    if y is not None:
        y = np.asarray(y)
        s["sizes"] = (len(y), tuple(sorted(np.unique(y, return_counts=True)[1].tolist())))
    return s


def frac_in(a, sorted_b):
    if len(a) == 0 or len(sorted_b) == 0:
        return 0.0
    i = np.searchsorted(sorted_b, a)
    i[i == len(sorted_b)] = 0
    return float(np.mean(sorted_b[i] == a))


def cols_contained(A, B):
    """How many precise columns of A sit (>= 90%) inside some precise column of B. Chance control: the same
    column shifted by +-0.0007 (+-0.007 for 3-decimal data) must NOT also sit inside it (else B's column is just dense)."""
    m = 0
    for c in A["pcols"]:
        samp = c[:: max(1, len(c) // 32)]
        if frac_in(samp, B["punion"]) < 0.85:
            continue
        for bc in B["pcols"]:
            g = 70 if (c % 10 == 0).all() else 7  # 3-decimal data: shift by 0.007, else by 0.0007
            if frac_in(c, bc) >= 0.9 and (frac_in(c + g, bc) + frac_in(c - g, bc)) / 2 < 0.5:
                m += 1
                break
    return m


def row_frac(A, B, key, rows):
    """Share of A's first 300 rows found in B, and the same with every value shifted by +-0.013 (chance level:
    a shifted copy lands in a neighbouring 2-dp cell, so only local density makes it match)."""
    f0 = (frac_in(rows_sig(A[key], 0.013), B[rows]) + frac_in(rows_sig(A[key], -0.013), B[rows])) / 2
    return frac_in(rows_sig(A[key]), B[rows]), f0


def near_frac(A, B):
    """Low-d only: share of A's points with a point of B within 0.0051 (max-norm, i.e. equal after rounding to
    2 dp), and the same for A shifted by (+-0.013, +-0.017, ...) = chance level from local density."""
    from scipy.spatial import cKDTree
    t = cKDTree(B)
    f = float(np.mean(t.query(A, p=np.inf)[0] <= 0.0051))
    sh = np.array([0.013, 0.017, 0.011][: A.shape[1]])
    f0 = float(np.mean([np.mean(t.query(A + s_ * sh, p=np.inf)[0] <= 0.0051) for s_ in (1, -1)]))
    return f, f0


def content_hit(T, R):
    why = []
    if T["d"] == R["d"] <= 3:
        for A, B in [(T, R), (R, T)]:
            f, f0 = near_frac(A["Xall"], B["Xall"])
            if f > 0.3 and f > 2 * f0:
                why.append(f"near points ({f:.0%} within 0.005, chance {f0:.0%})")
                break
    if T["d"] == R["d"]:
        for key, rows, thr, label in [("X300", "rows", 0.2, "identical rows"), ("Z300", "zrows", 0.5, "z-scored rows")]:
            for A, B in [(T, R), (R, T)]:
                f, f0 = row_frac(A, B, key, rows)
                if f > thr and f0 < f / 3:
                    why.append(f"{label} ({f:.0%}, chance {f0:.0%})")
                    break
    if T["pcols"] and R["pcols"]:
        m = cols_contained(T, R)
        if m >= 1 and m >= 0.5 * len(T["pcols"]):
            why.append(f"{m}/{len(T['pcols'])} cand. columns inside ref")
        m = cols_contained(R, T)
        if m >= 1 and m >= 0.5 * len(R["pcols"]):
            why.append(f"{m}/{len(R['pcols'])} ref columns inside cand.")
    return "; ".join(why)


def load_refs():
    refs = {}
    keep = {r[0]: r[1] for r in json.load(open(os.path.join(ROOT, "realpool", "openml_keep.json")))}
    for kind, folder in [("pool", "cache"), ("banned", "cache_banned")]:
        p = os.path.join(ROOT, "realpool", folder)
        for f in sorted(os.listdir(p)):
            if f.endswith(".npz"):
                z = np.load(os.path.join(p, f), allow_pickle=True)
                nm = keep.get(int(f[:-4]), str(z["name"])) if f[:-4].isdigit() else str(z["name"])
                refs[f"{kind}:{f[:-4]} ({nm})"] = (nm, sig(z["X"], z["y"]))
    for kind, p in [("dev", os.path.join(ROOT, "realdata", "data")),
                    ("test", os.path.join(ROOT, "testsets", "gagolewski"))]:
        for f in sorted(os.listdir(p)):
            if f.endswith(".data.gz"):
                b = f[:-8]
                X = np.loadtxt(gzip.open(os.path.join(p, f)), ndmin=2)
                y = np.loadtxt(gzip.open(os.path.join(p, b + ".labels0.gz")), dtype=int)
                if len(X) > 10000:  # mnist 70k etc.: first 5000 rows are enough to find copies
                    X, y = X[:5000], None
                refs[f"{kind}:{b}"] = (b.split("__")[-1], sig(X, y))
    for grp in ("tabclustpfn", "clusterpfn"):
        p = os.path.join(ROOT, "testsets", grp)
        for f in sorted(os.listdir(p)):
            if f.endswith(".npz"):
                z = np.load(os.path.join(p, f), allow_pickle=True)
                y = z["y"] if (z["y"] >= 0).all() else None
                refs[f"test:{grp}/{f[:-4]}"] = (f[:-4], sig(z["X"], y))
    # names only (no data): every OpenML name in the pool list
    names = {f"poolname:{i} ({n})": n for i, n in keep.items()}
    return refs, names


def load_cands():
    out = {}
    for g in GROUPS:
        p = os.path.join(HERE, g)
        if not os.path.isdir(p):
            continue
        for f in sorted(os.listdir(p)):
            if f.endswith(".npz"):
                z = np.load(os.path.join(p, f), allow_pickle=True)
                y = z["y"]
                out[f[:-4]] = dict(group=g, n=len(y), d=int(z["X"].shape[1]), sig=sig(z["X"], y[y >= 0]),
                                   K=int(len(np.unique(y[y >= 0]))), noise=int((y < 0).sum()))
                out[f[:-4]]["sig"]["sizes"] = (len(y), tuple(sorted(np.unique(y, return_counts=True)[1].tolist())))
    return out


def name_hit(cand, refname):
    core = norm(cand.split("__", 1)[1])
    rn = norm(refname.split("__")[-1])
    keys = {core} | {norm(a) for a in ALIAS.get(cand, [])}
    for k in keys:
        if k == rn or (len(k) >= 4 and len(rn) >= 4 and (k in rn or rn in k)):
            return True
    return False


def main():
    refs, poolnames = load_refs()
    print(f"{len(refs)} reference sets with data, {len(poolnames)} pool names")
    cands = load_cands()
    print(f"{len(cands)} candidates")
    report = []
    for c, info in cands.items():
        T = info["sig"]
        r = dict(name=c, group=info["group"], n=info["n"], d=info["d"], K=info["K"], noise=info["noise"],
                 name_hits=[], size_hits=[], content_hits=[], internal_hits=[])
        for k, (rn, R) in refs.items():
            if name_hit(c, rn):
                r["name_hits"].append(k)
            if "sizes" in R and R["sizes"] == T["sizes"]:
                r["size_hits"].append(k)
            why = content_hit(T, R)
            if why:
                r["content_hits"].append(f"{k}: {why}")
        r["name_hits"] += [k for k, n in poolnames.items() if name_hit(c, n)]
        for c2, info2 in cands.items():
            if c2 != c:
                why = content_hit(T, info2["sig"])
                if why:
                    r["internal_hits"].append(f"{c2}: {why}")
                if info2["sig"]["sizes"] == T["sizes"] and info2["sig"]["d"] == T["d"]:
                    r["size_hits"].append(f"cand:{c2}")
        r["auto"] = "drop" if r["content_hits"] else "review" if r["name_hits"] else "keep"
        if c in MANUAL:
            r["verdict"], r["reason"] = MANUAL[c]
        elif r["content_hits"]:
            r["verdict"], r["reason"] = "drop", "content match with used data"
        elif r["name_hits"]:
            r["verdict"], r["reason"] = "review", "name hint only"
        else:
            r["verdict"], r["reason"] = "keep", "no overlap found"
        report.append(r)
        flag = r["verdict"] != "keep" or r["internal_hits"]
        print(("!! " if flag else "   ") + f"{c:42s} {r['verdict']:6s} n={r['n']} d={r['d']} K={r['K']}",
              "| content:", r["content_hits"][:3], "| name:", r["name_hits"][:4],
              "| size:", r["size_hits"][:3], "| internal:", r["internal_hits"][:3], flush=True)
    summary = defaultdict(int)
    for r in report:
        summary[r["verdict"]] += 1
    json.dump(dict(summary=summary, candidates=report), open(os.path.join(HERE, "overlap.json"), "w"), indent=1)
    print(dict(summary))


if __name__ == "__main__":
    main()

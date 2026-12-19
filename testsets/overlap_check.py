"""Overlap / leak check for the frozen test sets (no model is run, nothing is scored).

    OMP_NUM_THREADS=2 nice -n 15 ../.venv/bin/python overlap_check.py

For every dataset in tabclustpfn/, clusterpfn/ and the non-synthetic part of gagolewski/ (mnist, iris*):
  * by OpenML id: is the same id in ../realpool/cache (training pool) or ../realpool/cache_banned?
  * by name: alias match against training-pool names (../realpool/openml_keep.json) and the 71 dev sets;
  * by content: the two tests from ../realpool/leak_check.py (identical sorted rows at 2 dp, or >= half of
    the precise columns matching), against the pool cache and against the dev sets in ../realdata/data.
Writes overlap.json next to this file.
"""

import gzip
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
POOL = os.path.join(ROOT, "realpool", "cache")
BANNED = os.path.join(ROOT, "realpool", "cache_banned")
DEV = os.path.join(ROOT, "realdata", "data")

# underlying-dataset aliases (lower-case substrings) used for the name check
ALIAS = {
    "openml-16": ["mfeat-karhunen"], "openml-18": ["mfeat-morphological"], "openml-22": ["mfeat-zernike"],
    "banknote": ["banknote"], "biodeg": ["biodeg"], "breast": ["breast-cancer", "breast"],
    "glass": ["glass"], "heart": ["heart"], "iono": ["ionosphere", "iono"], "iris": ["iris"],
    "landsat": ["landsat", "satimage", "satellite"], "pima": ["diabetes", "pima"], "seeds": ["seeds"],
    "segment": ["segment", "statlog"], "spambase": ["spambase"], "thyroid": ["thyroid"],
    "vehicle": ["vehicle"], "vote": ["vote"], "wine": ["wine"], "wisc": ["breast-w", "wisc", "breast"],
    "zoo": ["zoo"], "haberman": ["haberman"], "ecoli": ["ecoli"], "wdbc": ["wdbc", "breast"],
    "dermatology": ["dermatology"],
    "openml-51": ["heart-h", "heart"], "openml-53": ["heart-statlog", "heart", "statlog"],
    "openml-481": ["biomed"], "openml-694": ["diggle_table_a2"], "openml-721": ["pwlinear"],
    "openml-733": ["machine_cpu"], "openml-756": ["autoprice"], "openml-796": ["cpu"],
    "openml-820": ["chatfield_4"], "openml-840": ["autohorse"], "openml-854": ["fishcatch"],
    "openml-1063": ["kc2"], "openml-1495": ["qualitative-bankruptcy"], "openml-1510": ["wdbc", "breast"],
    "openml-1523": ["vertebra-column"], "openml-40496": ["led-display"], "openml-40705": ["tokyo1"],
    "openml-42585": ["penguins"], "openml-40981": ["australian"],
    "rna": ["tcga", "rna", "gene"], "gls1": ["gwas"], "gls2": ["gwas"], "gls3": ["gwas"],
    "old_faithful": ["faithful"],
    "mnist__digits10k": ["mnist"], "mnist__digits70k": ["mnist"], "mnist__fashion10k": ["fashion"],
    "mnist__fashion70k": ["fashion"], "other__iris": ["iris"], "other__iris5": ["iris"],
}


def precise(col):
    v = np.unique(np.round(col.astype(np.float64), 4))
    v = v[np.abs(v * 100 - np.round(v * 100)) > 1e-6]
    return set(v.tolist())


def prep(X):
    X = np.asarray(X, np.float64)
    X = X[:, np.nanstd(X, 0) > 0] if X.shape[0] > 1 else X
    return np.nan_to_num(X, nan=-9999.0)


def sig(X):
    return dict(rows=set(map(tuple, np.round(np.sort(X, axis=1), 2))),
                cols=[precise(X[:, j]) for j in range(X.shape[1])], d=X.shape[1])


def content_hit(X, ref):
    Xs = X[:300]
    if X.shape[1] == ref["d"] and np.mean([tuple(r) in ref["rows"] for r in np.round(np.sort(Xs, axis=1), 2)]) > 0.2:
        return "identical rows"
    pc = [c for c in (precise(X[:, j]) for j in range(X.shape[1])) if len(c) >= 20]
    if pc:
        m = sum(any(len(c & bc) >= 0.9 * len(c) for bc in ref["cols"]) for c in pc)
        if m >= 1 and m >= 0.5 * len(pc):
            return f"{m}/{len(pc)} matching columns"
    return None


def load_tests():
    out = []
    for grp in ("tabclustpfn", "clusterpfn"):
        for f in sorted(os.listdir(os.path.join(HERE, grp))):
            if f.endswith(".npz"):
                d = np.load(os.path.join(HERE, grp, f), allow_pickle=True)
                oid = int(d["openml_id"]) if "openml_id" in d else -1
                out.append((grp, f[:-4], d["X"], oid))
    g = os.path.join(HERE, "gagolewski")
    for f in sorted(os.listdir(g)):
        if f.endswith(".data.gz") and (f.startswith("mnist__") or f.startswith("other__iris")):
            X = np.loadtxt(gzip.open(os.path.join(g, f)), ndmin=2)
            if X.shape[0] > 10000:
                X = X[:5000]  # first 5000 rows are enough to find copies (pool keeps <= 5000 rows)
            out.append(("gagolewski", f[:-8], X, -1))
    return out


def main():
    keep = {r[0]: r[1] for r in json.load(open(os.path.join(ROOT, "realpool", "openml_keep.json")))}
    pool_ids = {int(f[:-4]) for f in os.listdir(POOL) if f.endswith(".npz")}
    banned_ids = {int(f[:-4]) for f in os.listdir(BANNED) if f.endswith(".npz")}
    dev_names = sorted({f.split(".")[0] for f in os.listdir(DEV) if f.endswith(".data.gz")})
    tests = load_tests()

    refs = {}
    for f in sorted(os.listdir(POOL)):
        if f.endswith(".npz"):
            d = np.load(os.path.join(POOL, f), allow_pickle=True)
            refs[f"pool:{f[:-4]} ({keep.get(int(f[:-4]), '?')})"] = sig(prep(d["X"]))
    for f in dev_names:
        refs[f"dev:{f}"] = sig(prep(np.loadtxt(gzip.open(os.path.join(DEV, f + ".data.gz")), ndmin=2)))

    report = []
    for grp, name, X, oid in tests:
        al = ALIAS.get(name, [name.lower()])
        r = dict(group=grp, name=name, openml_id=oid,
                 id_in_pool=oid in pool_ids, id_in_banned=oid in banned_ids,
                 name_hits_pool=sorted({f"{i}:{n}" for i, n in keep.items() if i in pool_ids
                                        and any(a in n.lower() for a in al)}),
                 name_hits_dev=[n for n in dev_names if any(re.search(re.escape(a), n.lower()) for a in al)],
                 content_hits=[])
        Xp = prep(X)
        for k, ref in refs.items():
            why = content_hit(Xp, ref)
            if why:
                r["content_hits"].append(f"{k}: {why}")
        report.append(r)
        flag = r["id_in_pool"] or r["name_hits_pool"] or r["name_hits_dev"] or r["content_hits"]
        print(("!! " if flag else "   ") + f"{grp}/{name}", r["id_in_pool"] and "ID-IN-POOL" or "",
              r["name_hits_pool"], r["name_hits_dev"], r["content_hits"])
    json.dump(report, open(os.path.join(HERE, "overlap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Is any TEST benchmark dataset hiding in the training pool under another name?

Two checks against every higher-dimensional benchmark set (the 2-D ones have no OpenML copies; the
name ban in fetch.py covers them too):
  1. identical rows (constant columns removed on both sides, values sorted within each row);
  2. matching columns: only PRECISE values count (more than 2 decimals, compared at 4 decimals),
     so chance collisions are negligible. A pool column with >= 20 precise values "matches" a benchmark
     column holding >= 90% of them; >= half its precise columns (and >= 1) matching = a copy with
     columns dropped or reordered.
Exit code 1 if anything is found. Run before every training run:

    ../.venv/bin/python leak_check.py            # scan cache/
    ../.venv/bin/python leak_check.py cache_banned   # control: must find the known copies
"""

import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "realdata", "data")


def load_bench():
    out = {}
    for f in sorted(os.listdir(BENCH)):
        if f.endswith(".data.gz"):
            b = np.loadtxt(gzip.open(os.path.join(BENCH, f)), ndmin=2)
            if b.shape[1] > 2:
                out[f.replace(".data.gz", "")] = b[:, b.std(0) > 0]
    return out


def precise(col):
    v = np.unique(np.round(col.astype(np.float64), 4))  # files store different numbers of decimals
    v = v[np.abs(v * 100 - np.round(v * 100)) > 1e-6]  # drop integers and 1-2 decimal values (collide by chance)
    return set(v.tolist())


DENSE = 0.02   # share of all possible 4-decimal values in a column's range that it holds


def not_dense(c):
    """Dec 21 fix: a column holding a big share of all 4-decimal values in its range (e.g. 58,000 continuous rows)
    'contains' almost any small column by chance, so it cannot be evidence of a copy."""
    return bool(c) and len(c) / ((max(c) - min(c)) * 1e4 + 1) <= DENSE


def check_table(X, folder):
    """A NEW table X (any size) against every table in folder (Dec 21, used from test 9 on). Same two tests as scan(),
    with the false positives of tests 7-8 removed: dense columns ignored; a copy needs >= 2 matching precise columns
    (and >= half of the pool table's), or its only precise column with >= 100 values; identical rows only for >= 3
    columns (2-D rows collide at 2 decimals). -> list of hit descriptions."""
    b = X[:, X.std(0) > 0].astype(np.float64)
    rows = set(map(tuple, np.round(np.sort(b, axis=1), 2))) if b.shape[1] >= 3 else set()
    cols = [c for c in (precise(b[:, j]) for j in range(b.shape[1])) if not_dense(c)]
    hits = []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz"):
            continue
        d = np.load(os.path.join(folder, f), allow_pickle=True)
        P = d["X"].astype(float)
        P = P[:, P.std(0) > 0]
        pc = [c for c in (precise(P[:, j]) for j in range(P.shape[1])) if len(c) >= 20]
        why = None
        if rows and P.shape[1] == b.shape[1] and np.mean([tuple(r) in rows for r in np.round(np.sort(P[:300], axis=1), 2)]) > 0.2:
            why = "identical rows"
        elif pc and cols:
            m = sum(any(len(c & bc) >= 0.9 * len(c) for bc in cols) for c in pc)
            if (m >= 2 and m >= 0.5 * len(pc)) or (len(pc) == 1 and m == 1 and len(pc[0]) >= 100):
                why = f"{m}/{len(pc)} matching columns"
        if why:
            hits.append(f"{f} ({d['name']}): {why}")
    return hits


def scan(folder):
    bench = load_bench()
    rows = {k: set(map(tuple, np.round(np.sort(b, axis=1), 2))) for k, b in bench.items()}
    cols = {k: [precise(b[:, j]) for j in range(b.shape[1])] for k, b in bench.items()}
    hits = []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npz"):
            continue
        d = np.load(os.path.join(folder, f), allow_pickle=True)
        X, name = d["X"].astype(float), str(d["name"])
        Xs = X[:300]
        pc = [precise(X[:, j]) for j in range(X.shape[1])]
        pc = [c for c in pc if len(c) >= 20]
        for k, b in bench.items():
            why = None
            if X.shape[1] == b.shape[1] and np.mean([tuple(r) in rows[k] for r in np.round(np.sort(Xs, axis=1), 2)]) > 0.2:
                why = "identical rows"
            elif pc:
                m = sum(any(len(c & bc) >= 0.9 * len(c) for bc in cols[k]) for c in pc)
                if m >= 1 and m >= 0.5 * len(pc):
                    why = f"{m}/{len(pc)} matching columns"
            if why:
                hits.append((f, name, X.shape, k, why))
    return hits


if __name__ == "__main__":
    folder = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "cache")
    hits = scan(folder)
    for h in hits:
        print("LEAK?", h)
    print(f"{len(hits)} suspected benchmark copies in {os.path.basename(folder)}")
    sys.exit(1 if hits and os.path.basename(folder) == "cache" else 0)

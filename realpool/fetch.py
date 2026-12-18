"""Download real labeled datasets from OpenML to use as TRAINING puzzles
(each class = a cluster). Every dataset in our TEST set is excluded by name, plus
anything with a related name (e.g. all wine / breast-cancer variants).

    ../.venv/bin/python fetch.py 150
Saves cache/<openml id>.npz with X (numeric features, <= 5000 rows) and y (class ids).
"""

import io
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import arff

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
BAN = ["wine", "breast", "wdbc", "ecoli", "glass", "yeast", "sonar", "ionosphere", "statlog", "satimage", "landsat", "iris",
       "hepta", "atom", "chainlink", "tetra", "lsun", "target", "engytime", "wingnut", "twodiamond",
       # 2-D benchmark sets too (sipu / wut / graves / chameleon), in case any are on OpenML
       "aggregation", "compound", "pathbased", "flame", "jain", "spiral", "r15", "d31", "unbalance", "chameleon",
       "labirynth", "olympic", "tabclustpfn", "wisc", "iono", "segment", "trapped", "twosplashes", "zigzag", "parabolic", "fuzzyx", "smile", "hdbscan"]


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch(did):
    out = os.path.join(CACHE, f"{did}.npz")
    if os.path.exists(out):
        return did, "cached"
    try:
        desc = json.loads(get(f"https://www.openml.org/api/v1/json/data/{did}"))["data_set_description"]
        name = desc["name"].lower()
        if any(b in name for b in BAN):
            return did, "banned"
        target = desc.get("default_target_attribute")
        if not target:
            return did, "no target"
        if desc.get("parquet_url"):  # modern format first (the ARFF reader can't parse some files)
            import pandas as pd

            df = pd.read_parquet(io.BytesIO(get(desc["parquet_url"], timeout=180)))
            if target not in df.columns:
                return did, "no target"
            num = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
            if len(num) < 2:
                return did, "too few numeric"
            X = df[num].to_numpy(float)
            yraw = df[target].astype(str).to_numpy()
        else:
            raw = get(f"https://www.openml.org/data/v1/download/{desc['file_id']}", timeout=180).decode("utf-8", "replace")
            data, meta = arff.loadarff(io.StringIO(raw))
            if target not in meta.names():
                return did, "no target"
            cols = [c for c in meta.names() if c != target and meta[c][0] == "numeric"]
            if len(cols) < 2:
                return did, "too few numeric"
            X = np.stack([np.asarray(data[c], float) for c in cols], 1)
            yraw = np.asarray(data[target])
        _, y = np.unique(yraw, return_inverse=True)
        ok = np.isfinite(X).all(1)
        X, y = X[ok], y[ok]
        if len(X) > 5000:
            idx = np.random.default_rng(did).choice(len(X), 5000, replace=False)
            X, y = X[idx], y[idx]
        keep = X.std(0) > 0
        X = X[:, keep]
        if X.shape[1] < 2 or len(np.unique(y)) < 2:
            return did, "degenerate"
        np.savez_compressed(out, X=X.astype(np.float32), y=y.astype(np.int16), name=desc["name"])
        return did, f"ok {desc['name']} {X.shape} {len(np.unique(y))} classes"
    except Exception as e:  # skip anything odd
        return did, f"skip ({type(e).__name__})"


if __name__ == "__main__":
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    keep = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "openml_keep.json")))
    ids = [t[0] for t in keep]
    got = 0
    with ThreadPoolExecutor(4) as ex:
        for did, msg in ex.map(fetch, ids[: int(want * 1.6)]):
            if msg.startswith("ok") or msg == "cached":
                got += 1
            print(did, msg, flush=True)
            if got >= want:
                break
    print("datasets in pool:", len([f for f in os.listdir(CACHE) if f.endswith(".npz")]))

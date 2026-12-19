"""Download TabClustPFN's 44-dataset real-world benchmark (arXiv 2601.21656, App. C.1, Tables 10-11).

    ../../.venv/bin/python fetch.py

Sources, in order of preference:
  1. The authors' own uploads on OpenML (names TabClustPFN-*, ids 48185-48205): these are their exact
     evaluation copies (already subsampled to 1000 rows where the paper subsampled; target `reference_label`).
  2. The 19 OpenML-ID datasets with N <= 1000 that they did not re-upload: the original OpenML dataset
     (default target attribute), all rows.
  3. The 4 UCI-collection datasets they did not re-upload (haberman, ecoli, wdbc, dermatology): the ARFF
     file from github.com/milaan9/Clustering-Datasets ("01. UCI"), the collection the paper cites [24].

Each <name>.npz holds:
  X float32 (n, d)  raw feature values (NO standardisation); categorical columns ordinal-coded 0..c-1,
                    missing values left as NaN
  y int64 (n,)      class labels 0..K-1 (the reference partition)
  name              str
  cat_mask bool (d,) True for categorical columns
  feature_names, source (URL), openml_id (int, -1 if none), group ("openml" / "uci")
No model is run and nothing is scored here.
"""

import io
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OML = "https://www.openml.org/api/v1/json/data/"

# (paper name, group, source spec)
UPLOADS = {  # TabClustPFN-* OpenML uploads by the authors
    "openml-16": 48185, "openml-18": 48186, "openml-22": 48187,
    "banknote": 48188, "biodeg": 48189, "breast": 48190, "glass": 48191, "heart": 48192, "iono": 48193,
    "iris": 48194, "landsat": 48195, "pima": 48196, "seeds": 48197, "segment": 48198, "spambase": 48199,
    "thyroid": 48200, "vehicle": 48201, "vote": 48202, "wine": 48203, "wisc": 48204, "zoo": 48205,
}
OPENML_ORIG = [51, 53, 481, 694, 721, 733, 756, 796, 820, 840, 854, 1063, 1495, 1510, 1523, 40496, 40705,
               42585, 40981]
MILAAN = "https://raw.githubusercontent.com/milaan9/Clustering-Datasets/master/01.%20UCI/"
UCI_GITHUB = {"haberman": "haberman.arff", "ecoli": "ecoli.arff", "wdbc": "wdbc.arff",
              "dermatology": "dermatology.arff"}


def get(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "testsets-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_arff(text):
    """Minimal ARFF reader (numeric / nominal / string attributes, '?' = missing)."""
    names, kinds, rows, in_data = [], [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if not in_data:
            if low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", s, re.I)
                names.append(m.group(1).strip("'\""))
                t = m.group(2).strip()
                kinds.append("nominal" if t.startswith("{") else t.lower())
            elif low.startswith("@data"):
                in_data = True
            continue
        rows.append([v.strip().strip("'\"") for v in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", s)])
    df = pd.DataFrame(rows, columns=names)
    df = df.replace("?", np.nan)
    for c, k in zip(names, kinds):
        if k in ("numeric", "real", "integer"):
            df[c] = pd.to_numeric(df[c])
        else:
            df[c] = df[c].astype("category")
    return df


def to_arrays(df, target):
    y_raw = df[target]
    Xdf = df.drop(columns=[target])
    keep = y_raw.notna()
    Xdf, y_raw = Xdf[keep], y_raw[keep]
    cols, cat = [], []
    for c in Xdf.columns:
        s = Xdf[c]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(float)
        if pd.api.types.is_numeric_dtype(s):
            cols.append(s.astype(float).to_numpy())
            cat.append(False)
        else:
            codes = pd.Categorical(s.astype("object").where(s.notna(), None)).codes.astype(float)
            codes[codes < 0] = np.nan
            cols.append(codes)
            cat.append(True)
    X = np.stack(cols, 1).astype(np.float32)
    y = pd.factorize(y_raw.astype(str), sort=True)[0].astype(np.int64)
    return X, y, np.array(cat), np.array([str(c) for c in Xdf.columns])


def openml_frame(did):
    desc = json.loads(get(OML + str(did)))["data_set_description"]
    if desc.get("parquet_url"):
        try:
            return desc, pd.read_parquet(io.BytesIO(get(desc["parquet_url"])))
        except Exception as e:  # noqa: BLE001
            print("  parquet failed", did, e)
    return desc, parse_arff(get(desc["url"]).decode("utf-8", "replace"))


def save(name, X, y, cat, feats, source, oid, group):
    np.savez_compressed(os.path.join(HERE, f"{name}.npz"), X=X, y=y, name=name, cat_mask=cat,
                        feature_names=feats, source=source, openml_id=oid, group=group)
    nan = int(np.isnan(X).sum())
    print(f"{name:28s} n={X.shape[0]:5d} d={X.shape[1]:3d} K={len(np.unique(y)):2d} cat={int(cat.sum()):2d} nan={nan}")
    return dict(name=name, group=group, n=int(X.shape[0]), d=int(X.shape[1]), K=int(len(np.unique(y))),
                n_categorical=int(cat.sum()), n_missing=nan, openml_id=int(oid), source=source)


def main():
    meta = []
    for name, did in UPLOADS.items():
        desc, df = openml_frame(did)
        X, y, cat, feats = to_arrays(df, desc["default_target_attribute"])
        grp = "openml" if name.startswith("openml-") else "uci"
        meta.append(save(name if grp == "uci" else f"openml-{name.split('-')[1]}", X, y, cat, feats,
                         f"https://www.openml.org/d/{did} ({desc['name']})", did, grp))
    for did in OPENML_ORIG:
        desc, df = openml_frame(did)
        tgt = desc["default_target_attribute"].split(",")[0]
        X, y, cat, feats = to_arrays(df, tgt)
        meta.append(save(f"openml-{did}", X, y, cat, feats, f"https://www.openml.org/d/{did} ({desc['name']})",
                         did, "openml"))
        meta[-1]["openml_name"] = desc["name"]
    for name, f in UCI_GITHUB.items():
        df = parse_arff(get(MILAAN + f).decode("utf-8", "replace"))
        # target = the attribute named "class" (wdbc keeps IDNumber as a feature: the paper's d=31 counts it)
        tgt = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
        X, y, cat, feats = to_arrays(df, tgt)
        meta.append(save(name, X, y, cat, feats, MILAAN + f, -1, "uci"))
    json.dump(meta, open(os.path.join(HERE, "manifest.json"), "w"), indent=1)
    print(len(meta), "datasets")


if __name__ == "__main__":
    main()

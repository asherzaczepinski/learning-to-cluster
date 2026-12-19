"""Cluster-PFN's real-data evaluation sets (arXiv 2510.24318, Sec. 4-5 / App. E.5; repo
github.com/pbhaskaran/Cluster-PFN, notebooks/experiments_missingness/missingness_vs_performance.ipynb).

    ../../.venv/bin/python fetch.py

Copies the CSVs shipped in ../../baselines/Cluster-PFN/datasets (the authors' copies) and Old Faithful
(the URL their demo notebook reads) into <name>.npz with
  X float32 raw features (NO PCA / MinMax applied; see README for their preprocessing)
  y int64 labels 0..K-1 (-1 everywhere for old_faithful: it has no ground truth)
  name, feature_names, source
No model is run and nothing is scored here.
"""
import io
import os
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "baselines", "Cluster-PFN", "datasets")
GH = "https://github.com/pbhaskaran/Cluster-PFN/blob/master/datasets/"


def save(name, X, y, feats, source):
    X = np.asarray(X, np.float32)
    np.savez_compressed(os.path.join(HERE, f"{name}.npz"), X=X, y=np.asarray(y, np.int64), name=name,
                        feature_names=np.array(feats), source=source)
    k = len(np.unique(y[y >= 0])) if (y >= 0).any() else 0
    print(f"{name:14s} n={X.shape[0]:4d} d={X.shape[1]:3d} K={k}")


rna = pd.read_csv(os.path.join(REPO, "data_top_20_RNA.csv"), index_col=0)
lab = pd.read_csv(os.path.join(REPO, "labels_RNA.csv"), index_col=0)
assert (rna.index == lab.index).all() or len(rna) == len(lab)
y = pd.factorize(lab["Class"], sort=True)[0]
save("rna", rna.to_numpy(), y, list(rna.columns), GH + "data_top_20_RNA.csv + labels_RNA.csv")
for i in (1, 2, 3):
    df = pd.read_csv(os.path.join(REPO, f"GWAS_cl_data{i}.csv"), index_col=0)
    y = pd.factorize(df["Cluster"], sort=True)[0]
    X = df.drop(columns=["Cluster", "entropy"])
    save(f"gls{i}", X.to_numpy(), y, list(X.columns), GH + f"GWAS_cl_data{i}.csv")
url = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/faithful.csv"
f = pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()), index_col=0)
save("old_faithful", f.to_numpy(), -np.ones(len(f), np.int64), list(f.columns), url)

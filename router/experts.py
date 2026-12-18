"""The classic algorithms the router can call on ("experts").

Each expert clusters the whole dataset; we keep its co-assignment matrix
C[i, j] = 1 if it put points i and j in the same cluster (noise joins nobody).
The router then decides, point by point, which experts to trust.
"""

import warnings

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering

warnings.filterwarnings("ignore")

EXPERTS = [
    "k-means K=2",
    "k-means K=3",
    "k-means K=4",
    "k-means K=5",
    "k-means K=6",
    "k-means K=8",
    "HDBSCAN fine",
    "HDBSCAN coarse",
    "Spectral K=2",
    "Spectral K=3",
    "Spectral K=4",
]


def run_all(x):
    """x [n, 2] -> labels [n_experts, n] (-1 = noise)."""
    n = len(x)
    out = []
    for k in (2, 3, 4, 5, 6, 8):
        out.append(KMeans(k, n_init=2, random_state=0).fit_predict(x))
    out.append(HDBSCAN(min_cluster_size=max(5, n // 50)).fit_predict(x))
    out.append(HDBSCAN(min_cluster_size=max(10, n // 12)).fit_predict(x))
    for k in (2, 3, 4):
        try:
            out.append(SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x))
        except Exception:
            out.append(KMeans(k, n_init=2, random_state=0).fit_predict(x))
    return np.stack(out).astype(np.int16)


def coassign(labels):
    """labels [A, n] -> co-assignment [A, n, n] float32."""
    L = labels.astype(np.int32)
    same = (L[:, :, None] == L[:, None, :]) & (L[:, :, None] >= 0)
    return same.astype(np.float32)

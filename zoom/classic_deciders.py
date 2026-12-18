"""Classic "should this group be split?" rules, for the ablation.
Each returns (split?, score)."""

import diptest
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import anderson
from sklearn.cluster import KMeans


def dip_main_direction(x, alpha=0.01):
    xc = x - x.mean(0)
    v = np.linalg.svd(xc, full_matrices=False)[2][0]
    p = diptest.diptest(xc @ v)[1]
    return p < alpha, float(p)


def dip_distances(x, alpha=0.01):
    p = diptest.diptest(pdist(x))[1]
    return p < alpha, float(p)


def gmeans_ad(x):
    """G-means (Hamerly & Elkan 2003): split with 2-means, project onto the line
    between the two centers, Anderson-Darling normality test (alpha = 0.0001)."""
    km = KMeans(2, n_init=2, random_state=0).fit(x)
    v = km.cluster_centers_[0] - km.cluster_centers_[1]
    if np.linalg.norm(v) < 1e-12:
        return False, 0.0
    proj = (x - x.mean(0)) @ v / (v @ v)
    proj = (proj - proj.mean()) / (proj.std() + 1e-12)
    res = anderson(proj, dist="norm")
    stat = res.statistic * (1 + 4 / len(x) - 25 / len(x) ** 2)  # G-means' small-sample correction
    return stat > 1.8692, float(stat)  # critical value at alpha = 0.0001 from the G-means paper


DECIDERS = {"Dip test, main direction": dip_main_direction, "Dip test, distances": dip_distances, "G-means (Anderson-Darling)": gmeans_ad}

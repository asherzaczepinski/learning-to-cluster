"""Classic ways to answer "does this data have clusters at all?".

Each function returns True when it says "yes, there is cluster structure".
"""

import diptest
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

ALPHA = 0.05


def dip_pca(x):
    """Hartigan's dip test of unimodality on the first principal component
    (the default in Adolfsson et al.'s clusterability package)."""
    xc = x - x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    _, p = diptest.diptest(xc @ vt[0])
    return p < ALPHA


def dip_dist(x):
    """Dip test on all pairwise distances ("dip-dist" reduction)."""
    _, p = diptest.diptest(pdist(x))
    return p < ALPHA


def hopkins(x, r=None, m_frac=0.1, thresh=0.75):
    """Hopkins statistic: compares nearest-neighbor distances of real points to
    those of uniform random points. Near 0.5 = random, near 1 = clustered."""
    r = r or np.random.default_rng(0)
    n = len(x)
    m = max(10, int(m_frac * n))
    nn = NearestNeighbors(n_neighbors=2).fit(x)
    idx = r.choice(n, m, replace=False)
    w = nn.kneighbors(x[idx], 2)[0][:, 1]
    u = nn.kneighbors(r.uniform(x.min(0), x.max(0), (m, 2)), 1)[0][:, 0]
    h = u.sum() / (u.sum() + w.sum())
    return h > thresh


def gmm_bic(x, kmax=6):
    """Fit Gaussian mixtures with 1..kmax components; 'clusters' if BIC prefers more than one."""
    x = x.astype(np.float64)
    bics = []
    for k in range(1, kmax + 1):
        try:
            bics.append(GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x).bic(x))
        except ValueError:
            bics.append(np.inf)
    return int(np.argmin(bics)) + 1 > 1


def gap(x, kmax=6, B=10, r=None):
    """Tibshirani's gap statistic with uniform references in the PCA-aligned box.
    'Clusters' if the chosen K (first k with Gap(k) >= Gap(k+1) - s(k+1)) is above 1."""
    r = r or np.random.default_rng(0)
    xc = x - x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    z = xc @ vt.T
    lo, hi = z.min(0), z.max(0)

    def logw(d, k):
        return np.log(KMeans(k, n_init=2, random_state=0).fit(d).inertia_ + 1e-12)

    g, s = [], []
    for k in range(1, kmax + 1):
        ref = np.array([logw(r.uniform(lo, hi, z.shape), k) for _ in range(B)])
        g.append(ref.mean() - logw(z, k))
        s.append(ref.std() * np.sqrt(1 + 1 / B))
    for k in range(kmax - 1):
        if g[k] >= g[k + 1] - s[k + 1]:
            return k + 1 > 1
    return True


TESTS = {
    "Dip test (PCA)": dip_pca,
    "Dip test (distances)": dip_dist,
    "Hopkins > 0.75": hopkins,
    "GMM + BIC": gmm_bic,
    "Gap statistic": gap,
}

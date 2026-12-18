"""Learned agglomeration (Asher's idea): the transformer over-splits the data into
small confident pieces, then the MERGE JUDGE looks at neighboring pieces (their
shapes and how they meet) and decides which to combine -- instead of averaging
probabilities.
"""

import os
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hd import DMAX  # noqa: E402
from merge import pack  # noqa: E402


def pad(x):
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, : x.shape[1]] = x
    return out


@torch.no_grad()
def pair_probs(clu, x, dev, c=1.0):
    """Same-cluster probabilities from the (switch) clusterer."""
    xp = torch.from_numpy(pad(x)[None]).to(dev)
    if getattr(clu, "focus", False):
        lg, _ = clu(xp, torch.full(xp.shape[:2], float(c), device=dev))
    else:
        lg, _ = clu(xp)
    return torch.sigmoid(lg[0]).float().cpu().numpy()


def cut(P, thresh):
    D = 1 - (P + P.T) / 2
    np.fill_diagonal(D, 0)
    if len(P) < 2:
        return np.zeros(len(P), int)
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=1 - thresh).fit_predict(np.clip(D, 0, None))


@torch.no_grad()
def judge_scores(judge, x, groups, pairs, dev, m=256):
    r = np.random.default_rng(0)  # deterministic resampling
    xs, ts = [], []
    for a, b in pairs:
        xx, tt = pack(x[groups[a]], x[groups[b]], m, r)
        xs.append(xx)
        ts.append(tt)
    out = []
    for i in range(0, len(xs), 64):
        s = judge(torch.from_numpy(np.stack(xs[i : i + 64])).to(dev), torch.from_numpy(np.stack(ts[i : i + 64])).to(dev))[0]
        out.append(torch.sigmoid(s).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def learned_agglo(x, clu, judge, dev, frag_thresh=0.9, min_frag=6, c=1.0, max_merges=80, P=None):
    """x [n, D] -> labels. Over-split with the clusterer, then merge with the judge."""
    x = np.asarray(x, float)
    P = pair_probs(clu, x, dev, c) if P is None else P
    lab = cut(P, frag_thresh)
    # attach tiny scraps to the piece they most likely belong to
    sizes = np.bincount(lab)
    big = [g for g in range(len(sizes)) if sizes[g] >= min_frag]
    if not big:
        return cut(P, 0.5)
    for g in range(len(sizes)):
        if sizes[g] < min_frag:
            idx = np.where(lab == g)[0]
            best = max(big, key=lambda h: P[np.ix_(idx, np.where(lab == h)[0])].mean())
            lab[idx] = best
    groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}

    def spacing(idx):
        if len(idx) < 2:
            return 0.0
        d = cdist(x[idx], x[idx])
        np.fill_diagonal(d, np.inf)
        return float(np.median(d.min(1)))

    sp = {g: spacing(i) for g, i in groups.items()}

    def neighbors(a, b):
        ia, ib = groups[a][:: max(1, len(groups[a]) // 80)], groups[b][:: max(1, len(groups[b]) // 80)]
        return cdist(x[ia], x[ib]).min() < 3 * max(sp[a], sp[b], 1e-9)

    cache = {}
    for _ in range(max_merges):
        keys = sorted(groups)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :] if (a, b) not in cache and neighbors(a, b)]
        if pairs:
            for (a, b), s in zip(pairs, judge_scores(judge, x, groups, pairs, dev)):
                cache[(a, b)] = float(s)
        live = {k: v for k, v in cache.items() if k[0] in groups and k[1] in groups}
        if not live:
            break
        (a, b), p = max(live.items(), key=lambda kv: kv[1])
        if p <= 0.5:
            break
        groups[a] = np.concatenate([groups[a], groups[b]])
        del groups[b]
        sp[a] = spacing(groups[a])
        cache = {k: v for k, v in cache.items() if a not in k and b not in k}
    out = np.empty(len(x), int)
    for i, (g, idx) in enumerate(groups.items()):
        out[idx] = i
    return out

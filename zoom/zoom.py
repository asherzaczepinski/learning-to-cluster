"""Zoom-in clustering (Asher's idea, Dec 17, 2026).

  1. Rough pass: the transformer clusters the whole dataset (and flags noise).
  2. Zoom: each group is re-centered and re-scaled to fill the view, so small
     details become big.
  3. Ask the learned "any clusters?" test (v2) whether this zoomed group truly
     contains separate groups. Only if it is SURE (a strict threshold: at most
     1% false alarms on every single-cluster training family), split it with
     the transformer, and repeat inside the pieces.
  4. Merge check: neighboring groups are tested together; if the test says the
     union is just one cluster, they are merged.

No new training: it reuses the pair clusterer (proto/ckpt.pt) and the v2
clusterability test (clusterability/struct2.pt).
"""

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "proto"))
sys.path.insert(0, os.path.join(ROOT, "clusterability"))
from data import normalize  # noqa: E402
from model import PairClusterer, decode  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
MIN_POINTS = 24  # don't try to split groups smaller than this
MAX_DEPTH = 3


class Zoomer:
    """decide: optional function x -> (split?: bool, score: float) that replaces the
    learned test in the split step (used for the classic-test ablation)."""

    def __init__(self, sure_q=0.99, decide=None, tau_sure=None, clusterer="ckpt.pt", context=None, test="struct2.pt", thresholds=None):
        from train_test import load as load_test

        ck = torch.load(os.path.join(ROOT, "proto", clusterer), map_location="cpu")
        kw = {k: ck["args"][k] for k in ("d", "layers", "heads", "in_dim", "sigma") if k in ck["args"]}
        self.clu = PairClusterer(**kw)
        self.clu.load_state_dict(ck["model"])
        self.clu = self.clu.to(DEV).eval()
        self.test = load_test(os.path.join(ROOT, "clusterability", test), DEV)
        self.ctx = None  # context-aware refiner: sees nearby outside points, flagged as context
        self.ctx_radius = 4.0  # in units of the group's own spread
        if context:
            ckc = torch.load(os.path.join(ROOT, "proto", context), map_location="cpu")
            self.ctx = PairClusterer(d=ckc["args"]["d"], layers=ckc["args"]["layers"], focus=True)
            self.ctx.load_state_dict(ckc["model"])
            self.ctx = self.ctx.to(DEV).eval()
        if thresholds:  # e.g. the high-D test's own calibration: {"merge": ..., "sure": ...}
            t = json.load(open(os.path.join(HERE, thresholds)))
            self.tau_merge, self.tau_sure = t["merge"], t["sure"]
        else:
            self.tau_merge, self.tau_sure = self._thresholds(sure_q)
        if tau_sure is not None:
            self.tau_sure = tau_sure
        self.decide = decide

    def _thresholds(self, q):
        """tau_merge: the 5% threshold from the v2 benchmark. tau_sure: stricter,
        at most (1-q) false alarms on every single-cluster training family."""
        cache = os.path.join(HERE, "thresholds.json")
        if os.path.exists(cache):
            t = json.load(open(cache))
            if t.get("q") == q:
                return t["merge"], t["sure"]
        from prior2 import FAMILIES, single

        merge = json.load(open(os.path.join(ROOT, "clusterability", "results", "bench2.json")))["tau"]["Learned test v2 (rich prior)"]
        r = np.random.default_rng(31)
        sure = 0.0
        for f in FAMILIES:
            xs = np.stack([normalize(single(250, r, f)).astype(np.float32) for _ in range(300)])
            s = self.p_struct_batch(xs)
            sure = max(sure, float(np.quantile(s, q)))
        json.dump({"q": q, "merge": merge, "sure": sure}, open(cache, "w"))
        return merge, sure

    @torch.no_grad()
    def p_struct_batch(self, xs):
        need = self.test.B.shape[0]  # pad to the test's input width (2 or 16)
        if xs.shape[-1] < need:
            xs = np.concatenate([xs, np.zeros(xs.shape[:-1] + (need - xs.shape[-1],), np.float32)], -1)
        return torch.sigmoid(self.test(torch.from_numpy(xs).to(DEV))[0]).float().cpu().numpy()

    def p_struct(self, x):
        return float(self.p_struct_batch(normalize(x).astype(np.float32)[None])[0])

    @torch.no_grad()
    def flat(self, x, use_noise=True):
        xn = normalize(x).astype(np.float32)
        need = self.clu.B.shape[0]  # a universal (16-wide) clusterer gets zero-padded input
        if xn.shape[1] < need:
            xn = np.concatenate([xn, np.zeros((len(xn), need - xn.shape[1]), np.float32)], 1)
        z = torch.from_numpy(xn[None]).to(DEV)
        lg, nl = self.clu(z)
        P = torch.sigmoid(lg[0]).cpu().numpy()
        noise = (torch.sigmoid(nl[0]).cpu().numpy() > 0.5) if use_noise else np.zeros(len(x), bool)
        return decode(P, noise)

    @torch.no_grad()
    def flat_ctx(self, idx):
        """Cluster the group X[idx] while also showing the model its nearest outside
        points (up to as many as the group), flagged as context. Zoom = normalize by
        the group's own center and spread."""
        X = self._X
        g = X[idx]
        others = np.setdiff1d(np.arange(len(X)), idx)
        if len(others):
            d = np.linalg.norm(X[others] - g.mean(0), axis=1)
            c = others[np.argsort(d)[: min(len(idx), 560 - len(idx), len(others))]]
            # only show context that is actually nearby at this zoom level
            c = c[np.linalg.norm(X[c] - g.mean(0), axis=1) < self.ctx_radius * (g.std() + 1e-8) * np.sqrt(X.shape[1])]
        else:
            c = others
        sel = np.concatenate([idx, c])
        xs = ((X[sel] - g.mean(0)) / (g.std() + 1e-8)).astype(np.float32)
        f = np.r_[np.ones(len(idx)), np.zeros(len(c))].astype(np.float32)
        lg, _ = self.ctx(torch.from_numpy(xs[None]).to(DEV), torch.from_numpy(f[None]).to(DEV))
        P = torch.sigmoid(lg[0, : len(idx), : len(idx)]).cpu().numpy()
        return decode(P, np.zeros(len(idx), bool))

    def _refine(self, x, depth, log, idx=None):
        """Split x further only if the test is sure; returns labels 0..k-1.
        idx = x's positions in the full dataset (needed for context-aware refining)."""
        n = len(x)
        if n < MIN_POINTS or depth >= MAX_DEPTH:
            return np.zeros(n, int)
        if self.decide is not None:
            sure, p = self.decide(x)
        else:
            p = self.p_struct(x)
            sure = p > self.tau_sure
        log.append({"depth": depth, "n": n, "p": round(p, 4), "split": bool(sure)})
        if not sure:
            return np.zeros(n, int)
        sub = self.flat_ctx(idx) if (self.ctx is not None and idx is not None) else self.flat(x, use_noise=False)
        if len(np.unique(sub)) < 2:
            return np.zeros(n, int)
        out, nxt = np.zeros(n, int), 0
        for c in np.unique(sub):
            j = np.where(sub == c)[0]
            inner = self._refine(x[j], depth + 1, log, None if idx is None else idx[j])
            out[j] = inner + nxt
            nxt += inner.max() + 1
        return out

    def _merge(self, x, lab, log):
        """Merge neighboring groups whose union the test calls a single cluster."""
        from scipy.spatial.distance import cdist

        changed = True
        while changed:
            changed = False
            ids = [c for c in np.unique(lab) if c >= 0]
            if len(ids) < 2:
                break
            spacing = {}
            for c in ids:
                pc = x[lab == c]
                if len(pc) > 1:
                    d = cdist(pc, pc)
                    np.fill_diagonal(d, np.inf)
                    spacing[c] = np.median(d.min(1))
                else:
                    spacing[c] = 0.0
            best = None
            for i, a in enumerate(ids):
                for b in ids[i + 1 :]:
                    gap = cdist(x[lab == a], x[lab == b]).min()
                    if gap > 3 * max(spacing[a], spacing[b]):  # not neighbors
                        continue
                    p = self.p_struct(x[(lab == a) | (lab == b)])
                    if p < self.tau_merge and (best is None or p < best[0]):
                        best = (p, a, b)
            if best:
                lab[lab == best[2]] = best[1]
                log.append({"merge": [int(best[1]), int(best[2])], "p": round(best[0], 4)})
                changed = True
        return lab

    def cluster(self, x, merge=True):
        """x [n, 2] (any scale) -> (labels with -1 for noise, log of decisions)."""
        log = []
        self._X = x
        lab = self.flat(x)
        out = np.full(len(x), -1)
        nxt = 0
        for c in np.unique(lab[lab >= 0]):
            idx = np.where(lab == c)[0]
            inner = self._refine(x[idx], 0, log, idx)
            out[idx] = inner + nxt
            nxt += inner.max() + 1
        if merge:
            out = self._merge(x, out, log)
        # relabel 0..k-1
        ids = {c: i for i, c in enumerate(sorted(set(out[out >= 0].tolist())))}
        return np.array([ids.get(v, -1) for v in out]), log

"""Adaptive training data: the mix of puzzle kinds follows what the model is still learning.

Every batch is one KIND of puzzle (a synthetic family, or repaired real data). The trainer tracks,
per kind, a fast and a slow moving average of the training loss. Their gap is the kind's LEARNING
PROGRESS (Graves et al. 2017; Portelas et al. 2020): large while the model is improving on that
kind (or getting worse on it), near zero once it has learned it, and also near zero for kinds that
are impossible (pure overlap) -- unlike raw loss, which would pour practice into impossible puzzles.

Sampling = half a fixed base mix + half proportional to learning progress. The trainer writes the
weights to a small JSON file; data workers re-read it. No benchmark data is ever used: the signal is
the training loss itself.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
from convention import _finish, interlocked, tiny_many, touching, touching_hd  # noqa: E402
from hd import DMAX, _orth  # noqa: E402
from universal import DIMS, sample as uni_sample  # noqa: E402

UNI = ["scene", "classic", "many", "overlap", "multiscale", "density", "unbalanced", "nested", "chains", "single", "hd_blobs", "hidden"]
CONV = ["touching", "tiny", "interlocked", "touching_hd"]
NEEDS_3D = {"hd_blobs", "hidden", "interlocked", "touching_hd"}


def kinds(real):
    return UNI + CONV + (["real"] if real else [])


def base_mix(ks, real_frac):
    """The starting mix: synthetic kinds equal, real data gets real_frac."""
    syn = [k for k in ks if k != "real"]
    w = {k: (1 - real_frac) / len(syn) if "real" in ks else 1 / len(syn) for k in syn}
    if "real" in ks:
        w["real"] = real_frac
    return w


def sample_kind(n, r, D, c, kind, pool=None, qual=None):
    """One puzzle of a given kind -> (x [n,16], y [n]) or None."""
    if kind == "real":
        from puzzles import repaired_puzzle

        sub = pool if qual is None else [pool[i] for i in r.choice(len(pool), 8, p=qual)]
        out = repaired_puzzle(n, r, sub, D, tries=12)
        return None if out is None else out[:2]
    if kind in ("interlocked", "touching_hd"):
        x, y = interlocked(n, r, D) if kind == "interlocked" else touching_hd(n, r, D)
        if kind == "touching_hd" and c == 0:
            y = np.zeros_like(y)
        x = (x - x.mean(0)) / (x.std() + 1e-9)
        out = np.zeros((len(x), DMAX), np.float32)
        out[:, :D] = x @ _orth(D, D, r)
        p = r.permutation(len(x))
        return out[p], y[p]
    if kind == "touching":
        x, y = touching(n, r)
        return _finish(x, np.zeros_like(y) if c == 0 else y, D, r)
    if kind == "tiny":
        return _finish(*tiny_many(n, r), D, r)
    x, y, _, _ = uni_sample(n, r, D, kind)
    return x, y


def batch_kind(bs, n, r, kind, pool=None, qual=None):
    D = int(r.choice([d for d in DIMS if d >= 3] if kind in NEEDS_3D else DIMS))
    c = 1 if kind == "real" else int(r.random() < 0.5)
    xs, ys = [], []
    while len(xs) < bs:
        o = sample_kind(n, r, D, c, kind, pool, qual)
        if o is None:
            if kind == "real":
                D = int(r.choice(DIMS))  # try another dimension
            continue
        if len(o[0]) != n:  # a few generators return slightly fewer points: pad by resampling
            i = r.choice(len(o[0]), n, replace=len(o[0]) < n)
            o = (o[0][i], o[1][i])
        xs.append(o[0])
        ys.append(o[1])
    return np.stack(xs), np.stack(ys), c


class Tracker:
    """Main-process side: per-kind fast/slow loss averages -> sampling weights."""

    def __init__(self, ks, base, path, share=0.5, floor=0.01):
        self.ks, self.base, self.path, self.share, self.floor = ks, base, path, share, floor
        self.fast, self.slow, self.n = {}, {}, {k: 0 for k in ks}

    def update(self, kind, loss):
        self.n[kind] += 1
        if kind not in self.fast:
            self.fast[kind] = self.slow[kind] = loss
        self.fast[kind] = 0.9 * self.fast[kind] + 0.1 * loss
        self.slow[kind] = 0.99 * self.slow[kind] + 0.01 * loss

    def weights(self):
        lp = {k: abs(self.fast[k] - self.slow[k]) / (self.slow[k] + 1e-3) if self.n[k] >= 20 else None for k in self.ks}
        known = [v for v in lp.values() if v is not None]
        fill = float(np.mean(known)) if known else 1.0  # kinds not yet seen enough: assume average progress
        lp = {k: fill if v is None else v for k, v in lp.items()}
        tot = sum(lp.values()) + 1e-12
        w = {k: (1 - self.share) * self.base[k] + self.share * lp[k] / tot for k in self.ks}
        w = {k: max(v, self.floor) for k, v in w.items()}
        s = sum(w.values())
        return {k: v / s for k, v in w.items()}

    def write(self):
        w = self.weights()
        tmp = self.path + ".tmp"
        json.dump(w, open(tmp, "w"))
        os.replace(tmp, self.path)
        return w


def read_weights(path, ks, base):
    try:
        w = json.load(open(path))
        return np.array([w.get(k, 0.0) for k in ks])
    except Exception:
        return np.array([base[k] for k in ks])

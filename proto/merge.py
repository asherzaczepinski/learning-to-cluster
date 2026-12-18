"""Asher's idea (Dec 18): instead of averaging probabilities to decide which groups to
join, a MERGE JUDGE (a transformer) looks at two neighboring groups -- their shapes,
densities, and how they meet -- and decides "same cluster" or "different clusters".

Training pairs are cheap to make from ground truth:
  merge (label 1):      one true cluster cut into two pieces (random straight cut)
  keep apart (label 0): pieces of two DIFFERENT neighboring true clusters
                        (incl. touching shapes, the hard case)
Each point carries a tag: +1 = piece A, -1 = piece B. Both pieces are zoomed together
(normalized by the union), then resampled to a fixed number of points.

    nice -n 15 ../.venv/bin/python merge.py --minutes 70
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

torch.multiprocessing.set_sharing_strategy("file_system")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "clusterability"))
from convention import touching  # noqa: E402
from hd import DMAX, _orth  # noqa: E402
from universal import DIMS, sample as uni_sample  # noqa: E402


def _cut(idx, x, r):
    """Split a set of point indices in two with a random straight cut."""
    v = r.normal(size=x.shape[1])
    proj = x[idx] @ v
    q = np.quantile(proj, r.uniform(0.3, 0.7))
    return idx[proj <= q], idx[proj > q]


def _pieces(idx, x, r):
    """Chop a cluster into 2-8 irregular pieces (k-means inside it), like the scraps an
    over-splitting clusterer really produces. Returns a list of index arrays."""
    from sklearn.cluster import KMeans

    k = int(min(r.integers(2, 9), max(2, len(idx) // 6)))
    lab = KMeans(k, n_init=1, max_iter=20, random_state=int(r.integers(1 << 30))).fit_predict(x[idx])
    return [idx[lab == j] for j in range(k) if (lab == j).sum() >= 4]


def _nearest(p, others, x):
    sub = p[:: max(1, len(p) // 40)]
    d = [np.min(np.linalg.norm(x[sub][:, None] - x[o[:: max(1, len(o) // 40)]][None], axis=-1)) for o in others]
    return int(np.argmin(d))


def _resample(a, b, m, r):
    """Pick m points from A and B, keeping their size ratio."""
    na = int(np.clip(round(m * len(a) / (len(a) + len(b))), 4, m - 4))
    ia = r.choice(len(a), na, replace=len(a) < na)
    ib = r.choice(len(b), m - na, replace=len(b) < m - na)
    pa, pb = a[ia], b[ib]
    jit = 1e-3 * (a.std() + b.std())
    if len(a) < na:
        pa = pa + r.normal(0, jit, pa.shape)
    if len(b) < m - na:
        pb = pb + r.normal(0, jit, pb.shape)
    return pa, pb


def pack(a, b, m, r):
    """Two point sets (D <= 16 dims) -> model input [m,16] + tags [m] (zoomed jointly)."""
    pa, pb = _resample(a, b, m, r)
    x = np.concatenate([pa, pb])
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((m, DMAX), np.float32)
    out[:, : x.shape[1]] = x
    tag = np.r_[np.ones(len(pa)), -np.ones(len(pb))].astype(np.float32)
    p = r.permutation(m)
    return out[p], tag[p]


def pair_example(r, m):
    """-> (points [m,16], tags [m], label)."""
    while True:
        D = int(r.choice(DIMS))
        if r.random() < 0.2:  # touching shapes: different shapes that meet = keep apart
            x2, y = touching(int(r.integers(200, 401)), r)
            x = x2 if D == 2 else (x2 - x2.mean(0)) / (x2.std() + 1e-9) @ _orth(D, 2, r).T + r.normal(0, 0.05, (len(x2), D))
        else:
            xp, y, _, D = uni_sample(int(r.integers(150, 401)), r, D)
            x = xp[:, :D].astype(float)
        ids = [c for c in np.unique(y) if c >= 0 and (y == c).sum() >= 24]
        if not ids:
            continue
        c = ids[r.integers(len(ids))]
        idx_c = np.where(y == c)[0]
        if FRAGMENTS and r.random() < 0.75:  # v2: realistic irregular scraps, neighbors within / across clusters
            pc = _pieces(idx_c, x, r)
            if len(pc) < 2:
                continue
            a = pc[r.integers(len(pc))]
            if r.random() < 0.5:  # positive: a neighboring scrap of the SAME cluster
                rest = [p for p in pc if p is not a]
                b = rest[_nearest(a, rest, x)]
                return (*pack(x[a], x[b], m, r), 1.0)
            others = [o for o in np.unique(y) if o >= 0 and o != c and (y == o).sum() >= 8]
            if not others:
                continue
            cand = [p for o in others for p in _pieces(np.where(y == o)[0], x, r)] if r.random() < 0.6 else [np.where(y == o)[0] for o in others]
            if not cand:
                continue
            b = cand[_nearest(a, cand, x)]  # the nearest scrap/cluster of a DIFFERENT cluster
            return (*pack(x[a], x[b], m, r), 0.0)
        if r.random() < 0.5:  # positive: one true cluster cut in two
            a, b = _cut(idx_c, x, r)
            if min(len(a), len(b)) < 8:
                continue
            return (*pack(x[a], x[b], m, r), 1.0)
        others = [o for o in np.unique(y) if o >= 0 and o != c and (y == o).sum() >= 8]
        if not others:
            continue
        sub = idx_c[:: max(1, len(idx_c) // 60)]
        dist = {o: np.min(np.linalg.norm(x[sub][:, None] - x[np.where(y == o)[0][:: max(1, (y == o).sum() // 60)]][None], axis=-1)) for o in others}
        o = min(dist, key=dist.get)  # the nearest other cluster: the hard negative
        a, b = idx_c, np.where(y == o)[0]
        if r.random() < 0.5:  # sometimes use pieces, like real fragments
            a = _cut(a, x, r)[int(r.integers(2))] if len(a) >= 24 else a
            b = _cut(b, x, r)[int(r.integers(2))] if len(b) >= 24 else b
        if min(len(a), len(b)) < 6:
            continue
        return (*pack(x[a], x[b], m, r), 0.0)


FRAGMENTS = False  # set True for judge v2 (--fragments)


class Pairs(IterableDataset):
    def __init__(self, bs, seed, fragments=False):
        self.bs, self.seed, self.fragments = bs, seed, fragments

    def __iter__(self):
        global FRAGMENTS
        FRAGMENTS = self.fragments  # worker processes need the flag too
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            m = int(r.integers(128, 321))
            xs, ts, ls = zip(*(pair_example(r, m) for _ in range(self.bs)))
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ts)), torch.tensor(ls, dtype=torch.float32)


def load_judge(path, dev):
    from train_test import StructNet

    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = StructNet(d=a["d"], layers=a["layers"], in_dim=a.get("in_dim", DMAX), sigma=a.get("sigma", 1.0), focus=True)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def main():
    from train_test import StructNet

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=70)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "merge_judge.pt"))
    ap.add_argument("--fragments", action="store_true", help="v2: train on realistic irregular scraps")
    ap.add_argument("--init", default="", help="continue from a judge checkpoint")
    args = ap.parse_args()
    global FRAGMENTS
    FRAGMENTS = args.fragments
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(41)
    ck = torch.load(os.path.join(HERE, "..", "clusterability", "struct_hd.pt"), map_location="cpu")
    a = ck["args"]
    model = StructNet(d=a["d"], layers=a["layers"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True)
    sd = dict(ck["model"])
    w = sd["inp.0.weight"]
    sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)  # the A/B tag starts with no effect
    model.load_state_dict(sd)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
        print("continuing from", args.init, flush=True)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    dl = DataLoader(Pairs(args.bs, 4 + 100 * int(args.fragments), args.fragments), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(404)
    val = []
    for _ in range(6):
        xs, ts, ls = zip(*(pair_example(vr, 256) for _ in range(32)))
        val.append((np.stack(xs), np.stack(ts), np.array(ls, np.float32)))
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60
    print(f"device {dev} | training the merge judge | batch {args.bs}", flush=True)
    for x, t, lab in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        model.train()
        s = model(x.to(dev), t.to(dev))[0]
        loss = F.binary_cross_entropy_with_logits(s, lab.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                acc = np.mean([((model(torch.from_numpy(xx).to(dev), torch.from_numpy(tt).to(dev))[0] > 0).float().cpu().numpy() == ll).mean() for xx, tt, ll in val])
            print(f"step {step:6d}  {el / 60:5.1f} min  loss {ema:.4f}  val acc {acc:.3f}", flush=True)
            torch.save({"model": model.state_dict(), "args": a, "step": step}, args.out)
    torch.save({"model": model.state_dict(), "args": a, "step": step}, args.out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

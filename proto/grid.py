"""Asher's grid idea (Dec 18): chop the space into a fine grid (32 x 32 = 1,024 squares), let the transformer group
the occupied SQUARES (cubes, hypercubes in D dimensions) instead of the points, and give every point its square's group.

Why: attention cost grows with the square of the number of tokens, so the point model handles ~500 points. Squares
keep the token count at <= 1,024 whatever the number of points (1,000 or 1,000,000).

Each occupied square becomes one token:
  position = the average of the points inside it, in all their features,
  extra    = log(how many points it holds), minus its average over the dataset (Asher's density map).
Training target: same-group probability for every pair of squares (a square's group = the majority group of its
points), weighted by sqrt(count_i * count_j) so big squares matter more; noise = majority noise.

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python grid.py --minutes 40
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hd import DMAX  # noqa: E402
from model import PairClusterer, decode  # noqa: E402

G = 32
MAX_CELLS = 512  # 1,024 ran out of memory on the Mac (16 GB) at batch 6


def to_grid(x, g=G, max_cells=None):
    """x [n, D] (standardized) -> (cell id per point [n], token positions [T, D], counts [T]).
    Hypercubes in all D features (no projection): only occupied cubes are kept, and the number of slices per axis
    is the largest b <= g whose occupied cubes number at most max_cells (32 in 2-D; fewer in higher D, where
    finer cubes would hold one point each)."""
    max_cells = max_cells or MAX_CELLS
    lo, hi = np.percentile(x, 0.5, axis=0), np.percentile(x, 99.5, axis=0)
    span = max(float((hi - lo).max()), 1e-9)
    u = (x - lo) / span
    def cut(b):
        ij = np.clip((u * b).astype(np.int64), 0, b - 1)
        key = np.zeros(len(x), np.int64)
        for j in range(x.shape[1]):  # mixed-radix code of the cube (b**D can overflow int64 when D is large: hash)
            key = key * b + ij[:, j] if b ** (j + 1) < 2**62 else (key * 1000003 + ij[:, j]) % (2**61 - 1)
        return np.unique(key, return_inverse=True, return_counts=True)

    lo_b, hi_b = 2, g  # binary search: the largest b with at most max_cells occupied cubes
    if len(cut(g)[0]) <= max_cells:
        lo_b = g
    while lo_b < hi_b - 1 and lo_b != g:
        mid = (lo_b + hi_b) // 2
        if len(cut(mid)[0]) <= max_cells:
            lo_b = mid
        else:
            hi_b = mid
    cells, cid, counts = cut(lo_b)
    cid = cid.reshape(-1)
    pos = np.zeros((len(cells), x.shape[1]))
    np.add.at(pos, cid, x)
    return cid, pos / counts[:, None], counts


def tokens(x, g=G, max_cells=None):
    """-> (cid, tok [T, 16] float32, extra [T, 1] float32, counts)."""
    cid, pos, counts = to_grid(x, g, max_cells)
    pos = (pos - pos.mean(0)) / (x.std() + 1e-9)  # same scale as the points
    tok = np.zeros((len(pos), DMAX), np.float32)
    tok[:, : pos.shape[1]] = pos
    lc = np.log(counts)
    return cid, tok, (lc - lc.mean())[:, None].astype(np.float32), counts


def cell_labels(cid, y, T):
    tab = np.zeros((T, int(y.max()) + 2))
    np.add.at(tab, (cid, y + 1), 1)
    return tab.argmax(1) - 1  # majority (noise = -1 counts too)


class Puzzles(IterableDataset):
    def __init__(self, bs, seed):
        self.bs, self.seed = bs, seed

    def __iter__(self):
        from convention import sample
        from universal import DIMS

        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            D = int(r.choice(DIMS))
            c = int(r.random() < 0.5)
            items = []
            for _ in range(self.bs):
                n = int(np.exp(r.uniform(np.log(1500), np.log(20000))))
                x, y = sample(n, r, D, c)
                x = x[:, :D].astype(float)
                x = (x - x.mean(0)) / (x.std() + 1e-9)
                cid, tok, ex, cnt = tokens(x)
                items.append((tok, ex, cnt, cell_labels(cid, y, len(cnt))))
            T = max(len(t[0]) for t in items)
            X = np.zeros((self.bs, T, DMAX), np.float32)
            E = np.zeros((self.bs, T, 1), np.float32)
            C = np.zeros((self.bs, T), np.float32)
            Y = np.full((self.bs, T), -2)
            for b, (tok, ex, cnt, lab) in enumerate(items):
                k = len(tok)
                X[b, :k], E[b, :k], C[b, :k], Y[b, :k] = tok, ex, cnt, lab
            yield torch.from_numpy(X), torch.from_numpy(E), torch.from_numpy(C), torch.from_numpy(Y), torch.tensor(c)


def forward(m, x, e, pad, c):
    f = torch.full(x.shape[:2], float(c), device=x.device)
    h = m.encode(x, f, e, pad)
    u = F.normalize(m.pair(h), dim=-1)
    return m.temp.exp() * (u @ u.transpose(1, 2)) + m.bias, m.noise(h).squeeze(-1)


def grid_loss(lg, nl, C, Y):
    valid = Y > -2
    real = Y >= 0
    same = (Y[:, :, None] == Y[:, None, :]) & real[:, :, None] & real[:, None, :]
    w = torch.sqrt(C[:, :, None] * C[:, None, :]) * (valid[:, :, None] & valid[:, None, :])
    w = w * (1 - torch.eye(Y.shape[1], device=Y.device))
    pair = (F.binary_cross_entropy_with_logits(lg, same.float(), reduction="none") * w).sum() / w.sum()
    wn = C * valid
    nz = (F.binary_cross_entropy_with_logits(nl, (~real & valid).float(), reduction="none") * wn).sum() / wn.sum()
    return pair + 0.5 * nz, pair.item()


def build(ck_path, dev):
    ck = torch.load(ck_path, map_location="cpu")
    a = ck["args"]
    m = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True, extra=1)
    sd = dict(ck["model"])
    if not ck.get("grid"):  # from a point model: the count input starts with no effect
        w = sd["inp.0.weight"]
        sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)
    m.load_state_dict(sd)
    return m.to(dev), a


class GridClusterer:
    """Cluster any number of points: grid -> squares -> transformer -> decode squares -> points inherit."""

    def __init__(self, ckpt="ckpt_grid.pt", dev=None):
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.m, _ = build(os.path.join(HERE, ckpt), self.dev)
        self.m.eval()
        self.max_cells = torch.load(os.path.join(HERE, ckpt), map_location="cpu").get("max_cells", MAX_CELLS)

    @torch.no_grad()
    def auto(self, x, c=1):
        x = (x - x.mean(0)) / (x.std() + 1e-9)
        cid, tok, ex, cnt = tokens(x, G, self.max_cells)
        lg, nl = forward(self.m, torch.from_numpy(tok[None]).to(self.dev), torch.from_numpy(ex[None]).to(self.dev), None, c)
        P = torch.sigmoid(lg[0]).float().cpu().numpy()
        lab = decode(P, torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5)
        return lab[cid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--init", default=os.path.join(HERE, "ckpt_conv_s1.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt_grid.pt"))
    ap.add_argument("--max-cells", type=int, default=MAX_CELLS)
    args = ap.parse_args()
    globals()["MAX_CELLS"] = args.max_cells
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(5)
    m, a = build(args.init, dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    dl = DataLoader(Puzzles(args.bs, 11), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=2)
    vdl = iter(Puzzles(args.bs, 999))
    val = [next(vdl) for _ in range(6)]
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60
    print(f"device {dev} | grid {G}x{G} | batch {args.bs}", flush=True)
    for X, E, C, Y, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for gr in opt.param_groups:
            gr["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        X, E, C, Y = X.to(dev), E.to(dev), C.to(dev), Y.to(dev)
        m.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg, nl = forward(m, X, E, Y == -2, int(c))
        loss, lp = grid_loss(lg.float(), nl.float(), C, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        step += 1
        if step % 100 == 0:
            m.eval()
            with torch.no_grad():
                vl = np.mean([grid_loss(*forward(m, x.to(dev), e.to(dev), y.to(dev) == -2, int(cc)), cn.to(dev), y.to(dev))[1] for x, e, cn, y, cc in val])
            print(f"step {step:5d}  {el / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}", flush=True)
            torch.save({"model": m.state_dict(), "args": a, "grid": True, "max_cells": MAX_CELLS, "step": step}, args.out)
    torch.save({"model": m.state_dict(), "args": a, "grid": True, "max_cells": MAX_CELLS, "step": step}, args.out)
    print(f"done: {step} steps", flush=True)


if __name__ == "__main__":
    main()

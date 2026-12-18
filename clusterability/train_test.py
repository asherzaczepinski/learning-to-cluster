"""Train the learned clusterability test.

    ../.venv/bin/python train_test.py --minutes 20

Model: the pair-clusterer's transformer encoder (warm-started from
proto/ckpt.pt) plus a head on the pooled set representation that outputs
P(more than one cluster). The pair loss is kept as an auxiliary task.

Training data:
  label 0 (one cluster): a single shape from TRAIN_NULLS only
  label 1 (several):     random scenes (K=2..6), moons/rings/spirals,
                         and two blobs at a random separation
HELDOUT_NULLS are never used here.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from data import _prim, _rot, classic, normalize, scene  # noqa: E402
from model import PairClusterer, loss_fn  # noqa: E402
from shapes import TRAIN_NULLS  # noqa: E402

NULL_FNS = list(TRAIN_NULLS.values())


class StructNet(PairClusterer):
    def __init__(self, **kw):
        super().__init__(**kw)
        d = self.pair.in_features
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, f=None):
        h = self.encode(x, f)
        u = F.normalize(self.pair(h), dim=-1)
        pair = self.temp.exp() * (u @ u.transpose(1, 2)) + self.bias
        s = self.head(torch.cat([h.mean(1), h.amax(1)], -1)).squeeze(-1)
        return s, pair, self.noise(h).squeeze(-1)


def two_blobs(n, r):
    """Two Gaussian blobs (maybe stretched, maybe unequal size) a random distance apart."""
    w = r.uniform(0.2, 0.8)
    m = int(np.clip(round(w * n), 8, n - 8))
    delta = r.uniform(1.5, 8.0)
    a = r.normal(0, 1, (m, 2)) * np.array([1, r.uniform(0.3, 1)])
    b = r.normal(0, 1, (n - m, 2)) * np.array([1, r.uniform(0.3, 1)]) @ _rot(r.uniform(0, np.pi)).T * r.uniform(0.6, 1.4)
    b = b + np.array([delta, 0])
    return np.concatenate([a, b]), np.r_[np.zeros(m, int), np.ones(n - m, int)]


def sample(n, r):
    """One training dataset -> (points, per-point labels, has_structure)."""
    if r.random() < 0.5:
        x = NULL_FNS[r.integers(len(NULL_FNS))](n, r)
        y = np.zeros(n, int)
        t = 0
    else:
        u = r.random()
        if u < 0.4:
            x, y = scene(n, r, k=int(r.integers(2, 7)))
        elif u < 0.6:
            x, y = classic(n, r)
        else:
            x, y = two_blobs(n, r)
        t = 1
    x = x @ _rot(r.uniform(0, 2 * np.pi)).T
    p = r.permutation(n)
    return normalize(x[p]).astype(np.float32), y[p], t


SAMPLER = None  # set to prior2.sample with --prior v2


def batch(bs, n, r):
    f = SAMPLER or sample
    xs, ys, ts = zip(*(f(n, r) for _ in range(bs)))
    return np.stack(xs), np.stack(ys), np.array(ts, np.float32)


def load(path, dev):
    ck = torch.load(path, map_location="cpu")
    extra = {k: ck["args"][k] for k in ("in_dim", "sigma", "heads") if k in ck["args"]}
    m = StructNet(d=ck["args"]["d"], layers=ck["args"]["layers"], **extra)
    m.load_state_dict(ck["model"], strict=False)
    return m.to(dev).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--init", default=os.path.join(HERE, "..", "proto", "ckpt.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "struct.pt"))
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--prior", default="v1", choices=["v1", "v2"])
    ap.add_argument("--seed", type=int, default=None, help="seed for repeat runs (default keeps the original fixed seeds)")
    args = ap.parse_args()
    if args.prior == "v2":
        from prior2 import sample as sample2

        SAMPLER = sample2

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1 if args.seed is None else 100 + args.seed)
    ck = torch.load(args.init, map_location="cpu")
    model = StructNet(d=ck["args"]["d"], layers=ck["args"]["layers"])
    missing = model.load_state_dict(ck["model"], strict=False)
    print("warm start from", args.init, "| new params:", missing.missing_keys, flush=True)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    r = np.random.default_rng(7 if args.seed is None else 700 + args.seed)
    vr = np.random.default_rng(99)
    val = [batch(64, 250, vr) for _ in range(3)]
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        x, y, t = batch(args.bs, int(r.integers(64, 401)), r)
        model.train()
        s, pair, nl = model(torch.from_numpy(x).to(dev))
        ls = F.binary_cross_entropy_with_logits(s, torch.from_numpy(t).to(dev))
        lp = loss_fn(pair, nl, torch.from_numpy(y).to(dev))[0]
        loss = ls + 0.5 * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = ls.item() if ema is None else 0.98 * ema + 0.02 * ls.item()
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                acc, vl = [], []
                for a, _, b in val:
                    sv = model(torch.from_numpy(a).to(dev))[0]
                    vl.append(F.binary_cross_entropy_with_logits(sv, torch.from_numpy(b).to(dev)).item())
                    acc.append(((sv > 0).float().cpu().numpy() == b).mean())
            print(f"step {step:6d}  {(time.time() - t0) / 60:5.1f} min  train {ema:.4f}  val {np.mean(vl):.4f}  val acc {np.mean(acc):.3f}", flush=True)
            torch.save({"model": model.state_dict(), "args": ck["args"], "step": step}, args.out)
    torch.save({"model": model.state_dict(), "args": ck["args"], "step": step}, args.out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

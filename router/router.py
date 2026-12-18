"""The router: a transformer that decides, point by point, which classic
algorithm to trust, then blends their answers.

For point i it outputs trust weights g_i (softmax over experts). For a pair
(i, j) expert a gets weight w_ij^a proportional to sqrt(g_i^a * g_j^a), and

    S_ij = sum_a w_ij^a * C^a_ij        (C^a = expert a's same-cluster matrix)

so a pair of points that both sit in "ring territory" listens to HDBSCAN,
a pair in "blob territory" listens to k-means, and so on. With --self, the
transformer's own pair prediction is one more expert it can choose.

    ../.venv/bin/python router.py --minutes 15 [--self]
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from experts import EXPERTS  # noqa: E402
from model import PairClusterer  # noqa: E402


class Router(PairClusterer):
    def __init__(self, n_experts, use_self=False, global_gate=False, **kw):
        super().__init__(**kw)
        d = self.pair.in_features
        self.use_self = use_self
        self.global_gate = global_gate
        self.gate = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_experts + int(use_self)))

    def forward(self, x, C):
        """x [B,n,2], C [B,A,n,n] co-assignments -> (blended S [B,n,n], gates [B,n,A(+1)])."""
        h = self.encode(x)
        if self.global_gate:  # ablation: one trust vector for the whole dataset
            g = torch.softmax(self.gate(h.mean(1, keepdim=True)), -1).expand(-1, h.shape[1], -1)
        else:
            g = torch.softmax(self.gate(h), -1)  # [B, n, A']
        if self.use_self:
            u = F.normalize(self.pair(h), dim=-1)
            own = torch.sigmoid(self.temp.exp() * (u @ u.transpose(1, 2)) + self.bias)
            C = torch.cat([C, own[:, None]], 1)
        sg = g.clamp_min(1e-8).sqrt().permute(0, 2, 1)  # [B, A', n]
        w = sg[:, :, :, None] * sg[:, :, None, :]  # [B, A', n, n]
        w = w / w.sum(1, keepdim=True)
        return (w * C).sum(1), g


def same_matrix(y):
    real = y >= 0
    return ((y[:, :, None] == y[:, None, :]) & real[:, :, None] & real[:, None, :]).float()


def coassign_t(E):
    """E [B, A, n] int labels -> [B, A, n, n] float."""
    return ((E[:, :, :, None] == E[:, :, None, :]) & (E[:, :, :, None] >= 0)).float()


def load(path, dev):
    ck = torch.load(path, map_location="cpu")
    m = Router(len(EXPERTS), use_self=ck["use_self"], global_gate=ck.get("global_gate", False), d=ck["args"]["d"], layers=ck["args"]["layers"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--self", dest="use_self", action="store_true")
    ap.add_argument("--global", dest="global_gate", action="store_true")
    ap.add_argument("--smooth", type=float, default=0.0, help="penalty for neighbors trusting different algorithms")
    ap.add_argument("--data", default="train.npz")
    ap.add_argument("--out", default="")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    out = os.path.join(HERE, args.out) if args.out else os.path.join(HERE, "router_global.pt" if args.global_gate else "router_self.pt" if args.use_self else "router.pt")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(3)
    D = np.load(os.path.join(HERE, args.data))
    X, Y, E = torch.from_numpy(D["X"]), torch.from_numpy(D["Y"].astype(np.int64)), torch.from_numpy(D["E"])
    M = len(X)
    nval = 512
    ck = torch.load(os.path.join(HERE, "..", "proto", "ckpt.pt"), map_location="cpu")
    model = Router(len(EXPERTS), use_self=args.use_self, global_gate=args.global_gate, d=ck["args"]["d"], layers=ck["args"]["layers"])
    print("warm start; new params:", model.load_state_dict(ck["model"], strict=False).missing_keys, flush=True)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    r = np.random.default_rng(5)
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60

    def loss_on(idx, train):
        x, y, e = X[idx].to(dev), Y[idx].to(dev), E[idx].long().to(dev)
        S, g = model(x, coassign_t(e))
        T = same_matrix(y)
        n = x.shape[1]
        off = ~torch.eye(n, dtype=torch.bool, device=dev)
        loss = F.binary_cross_entropy(S.clamp(1e-4, 1 - 1e-4)[:, off], T[:, off])
        if args.smooth > 0 and not args.global_gate:
            # each point's 8 nearest neighbors should trust roughly the same algorithms
            nn = torch.cdist(x, x).topk(9, largest=False).indices[:, :, 1:]  # [B, n, 8]
            gn = torch.gather(g.unsqueeze(1).expand(-1, n, -1, -1), 2, nn.unsqueeze(-1).expand(-1, -1, -1, g.shape[-1]))
            loss = loss + args.smooth * (g.unsqueeze(2) - gn).abs().sum(-1).mean()
        return loss

    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for gr in opt.param_groups:
            gr["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        model.train()
        idx = torch.from_numpy(r.integers(nval, M, args.bs))
        loss = loss_on(idx, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_on(torch.arange(i, i + 64), False).item() for i in range(0, nval, 64)])
            print(f"step {step:6d}  {(time.time() - t0) / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "args": ck["args"], "use_self": args.use_self, "global_gate": args.global_gate, "step": step}, out)
    torch.save({"model": model.state_dict(), "args": ck["args"], "use_self": args.use_self, "global_gate": args.global_gate, "step": step}, out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

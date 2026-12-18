"""Train the context-aware clusterer for zoom-in (Asher's "knowing the density /
surrounding groups").

Each training example: a full scene (the train2 mix); pick a FOCUS group the way
the coarse pass would (1-3 neighboring true clusters, sometimes a piece of one);
add up to as many nearby CONTEXT points from outside it; re-normalize using the
focus points only (that's the zoom). The model sees everything, flagged
focus/context, but is graded only on pairs of focus points.

    ../.venv/bin/python train_ctx.py --minutes 30
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import task
from model import PairClusterer

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--init", default="ckpt2.pt")
ap.add_argument("--out", default="ckpt_ctx.pt")
args = ap.parse_args()


def focus_example(r, n_total, n_out):
    """-> points [n_out,2] (normalized by focus), flags [n_out], labels [n_out] (-2 for context)."""
    while True:
        x, y = task(n_total, r, "train2")
        ids = [c for c in np.unique(y) if c >= 0]
        if not ids:
            continue
        c0 = ids[r.integers(len(ids))]
        cen = {c: x[y == c].mean(0) for c in ids}
        near = sorted(ids, key=lambda c: np.linalg.norm(cen[c] - cen[c0]))
        k = int(r.choice([1, 1, 2, 2, 3]))
        fmask = np.isin(y, near[:k])
        if r.random() < 0.2:  # sometimes the coarse pass cut a cluster in half: focus on a piece
            pts = np.where(fmask)[0]
            v = r.normal(size=2)
            proj = x[pts] @ v
            fmask = np.zeros(len(x), bool)
            fmask[pts[proj > np.median(proj)]] = True
        nf = int(fmask.sum())
        if nf < 16:
            continue
        nf_keep = min(nf, int(n_out * r.uniform(0.5, 0.85)))
        fidx = r.choice(np.where(fmask)[0], nf_keep, replace=False)
        others = np.where(~fmask)[0]
        d = np.linalg.norm(x[others] - x[fidx].mean(0), axis=1)
        cidx = others[np.argsort(d)[: n_out - nf_keep]]
        idx = np.concatenate([fidx, cidx])
        if len(idx) < n_out:
            continue
        xf = x[fidx]
        mu, sd = xf.mean(0), xf.std() + 1e-8
        xs = (x[idx] - mu) / sd
        flags = np.r_[np.ones(nf_keep), np.zeros(len(cidx))].astype(np.float32)
        lab = np.r_[y[fidx], np.full(len(cidx), -2)]
        p = r.permutation(n_out)
        return xs[p].astype(np.float32), flags[p], lab[p]


def batch(bs, n_out, r):
    xs, fs, ys = zip(*(focus_example(r, int(n_out * r.uniform(1.5, 3.0)), n_out) for _ in range(bs)))
    return np.stack(xs), np.stack(fs), np.stack(ys)


def loss_fn(logits, y):
    focus = y >= -1
    real = y >= 0
    same = (y[:, :, None] == y[:, None, :]) & real[:, :, None] & real[:, None, :]
    n = y.shape[1]
    mask = focus[:, :, None] & focus[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=y.device)
    return F.binary_cross_entropy_with_logits(logits[mask], same[mask].float())


if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(5)
    ck = torch.load(args.init, map_location="cpu")
    model = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"], focus=True)
    sd = ck["model"]
    w = sd["inp.0.weight"]
    sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)  # new focus channel starts at zero
    model.load_state_dict(sd)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    r = np.random.default_rng(8)
    vr = np.random.default_rng(80)
    val = [batch(16, 240, vr) for _ in range(4)]
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 100) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        x, f, y = batch(args.bs, int(r.integers(96, 400)), r)
        model.train()
        lg, _ = model(torch.from_numpy(x).to(dev), torch.from_numpy(f).to(dev))
        loss = loss_fn(lg, torch.from_numpy(y).to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(model(torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev))[0], torch.from_numpy(c).to(dev)).item() for a, b, c in val])
            print(f"step {step:6d}  {(time.time() - t0) / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "args": ck["args"], "focus": True, "step": step}, args.out)
    torch.save({"model": model.state_dict(), "args": ck["args"], "focus": True, "step": step}, args.out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

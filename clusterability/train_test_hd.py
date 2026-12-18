"""Train the 2-16 dimensional clusterability test (for zoom-in on multi-dimensional data).

Encoder warm-started from the 16-wide clusterer (proto/ckpt_hd.pt); new pooled head
outputs P(more than one cluster).

    ../.venv/bin/python train_test_hd.py --minutes 25
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
from hd import DMAX  # noqa: E402
from prior_hd import batch  # noqa: E402
from train_test import StructNet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--out", default=os.path.join(HERE, "struct_hd.pt"))
args = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(21)
ck = torch.load(os.path.join(HERE, "..", "proto", "ckpt_hd.pt"), map_location="cpu")
model = StructNet(d=ck["args"]["d"], layers=ck["args"]["layers"], in_dim=DMAX, sigma=1.0)
print("warm start:", model.load_state_dict(ck["model"], strict=False).missing_keys, flush=True)
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
r = np.random.default_rng(22)
vr = np.random.default_rng(220)
val = [batch(64, 250, vr) for _ in range(4)]
t0, step, ema = time.time(), 0, None
budget = args.minutes * 60
meta = dict(ck["args"], in_dim=DMAX, sigma=1.0)
while time.time() - t0 < budget:
    frac = (time.time() - t0) / budget
    for g in opt.param_groups:
        g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
    x, _, t = batch(args.bs, int(r.integers(64, 401)), r)
    model.train()
    s = model(torch.from_numpy(x).to(dev))[0]
    loss = F.binary_cross_entropy_with_logits(s, torch.from_numpy(t).to(dev))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    step += 1
    if step % 250 == 0:
        model.eval()
        with torch.no_grad():
            acc = np.mean([((model(torch.from_numpy(a).to(dev))[0] > 0).float().cpu().numpy() == b).mean() for a, _, b in val])
        print(f"step {step:6d}  {(time.time() - t0) / 60:5.1f} min  train {ema:.4f}  val acc {acc:.3f}", flush=True)
        torch.save({"model": model.state_dict(), "args": meta, "step": step}, args.out)
torch.save({"model": model.state_dict(), "args": meta, "step": step}, args.out)
print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

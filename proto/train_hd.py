"""Train the clusterer on 2-16 dimensional puzzles (hd.py).

The transformer body is warm-started from clusterer v2 (ckpt2.pt); only the
input layer (now 16 features wide) starts fresh.

    ../.venv/bin/python train_hd.py --minutes 40
"""

import argparse
import math
import time

import numpy as np
import torch

from hd import DMAX, batch_hd
from model import PairClusterer, loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=40)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--init", default="ckpt2.pt")
ap.add_argument("--out", default="ckpt_hd.pt")
args = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(11)
ck = torch.load(args.init, map_location="cpu")
model = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"], in_dim=DMAX, sigma=1.0)
body = {k: v for k, v in ck["model"].items() if not (k.startswith("inp.0") or k == "B")}
print("warm start (body only):", model.load_state_dict(body, strict=False).missing_keys, flush=True)
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
r = np.random.default_rng(12)
vr = np.random.default_rng(120)
val = [batch_hd(16, 300, vr) for _ in range(6)]
t0, step, ema = time.time(), 0, None
budget = args.minutes * 60
while time.time() - t0 < budget:
    frac = (time.time() - t0) / budget
    for g in opt.param_groups:
        g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
    x, y = batch_hd(args.bs, int(r.integers(128, 481)), r)
    model.train()
    lg, nl = model(torch.from_numpy(x).to(dev))
    loss, lp, _ = loss_fn(lg, nl, torch.from_numpy(y).to(dev))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    ema = lp if ema is None else 0.98 * ema + 0.02 * lp
    step += 1
    if step % 250 == 0:
        model.eval()
        with torch.no_grad():
            vl = np.mean([loss_fn(*model(torch.from_numpy(a).to(dev)), torch.from_numpy(b).to(dev))[1] for a, b in val])
        print(f"step {step:6d}  {(time.time() - t0) / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "args": ck["args"], "in_dim": DMAX, "sigma": 1.0, "step": step}, args.out)
torch.save({"model": model.state_dict(), "args": ck["args"], "in_dim": DMAX, "sigma": 1.0, "step": step}, args.out)
print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

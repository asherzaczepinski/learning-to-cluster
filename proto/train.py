"""Train the pair-clusterer on an endless stream of fresh random puzzles.

    ../.venv/bin/python train.py --minutes 20

Every batch is brand new data, so there is no overfitting to a fixed training
set: the model has to learn clustering itself, not memorize answers.
"""

import argparse
import json
import math
import time

import numpy as np
import torch

from data import batch
from model import PairClusterer, loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--out", default="ckpt.pt")
ap.add_argument("--mode", default="train")
ap.add_argument("--nmin", type=int, default=64)
ap.add_argument("--nmax", type=int, default=320)
ap.add_argument("--init", default="")
args = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
r = np.random.default_rng(0)
model = PairClusterer(d=args.d, layers=args.layers)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
    print("warm start from", args.init, flush=True)
model = model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
print(f"device {dev}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)

budget = args.minutes * 60
t0 = time.time()
step, hist, ema = 0, [], None
vr = np.random.default_rng(123)
val = [batch(32, 200, vr) for _ in range(4)]

while time.time() - t0 < budget:
    frac = (time.time() - t0) / budget
    lr = args.lr * min(1, step / (100 if args.init else 300)) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
    for g in opt.param_groups:
        g["lr"] = lr
    n = int(r.integers(args.nmin, args.nmax + 1))
    x, y = batch(args.bs, n, r, args.mode)
    model.train()
    logits, nl = model(torch.from_numpy(x).to(dev))
    loss, lp, ln = loss_fn(logits, nl, torch.from_numpy(y).to(dev))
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
        el = time.time() - t0
        hist.append({"step": step, "sec": round(el), "train_pair": round(ema, 4), "val_pair": round(float(vl), 4)})
        print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}  lr {lr:.2e}", flush=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, args.out)

torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, args.out)
json.dump(hist, open(args.out.replace(".pt", "_log.json"), "w"), indent=1)
print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)

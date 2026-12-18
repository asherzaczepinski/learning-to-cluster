"""Train the UNIVERSAL clusterer: every puzzle type in universal.py, 2-16 dims,
bigger model, built for a rented GPU (runs anywhere, just slower).

    python train_universal.py --minutes 65 --d 256 --layers 8 --heads 8 --bs 64

Saves a checkpoint every few minutes (so a crash or a deleted box loses little)
and logs validation loss per puzzle type.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader, IterableDataset

torch.multiprocessing.set_sharing_strategy("file_system")  # avoids "Too many open files"

from hd import DMAX  # noqa: E402
from model import PairClusterer, loss_fn  # noqa: E402
from universal import DIMS, TWO_D, sample  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class Puzzles(IterableDataset):
    def __init__(self, bs, seed):
        self.bs, self.seed = bs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            n = int(r.integers(128, 513))
            D = int(r.choice(DIMS))
            xs, ys = [], []
            for _ in range(self.bs):
                x, y, _, _ = sample(n, r, D)
                xs.append(x)
                ys.append(y)
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def val_sets(seed=2026):
    """Fixed validation puzzles, 24 per type, 300 points, mixed dimensions."""
    r = np.random.default_rng(seed)
    out = {}
    for kind in list(TWO_D) + ["hd_blobs", "hidden"]:
        D = 8 if kind in ("hd_blobs", "hidden") else 2
        xs, ys = zip(*[sample(300, r, D, kind)[:2] for _ in range(24)])
        out[kind] = (np.stack(xs), np.stack(ys))
        if kind not in ("hd_blobs", "hidden"):  # the same kind lifted into 10 dims
            xs, ys = zip(*[sample(300, r, 10, kind)[:2] for _ in range(12)])
            out[kind + "@10d"] = (np.stack(xs), np.stack(ys))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=65)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt_universal.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = PairClusterer(d=args.d, layers=args.layers, heads=args.heads, in_dim=DMAX, sigma=1.0).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    dl = DataLoader(Puzzles(args.bs, args.seed), batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    val = val_sets()
    meta = {"d": args.d, "layers": args.layers, "heads": args.heads, "in_dim": DMAX, "sigma": 1.0}
    print(f"device {dev} | {nparam / 1e6:.2f}M parameters | batch {args.bs} | workers {args.workers}", flush=True)

    def save(step, puzzles, hist):
        torch.save({"model": model.state_dict(), "args": meta, "step": step, "puzzles": puzzles}, args.out)
        json.dump(hist, open(args.out.replace(".pt", "_hist.json"), "w"), indent=1)

    t0, step, ema, last_save, hist = time.time(), 0, None, time.time(), []
    budget = args.minutes * 60
    for x, y in dl:
        el = time.time() - t0
        if el > budget:
            break
        frac = el / budget
        lr = args.lr * min(1, step / 500) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.97 + 0.03)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        model.train()
        with amp:
            lg, nl = model(x)
        loss, lp, _ = loss_fn(lg.float(), nl.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        step += 1
        if step % 200 == 0:
            print(f"step {step:6d}  {el / 60:5.1f} min  {step * args.bs / max(el, 1e-9):6.0f} puzzles/s  pair loss {ema:.4f}  lr {lr:.2e}", flush=True)
        if time.time() - last_save > 300 or step % 4000 == 0:
            model.eval()
            with torch.no_grad(), amp:
                vl = {k: float(loss_fn(*[t.float() for t in model(torch.from_numpy(a).to(dev))], torch.from_numpy(b).to(dev))[1]) for k, (a, b) in val.items()}
            hist.append({"step": step, "min": round(el / 60, 1), "puzzles": step * args.bs, "val": vl, "val_mean": float(np.mean(list(vl.values())))})
            print(f"  val mean {hist[-1]['val_mean']:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in vl.items()), flush=True)
            save(step, step * args.bs, hist)
            last_save = time.time()
    save(step, step * args.bs, hist)
    print(f"done: {step} steps, {step * args.bs:,} puzzles in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

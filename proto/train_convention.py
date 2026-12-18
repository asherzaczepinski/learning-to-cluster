"""Fine-tune the universal model with a "definition switch" input (convention.py).

The switch is one extra input feature, the same for every point (0 = gap convention,
1 = component convention). Its weights start at zero, so at step 0 the model behaves
exactly like the universal model.

    nice -n 15 ../.venv/bin/python train_convention.py --minutes 100
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader, IterableDataset

torch.multiprocessing.set_sharing_strategy("file_system")

from convention import batch  # noqa: E402
from model import PairClusterer, loss_fn  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class Stream(IterableDataset):
    def __init__(self, bs, seed, real_frac=0.0):
        self.bs, self.seed, self.real_frac = bs, seed, real_frac

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        pool = None
        if self.real_frac > 0:
            sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
            from puzzles import load_pool, puzzle

            pool = load_pool("train")
        while True:
            n = int(r.integers(128, 401))
            if pool and r.random() < self.real_frac:  # a batch of REAL puzzles (class = cluster), component convention
                xs, ys = zip(*(puzzle(n, r, pool)[:2] for _ in range(self.bs)))
                yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.tensor(1)
            else:
                x, y, c = batch(self.bs, n, r)
                yield torch.from_numpy(x), torch.from_numpy(y), torch.tensor(c)


def load_conv(path, dev):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=100)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt_conv.pt"))
    ap.add_argument("--init", default="", help="continue from a switch checkpoint (already has the switch input)")
    ap.add_argument("--seed", type=int, default=0, help="repeat runs (0 = the original run's seeds)")
    ap.add_argument("--real-frac", type=float, default=0.0, help="share of batches made from real OpenML datasets")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(31 + 1000 * args.seed)
    ck = torch.load(os.path.join(HERE, "ckpt_universal.pt"), map_location="cpu")
    a = ck["args"]
    model = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
        print("continuing from", args.init, flush=True)
    else:
        sd = dict(ck["model"])
        w = sd["inp.0.weight"]
        sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)  # switch starts with no effect
        model.load_state_dict(sd)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    dl = DataLoader(Stream(args.bs, 7 + 1000 * args.seed, args.real_frac), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(707)
    val = [batch(16, 300, vr) for _ in range(8)]
    val_real = []
    if args.real_frac > 0:  # held-out REAL datasets (never trained on)
        sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
        from puzzles import load_pool, puzzle

        hp = load_pool("heldout")
        for _ in range(6):
            xs, ys = zip(*(puzzle(300, vr, hp)[:2] for _ in range(16)))
            val_real.append((np.stack(xs), np.stack(ys), 1))
    t0, step, ema = time.time(), 0, None
    budget = args.minutes * 60
    print(f"device {dev} | fine-tuning universal with a definition switch | batch {args.bs}", flush=True)
    for x, y, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        x, y = x.to(dev), y.to(dev)
        f = torch.full(x.shape[:2], float(c), device=dev)
        model.train()
        lg, nl = model(x, f)
        loss, lp, _ = loss_fn(lg, nl, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(*model(torch.from_numpy(xx).to(dev), torch.full(xx.shape[:2], float(cc), device=dev)), torch.from_numpy(yy).to(dev))[1] for xx, yy, cc in val])
                vr_l = np.mean([loss_fn(*model(torch.from_numpy(xx).to(dev), torch.full(xx.shape[:2], 1.0, device=dev)), torch.from_numpy(yy).to(dev))[1] for xx, yy, _ in val_real]) if val_real else float("nan")
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val synthetic {vl:.4f}  val held-out REAL {vr_l:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "args": a, "focus": True, "step": step}, args.out)
    torch.save({"model": model.state_dict(), "args": a, "focus": True, "step": step}, args.out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

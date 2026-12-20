"""Train steps 1-3 of Asher's pipeline (pipeline_model.Planner: per-dimension blur + weights) through the frozen s1.
Same puzzles as the views runs (800-8,000 points, 128-800 labelled, high-D tilt, 15% overlapping Gaussians).
Validation prints the pipeline's pair loss and s1's alone on the same puzzles, the mean blur, and how unequal the
weights are. Runs on the rented GPU.

    OMP_NUM_THREADS=1 python train_pipeline.py --minutes 120 --out ckpt_planner.pt
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader

torch.multiprocessing.set_sharing_strategy("file_system")

from model import loss_fn  # noqa: E402
from pipeline_model import Planner, transform  # noqa: E402
from train_convention import load_conv  # noqa: E402
from train_views import Stream, puzzle_batch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="ckpt_planner.pt")
    args = ap.parse_args()
    dev = "cuda"
    s1 = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), dev).eval()
    for p in s1.parameters():
        p.requires_grad_(False)
    plan = Planner().to(dev)
    opt = torch.optim.AdamW(plan.parameters(), args.lr, weight_decay=0.01)
    print(f"device {dev} | pipeline planner (blur + weight per dimension) on frozen s1 | params {sum(p.numel() for p in plan.parameters()):,}", flush=True)
    dl = DataLoader(Stream(args.bs, 31), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(929)
    val = [puzzle_batch(16, vr) for _ in range(10)]
    t0, step, ema, best = time.time(), 0, None, float("inf")
    budget = args.minutes * 60
    marks = {f"_q{k}": k * budget / 4 for k in (1, 2, 3)}

    def run(xp, xa, c, train):
        ma = torch.ones(xa.shape[:2], dtype=torch.bool, device=dev)
        f = torch.full(xp.shape[:2], float(c), device=dev)
        blur, w, live, _ = plan(xa, ma, xp)
        z = transform(xp, xa, ma, blur, w, live)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, nl = s1(z, f)
        return lg.float(), nl.float(), blur, w, live

    def save(path):
        torch.save({"model": plan.state_dict(), "step": step, "elapsed_min": (time.time() - t0) / 60}, path)

    for xp, yp, xa, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        xp, yp, xa = xp.to(dev), yp.to(dev), xa.to(dev)
        plan.train()
        lg, nl, *_ = run(xp, xa, int(c), True)
        loss, lp, _ = loss_fn(lg, nl, yp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(plan.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        step += 1
        for tag, sec in list(marks.items()):
            if el >= sec:
                save(os.path.join(HERE, args.out.replace(".pt", tag + ".pt")))
                del marks[tag]
        if step % 250 == 0:
            plan.eval()
            vm, vs, bl, ws = [], [], [], []
            with torch.no_grad():
                for a, b, xx, cc in val:
                    a, b, xx = torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev), torch.from_numpy(xx).to(dev)
                    lg, nl, blur, w, live = run(a, xx, cc, False)
                    vm.append(loss_fn(lg, nl, b)[1])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        l0, n0 = s1(a, torch.full(a.shape[:2], float(cc), device=dev))
                    vs.append(loss_fn(l0.float(), n0.float(), b)[1])
                    bl.append((blur.sum() / live.sum()).item())
                    ws.append(((w - 1) ** 2 * live).sum().div(live.sum()).sqrt().item())
            vl = float(np.mean(vm))
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val pipeline {vl:.4f}  val s1 alone {np.mean(vs):.4f}"
                  f"  mean blur {np.mean(bl):.3f}  weight spread {np.mean(ws):.3f}", flush=True)
            save(os.path.join(HERE, args.out))
            if vl < best:
                best = vl
                save(os.path.join(HERE, args.out.replace(".pt", "_best.pt")))
    save(os.path.join(HERE, args.out))
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

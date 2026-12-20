"""Train the focus transformer of Asher's every-pair model (planes_model.py). s1 is frozen; only PlaneFocus learns.
Puzzles: s1's switch mix tilted to 3+ features (2-D data has no feature pairs to choose from) + 15% overlapping
Gaussians, 128-400 points. Validation prints the model's pair loss AND s1's alone on the same puzzles.
Checkpoints at 1/4, 1/2, 3/4 of the time (_q1-_q3). Runs on the rented GPU.

    OMP_NUM_THREADS=1 python train_planes.py --minutes 150 --out ckpt_planes.pt
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader, IterableDataset

torch.multiprocessing.set_sharing_strategy("file_system")

from convention import gauss_mix, sample  # noqa: E402
from model import loss_fn  # noqa: E402
from planes2_model import PlaneFocus2, plane_inputs2  # noqa: E402
from planes_model import PlaneFocus, plane_inputs  # noqa: E402
from train_convention import load_conv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DIMS_P = [2, 3, 3, 4, 5, 6, 8, 10, 12, 16, 16]


def puzzle_batch(bs, r):
    D = int(r.choice(DIMS_P))
    n = int(r.integers(128, 401))
    if r.random() < 0.15:
        c, got = 1, [gauss_mix(n, r, D) for _ in range(bs)]
    else:
        c = int(r.random() < 0.5)
        got = [sample(n, r, D, c) for _ in range(bs)]
    m = min(len(x) for x, _ in got)
    xs, ys = [], []
    for x, y in got:
        k = r.permutation(len(x))[:m]
        xs.append(x[k]), ys.append(y[k])
    return np.stack(xs), np.stack(ys), c


class Stream(IterableDataset):
    def __init__(self, bs, seed):
        self.bs, self.seed = bs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            x, y, c = puzzle_batch(self.bs, r)
            yield torch.from_numpy(x), torch.from_numpy(y), torch.tensor(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="ckpt_planes.pt")
    ap.add_argument("--v2", action="store_true", help="full version: learned blur per plane + final transformer (planes2_model.py)")
    args = ap.parse_args()
    dev = "cuda"
    s1 = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), dev).eval()
    for p in s1.parameters():
        p.requires_grad_(False)
    model = (PlaneFocus2() if args.v2 else PlaneFocus()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.01)
    print(f"device {dev} | every-pair focus model on frozen s1 | trainable params {sum(p.numel() for p in model.parameters()):,} | batch {args.bs}", flush=True)
    dl = DataLoader(Stream(args.bs, 21), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(919)
    val = [puzzle_batch(16, vr) for _ in range(12)]
    t0, step, ema, best = time.time(), 0, None, float("inf")
    budget = args.minutes * 60
    marks = {f"_q{k}": k * budget / 4 for k in (1, 2, 3)}

    def inputs(x, c):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (plane_inputs2 if args.v2 else plane_inputs)(s1, x, torch.full(x.shape[:2], float(c), device=dev))

    def save(path):
        torch.save({"model": model.state_dict(), "step": step}, path)

    for x, y, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        x, y = x.to(dev), y.to(dev)
        ins = inputs(x, int(c))
        lg, nl = ins[0], ins[1]
        model.train()
        clg, cnl, _ = model(*ins)
        loss, lp, _ = loss_fn(clg, cnl, y)
        if getattr(model, "aux", None) is not None:  # the picker's own target (see planes_model.py)
            loss = loss + 0.5 * loss_fn(model.aux[0], model.aux[1], y)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        step += 1
        for tag, sec in list(marks.items()):
            if el >= sec:
                save(os.path.join(HERE, args.out.replace(".pt", tag + ".pt")))
                print(f"saved {tag} checkpoint at {el / 60:.1f} min", flush=True)
                del marks[tag]
        if step % 250 == 0:
            model.eval()
            vm, vs, w0, va = [], [], [], []
            with torch.no_grad():
                for xx, yy, cc in val:
                    xx, yy = torch.from_numpy(xx).to(dev), torch.from_numpy(yy).to(dev)
                    ins = inputs(xx, cc)
                    lg, nl = ins[0], ins[1]
                    clg, cnl, w = model(*ins)
                    vm.append(loss_fn(clg, cnl, yy)[1]), vs.append(loss_fn(lg[:, 0], nl[:, 0], yy)[1]), w0.append(w[:, 0].mean().item())
                    if getattr(model, "aux", None) is not None:
                        va.append(loss_fn(model.aux[0], model.aux[1], yy)[1])
            vl = float(np.mean(vm))
            gate = f"  final-transformer gate {math.tanh(model.gate.item()):+.3f}" if args.v2 else ""
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val model {vl:.4f}  val s1 alone {np.mean(vs):.4f}"
                  f"  pairs alone {np.mean(va) if va else float('nan'):.4f}  trust on all-features plane {np.mean(w0):.3f}{gate}", flush=True)
            save(os.path.join(HERE, args.out))
            if vl < best:
                best = vl
                save(os.path.join(HERE, args.out.replace(".pt", "_best.pt")))
    save(os.path.join(HERE, args.out))
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""Train Asher's views model (views_model.py) from s1, or the matching CONTROL (s1 alone, same puzzles, same steps).

Each puzzle has 800-8,000 points (all of them make the heat maps); 128-800 of them are sampled and labelled, which is
how the model is used on big data (sample, cluster, nearest neighbour for the rest). s1's switch mix, tilted to
high-D, plus 15% overlapping Gaussians; the control gets exactly the same puzzles. Checkpoints at 1/4, 1/2 and 3/4 of
the time (_q1-_q3) so the dev check can see whether longer training stops helping. Runs on the rented GPU.

    python train_views.py --minutes 60 --out ckpt_views.pt
    python train_views.py --minutes 60 --out ckpt_views_control.pt --control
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

from convention import sample  # noqa: E402
from model import loss_fn  # noqa: E402
from train_convention import load_conv  # noqa: E402
from graphs_model import GraphsClusterer  # noqa: E402
from views_model import ViewsClusterer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# Asher (Dec 19): lean on high-D data. 2-D is 2 of 13 draws (s1 used 4 of 12).
DIMS_HD = [2, 2, 3, 4, 5, 6, 8, 10, 12, 12, 16, 16, 16]
GAUSS_FRAC = 0.15  # overlapping Gaussians (component convention), helped real high-D dev data on Dec 19


def puzzle_batch(bs, r):
    """-> xp [bs, n, 16], yp [bs, n], xa [bs, N, 16], c. N = all points (800-8,000), n = the labelled sample (128-800)."""
    D = int(r.choice(DIMS_HD))
    N = int(np.exp(r.uniform(np.log(800), np.log(8000))))
    n = int(r.integers(128, 801))
    if r.random() < GAUSS_FRAC:
        from convention import gauss_mix

        c = 1
        got = [gauss_mix(N, r, D) for _ in range(bs)]
    else:
        c = int(r.random() < 0.5)
        got = [sample(N, r, D, c) for _ in range(bs)]
    m = min(len(x) for x, _ in got)  # a generator can return a few points more or less than asked
    n = min(n, m)
    xp, yp, xa = [], [], []
    for x, y in got:
        keep = r.permutation(len(x))[:m]  # random subset, never a slice (points may be ordered by cluster)
        x, y = x[keep], y[keep]
        xa.append(x), xp.append(x[:n]), yp.append(y[:n])  # already shuffled, so the first n are a random sample
    return np.stack(xp), np.stack(yp), np.stack(xa), c


class Stream(IterableDataset):
    def __init__(self, bs, seed):
        self.bs, self.seed = bs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            xp, yp, xa, c = puzzle_batch(self.bs, r)
            yield torch.from_numpy(xp), torch.from_numpy(yp), torch.from_numpy(xa), torch.tensor(c)


def run(model, xp, xa, c, control):
    f = torch.full(xp.shape[:2], float(c), device=xp.device)
    if control:
        return model(xp, f)
    return model(xp, f, xa, torch.ones(xa.shape[:2], dtype=torch.bool, device=xa.device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5, help="for the s1 weights")
    ap.add_argument("--lr-new", type=float, default=3e-4, help="for the new view parts")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--init", default="ckpt_conv_s1.pt")
    ap.add_argument("--out", default="ckpt_views.pt")
    ap.add_argument("--control", action="store_true", help="s1 alone on the same puzzles (no views)")
    ap.add_argument("--graphs", action="store_true", help="Asher's graphs model (graphs_model.py) instead of views")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="", help="continue from this checkpoint (model weights, step, elapsed time; optimizer restarts)")
    ap.add_argument("--resume-min", type=float, default=0.0, help="elapsed minutes, for checkpoints saved before elapsed time was recorded")
    ap.add_argument("--best-start", type=float, default=float("inf"), help="best validation loss so far (keeps _best.pt honest)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    base = load_conv(os.path.join(HERE, args.init), dev).train()
    model = base if args.control else (GraphsClusterer(base) if args.graphs else ViewsClusterer(base)).to(dev)
    new = [p for n, p in model.named_parameters() if not n.startswith("base.")] if not args.control else []
    old = [p for n, p in model.named_parameters() if args.control or n.startswith("base.")]
    opt = torch.optim.AdamW([{"params": old, "lr": args.lr, "base_lr": args.lr}] +
                            ([{"params": new, "lr": args.lr_new, "base_lr": args.lr_new}] if new else []), weight_decay=0.01)
    print(f"device {dev} | {'CONTROL (no views)' if args.control else ('GRAPHS model' if args.graphs else 'VIEWS model')} | params {sum(p.numel() for p in model.parameters()):,}"
          f" (new {sum(p.numel() for p in new):,}) | batch {args.bs}", flush=True)
    dl = DataLoader(Stream(args.bs, 11 + 1000 * args.seed), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(909)  # same validation puzzles for both runs
    val = [puzzle_batch(16, vr) for _ in range(8)]
    t0, step, ema, best = time.time(), 0, None, args.best_start
    budget = args.minutes * 60
    if args.resume:  # Dec 20: box 1 was restarted by its host twice; continue where the checkpoint left off
        ck = torch.load(os.path.join(HERE, args.resume), map_location=dev)
        model.load_state_dict(ck["model"])
        step = ck["step"]
        t0 = time.time() - 60 * ck.get("elapsed_min", args.resume_min)
        print(f"resumed from {args.resume}: step {step}, {(time.time() - t0) / 60:.1f} min elapsed (optimizer restarted)", flush=True)
    start_step = step
    marks = {f"_q{k}": k * budget / 4 for k in (1, 2, 3) if k * budget / 4 > time.time() - t0}  # 1/4, 1/2, 3/4 of the time

    def save(path):
        torch.save({"model": model.state_dict(), "views": not args.control, "graphs": args.graphs, "init": args.init, "step": step,
                    "elapsed_min": (time.time() - t0) / 60,
                    "args": torch.load(os.path.join(HERE, args.init), map_location="cpu")["args"]}, path)

    for xp, yp, xa, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * min(1, (step - start_step) / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        xp, yp, xa = xp.to(dev), yp.to(dev), xa.to(dev)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg, nl = run(model, xp, xa, int(c), args.control)
        loss, lp, _ = loss_fn(lg.float(), nl.float(), yp)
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
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                vl = np.mean([loss_fn(*[t.float() for t in run(model, torch.from_numpy(a).to(dev), torch.from_numpy(xx).to(dev), cc, args.control)],
                                      torch.from_numpy(b).to(dev))[1] for a, b, xx, cc in val])
            gate = "" if args.control else (f"  graph attention bias {model.g_bias.item():+.2f}  read-out size {model.pt_in.weight.norm().item():.2f}"
                                            if args.graphs else "  gates " + " ".join(f"{math.tanh(v):+.2f}" for v in model.gate.tolist()))
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}{gate}", flush=True)
            save(os.path.join(HERE, args.out))
            if vl < best:
                best = vl
                save(os.path.join(HERE, args.out.replace(".pt", "_best.pt")))
    save(os.path.join(HERE, args.out))
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

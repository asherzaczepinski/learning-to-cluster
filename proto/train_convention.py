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


class Adaptive(IterableDataset):
    """Each batch is one puzzle kind, picked by the current curriculum weights (curriculum.py)."""

    def __init__(self, bs, seed, ks, base, wpath, real):
        self.bs, self.seed, self.ks, self.base, self.wpath, self.real = bs, seed, ks, base, wpath, real

    def __iter__(self):
        from curriculum import batch_kind, read_weights

        info = torch.utils.data.get_worker_info()
        r = np.random.default_rng([self.seed, info.id if info else 0])
        pool = qual = None
        if self.real:
            sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
            from puzzles import load_pool, quality_weights

            pool = load_pool("train")
            qual = quality_weights(pool)
        w, t = read_weights(self.wpath, self.ks, self.base), 0
        while True:
            t += 1
            if t % 20 == 0:
                w = read_weights(self.wpath, self.ks, self.base)
            k = int(r.choice(len(self.ks), p=w / w.sum()))
            x, y, c = batch_kind(self.bs, int(r.integers(128, 401)), r, self.ks[k], pool, qual)
            yield torch.from_numpy(x), torch.from_numpy(y), torch.tensor(c), torch.tensor(k)


class Stream(IterableDataset):
    def __init__(self, bs, seed, real_frac=0.0, gauss_frac=0.0):
        self.bs, self.seed, self.real_frac, self.gauss_frac = bs, seed, real_frac, gauss_frac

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
            if self.gauss_frac and r.random() < self.gauss_frac:  # overlapping Gaussians, component convention
                from convention import gauss_mix

                D = int(r.choice([2, 3, 4, 5, 6, 8, 10, 12, 16]))
                xs, ys = zip(*(gauss_mix(n, r, D) for _ in range(self.bs)))
                yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.tensor(1)
                continue
            if pool and r.random() < self.real_frac:  # a batch of REAL puzzles (class = cluster), component convention
                xs, ys = zip(*(puzzle(n, r, pool)[:2] for _ in range(self.bs)))
                yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.tensor(1)
            else:
                x, y, c = batch(self.bs, n, r)
                yield torch.from_numpy(x), torch.from_numpy(y), torch.tensor(c)


def load_conv(path, dev):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True, density=ck.get("density", False))
    if ck.get("slots"):
        from slots import SlotHead

        m.slots = SlotHead(a["d"])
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
    ap.add_argument("--gauss-frac", type=float, default=0.0, help="share of batches of overlapping Gaussians (convention.gauss_mix)")
    ap.add_argument("--slots", action="store_true", help="add Asher's direct-assignment head (slots.py) and train it")
    ap.add_argument("--scratch", action="store_true", help="new model from random init (size from --d/--layers/--heads), one-stage training on the switch mix")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast on CUDA")
    ap.add_argument("--freeze-encoder", action="store_true", help="train only the slot head (encoder + pair head fixed)")
    ap.add_argument("--slot-weight", type=float, default=1.0)
    ap.add_argument("--density", action="store_true", help="add local-density inputs (3 channels, start at zero weight)")
    ap.add_argument("--adaptive", action="store_true", help="curriculum: practise more of what the model is still learning (curriculum.py); real data = repaired + quality-weighted")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(31 + 1000 * args.seed)
    if args.scratch:
        from hd import DMAX

        a = {"d": args.d, "layers": args.layers, "heads": args.heads, "in_dim": DMAX, "sigma": 1.0}
        model = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True, density=args.density)
        print(f"from scratch: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
    else:
        ck = torch.load(os.path.join(HERE, "ckpt_universal.pt"), map_location="cpu")
        a = ck["args"]
        model = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True, density=args.density)
        if args.init:
            ick = torch.load(args.init, map_location="cpu")
            sd = dict(ick["model"])
            sd = {k: v for k, v in sd.items() if not k.startswith("slots.")}
            if args.density and not ick.get("density", False):  # new density inputs start with no effect
                w = sd["inp.0.weight"]
                sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], len(PairClusterer.DENSITY_K))], 1)
            model.load_state_dict(sd)
            print("continuing from", args.init, "| density inputs" if args.density else "", flush=True)
        else:
            sd = dict(ck["model"])
            w = sd["inp.0.weight"]
            sd["inp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)  # switch starts with no effect
            model.load_state_dict(sd)
    if args.slots:
        from slots import SlotHead

        model.slots = SlotHead(a["d"])
        if args.init and any(k.startswith("slots.") for k in ick["model"]):
            model.slots.load_state_dict({k[6:]: v for k, v in ick["model"].items() if k.startswith("slots.")})
    model.to(dev)
    if args.freeze_encoder:
        for nm, p in model.named_parameters():
            p.requires_grad = nm.startswith("slots.")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    tracker = None
    if args.adaptive:
        from curriculum import Tracker, base_mix, kinds

        ks = kinds(args.real_frac > 0)
        base = base_mix(ks, args.real_frac)
        tracker = Tracker(ks, base, args.out.replace(".pt", "_curriculum.json"))
        tracker.write()
        dl = DataLoader(Adaptive(args.bs, 7 + 1000 * args.seed, ks, base, tracker.path, args.real_frac > 0), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    else:
        dl = DataLoader(Stream(args.bs, 7 + 1000 * args.seed, args.real_frac, args.gauss_frac), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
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
        if args.adaptive:  # held-out real puzzles whose (repaired) labels really are clusters
            from puzzles import repaired_puzzle

            vc = []
            while len(vc) < 48:
                o = repaired_puzzle(300, vr, hp, tries=30)
                if o is not None:
                    vc.append(o[:2])
            val_real = [(np.stack([a for a, _ in vc[i:i + 16]]), np.stack([b for _, b in vc[i:i + 16]]), 1) for i in range(0, 48, 16)]
    t0, step, ema, sema = time.time(), 0, None, 0.0
    budget = args.minutes * 60
    print(f"device {dev} | fine-tuning universal with a definition switch | batch {args.bs}", flush=True)
    best = float("inf")
    for item in dl:
        x, y, c = item[:3]
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, step / (1500 if args.scratch else 200)) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        x, y = x.to(dev), y.to(dev)
        f = torch.full(x.shape[:2], float(c), device=dev)
        model.train()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if (args.amp and dev == "cuda") else torch.autocast("cpu", enabled=False)
        amp.__enter__()
        if args.slots:
            from slots import slot_loss

            h = model.encode(x, f)
            u = torch.nn.functional.normalize(model.pair(h), dim=-1)
            lg, nl = model.temp.exp() * (u @ u.transpose(1, 2)) + model.bias, model.noise(h).squeeze(-1)
            loss, lp, _ = loss_fn(lg, nl, y)
            sl = slot_loss(model.slots(h), y)
            loss = (0 * loss if args.freeze_encoder else loss) + args.slot_weight * sl
            sema = sl.item() if step == 0 else 0.98 * sema + 0.02 * sl.item()
        else:
            lg, nl = model(x, f)
            loss, lp, _ = loss_fn(lg, nl, y)
        amp.__exit__(None, None, None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = lp if ema is None else 0.98 * ema + 0.02 * lp
        if tracker is not None:
            tracker.update(tracker.ks[int(item[3])], lp)
            if step % 100 == 0:
                tracker.write()
        step += 1
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(*model(torch.from_numpy(xx).to(dev), torch.full(xx.shape[:2], float(cc), device=dev)), torch.from_numpy(yy).to(dev))[1] for xx, yy, cc in val])
                vr_l = np.mean([loss_fn(*model(torch.from_numpy(xx).to(dev), torch.full(xx.shape[:2], 1.0, device=dev)), torch.from_numpy(yy).to(dev))[1] for xx, yy, _ in val_real]) if val_real else float("nan")
            sv = ""
            if args.slots:
                from slots import slot_loss

                with torch.no_grad():
                    sv = "  slot train %.4f val %.4f" % (sema, np.mean([slot_loss(model.slots(model.encode(torch.from_numpy(xx).to(dev), torch.full(xx.shape[:2], float(cc), device=dev))), torch.from_numpy(yy).to(dev)).item() for xx, yy, cc in val]))
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val synthetic {vl:.4f}  val held-out REAL {vr_l:.4f}{sv}", flush=True)
            torch.save({"model": model.state_dict(), "args": a, "focus": True, "density": args.density, "slots": args.slots, "step": step}, args.out)
            score = vl + (vr_l if val_real else 0.0)  # model selection on held-out data only, never the benchmark
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "args": a, "focus": True, "density": args.density, "slots": args.slots, "step": step}, args.out.replace(".pt", "_best.pt"))
            if tracker is not None and step % 1000 == 0:
                w = tracker.weights()
                print("   practice mix: " + "  ".join(f"{k} {w[k]:.0%}" for k in sorted(w, key=w.get, reverse=True)[:8]), flush=True)
    torch.save({"model": model.state_dict(), "args": a, "focus": True, "density": args.density, "slots": args.slots, "step": step}, args.out)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

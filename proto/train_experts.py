"""Train the two-experts model (experts_model.py) on the overlap practice mix (train_overlap.py: 50% overlapping
many-group blobs, 30% shapes, 20% real pool tables). The shape expert starts from --init and learns slowly; the gate
and the BIC temperature learn fast. Checkpoints at 1/4, 1/2, 3/4 of the time (_q1-_q3), _best by validation loss.

    python train_experts.py --init ckpt_vbig_control_q2.pt --out ckpt_experts.pt --minutes 240
    python train_experts.py smoke      # GPU GMM vs scikit-learn GMM + BIC on a few puzzles, and step speed
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_overlap  # noqa: E402,F401  (installs the overlap practice mix into train_views)
import train_views as tv  # noqa: E402
from experts_model import ExpertsClusterer, gmm_fits, gmm_pairs  # noqa: E402
from model import decode, loss_fn  # noqa: E402
from train_convention import load_conv  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"


def smoke():
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture

    r = np.random.default_rng(5)
    for i in range(8):
        xp, yp, _, c = tv.puzzle_batch(2, r)
        x = torch.from_numpy(xp).to(dev)
        t0 = time.time()
        Rs, bic = gmm_fits(x)
        torch.cuda.synchronize()
        dt = time.time() - t0
        P = gmm_pairs(Rs, bic, torch.tensor(1.0, device=dev))[0].cpu().numpy()
        lab = decode(P, np.zeros(len(P), bool))
        xs = xp[0][:, (xp[0].var(0) > 1e-8)]
        best, gl = np.inf, None
        for k in range(1, 11):
            g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(xs)
            if g.bic(xs) < best:
                best, gl = g.bic(xs), g.predict(xs)
        print(f"puzzle {i}: n {xp.shape[1]} D {xs.shape[1]} true k {len(set(yp[0].tolist()))} | GPU GMM: k {len(set(lab.tolist()))} ARI {adjusted_rand_score(yp[0], lab):.3f} "
              f"({dt:.2f}s for 2) | sklearn GMM+BIC: k {len(set(gl.tolist()))} ARI {adjusted_rand_score(yp[0], gl):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=240)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--init", default="ckpt_vbig_control_q2.pt")
    ap.add_argument("--out", default="ckpt_experts.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    model = ExpertsClusterer(load_conv(os.path.join(HERE, args.init), dev).train()).to(dev)
    old = [p for n, p in model.named_parameters() if n.startswith("base.")]
    new = [p for n, p in model.named_parameters() if not n.startswith("base.")]
    opt = torch.optim.AdamW([{"params": old, "lr": args.lr, "base_lr": args.lr}, {"params": new, "lr": args.lr_new, "base_lr": args.lr_new}], weight_decay=0.01)
    print(f"device {dev} | EXPERTS model | params {sum(p.numel() for p in model.parameters()):,} (new {sum(p.numel() for p in new):,}) | batch {args.bs}", flush=True)
    dl = DataLoader(tv.Stream(args.bs, 23), batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4)
    vr = np.random.default_rng(909)
    val = [tv.puzzle_batch(16, vr) for _ in range(8)]
    t0, step, ema, best = time.time(), 0, None, float("inf")
    budget = args.minutes * 60
    marks = {f"_q{k}": k * budget / 4 for k in (1, 2, 3)}

    def save(path):
        torch.save({"model": model.state_dict(), "experts": True, "init": args.init, "step": step, "elapsed_min": (time.time() - t0) / 60}, path)

    def run(xp, c):
        f = torch.full(xp.shape[:2], float(c), device=xp.device)
        return model(xp, f)

    for xp, yp, _, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.95 + 0.05)
        xp, yp = xp.to(dev), yp.to(dev)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg, nl = run(xp, int(c))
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
        if step % 100 == 0:
            model.eval()
            vls, gs = [], []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                for a, b, _, cc in val:
                    xa = torch.from_numpy(a).to(dev)
                    lgv, nlv, _, gv = model(xa, torch.full(xa.shape[:2], float(cc), device=dev), parts=True)
                    vls.append(loss_fn(lgv.float(), nlv.float(), torch.from_numpy(b).to(dev))[1])
                    gs.append(gv.float().mean().item())
            vl = float(np.mean(vls))
            print(f"step {step:6d}  {el / 60:5.1f} min  train {ema:.4f}  val {vl:.4f}  mean gate (share given to shapes) {np.mean(gs):.2f}"
                  f"  weights {' '.join(f'{v:+.2f}' for v in model.w.tolist())}  T {model.logT.exp().item():.2f}", flush=True)
            save(os.path.join(HERE, args.out))
            if vl < best:
                best = vl
                save(os.path.join(HERE, args.out.replace(".pt", "_best.pt")))
    save(os.path.join(HERE, args.out))
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["smoke"]:
        smoke()
    else:
        main()

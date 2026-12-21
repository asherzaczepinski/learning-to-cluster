"""Find where NaN first appears in experts training (Dec 20 debug)."""
import os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_overlap  # noqa
import mix_balanced  # noqa
from experts_full import FullExperts
import train_views as tv
from experts_model import gmm_fits, gmm_pairs, ExpertsClusterer
from model import loss_fn
from train_convention import load_conv
dev = "cuda"
r = np.random.default_rng(23)
m = FullExperts(load_conv(os.path.join(HERE, "ckpt_vbig_control_q2.pt"), dev).train()).to(dev)
for i in range(60):
    xp, yp, _, c = tv.puzzle_batch(12, r)
    x = torch.from_numpy(xp).to(dev)
    bad_in = (~torch.isfinite(x)).any().item()
    bad_R, bad_bic = [], False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg, nl, Pg, g = m(x, torch.full(x.shape[:2], float(c), device=dev), parts=True)
    loss = loss_fn(lg.float(), nl.float(), torch.from_numpy(yp).to(dev))[0]
    m.zero_grad(); loss.backward()
    gbad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    if bad_in or bad_R or bad_bic or not torch.isfinite(loss) or gbad:
        used = (x.var(1) > 1e-8).any(0).sum().item()
        print(f"batch {i}: c {int(c)} n {xp.shape[1]} D used {used} groups {len(set(yp[0].tolist()))} | input bad {bad_in} | bad R at k-index {bad_R} | bic bad {bad_bic} {bic[0].tolist() if bad_bic else ''}"
              f" | Pg finite {torch.isfinite(Pg).all().item()} | loss {loss.item():.4f} | bad grads {gbad[:4]}", flush=True)
print("done; last expert shares", g.float().mean((0, 2, 3)).tolist(), "experts finite", torch.isfinite(Pg).all().item())

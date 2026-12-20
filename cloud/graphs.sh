#!/bin/bash
# Box 5 (Dec 20): Asher's graphs model (one histogram token per dimension + points, big's 12 plain blocks), 4 h,
# same puzzles and settings as the views runs, so the views control's 2 h / 4 h checkpoints are its fair comparison.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - > graphs_smoke.txt 2>&1 <<'PY'
import torch, numpy as np
from train_convention import load_conv
from graphs_model import GraphsClusterer
from train_views import puzzle_batch
from model import loss_fn
dev = "cuda"
big = load_conv("ckpt_big.pt", dev).eval(); gm = GraphsClusterer(load_conv("ckpt_big.pt", dev)).to(dev).eval()
r = np.random.default_rng(0)
xp, yp, xa, c = [torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v for v in puzzle_batch(4, r)]
f = torch.full(xp.shape[:2], float(c), device=dev)
with torch.no_grad():
    a, _ = big(xp, f); b, _ = gm(xp, f, xa, torch.ones(xa.shape[:2], dtype=torch.bool, device=dev))
print("max |graphs - big| at init:", (a - b).abs().max().item())
gm.train(); opt = torch.optim.AdamW(gm.parameters(), 1e-4)
for s in range(3):
    xp, yp, xa, c = [torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v for v in puzzle_batch(12, r)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg, nl = gm(xp, torch.full(xp.shape[:2], float(c), device=dev), xa, torch.ones(xa.shape[:2], dtype=torch.bool, device=dev))
    loss, lp, _ = loss_fn(lg.float(), nl.float(), yp); opt.zero_grad(); loss.backward(); opt.step()
print("train steps ok, peak GB %.1f, g_bias grad %s" % (torch.cuda.max_memory_allocated() / 1e9, gm.g_bias.grad))
PY
python train_views.py --graphs --init ckpt_big.pt --out ckpt_graphs.pt --minutes 240 --workers 20 --bs 12 > graphs_train_log.txt 2>&1
MODELS='{"GRAPHS, 1 h": ["ckpt_graphs_q1.pt", true, 800], "GRAPHS, 2 h": ["ckpt_graphs_q2.pt", true, 800], "GRAPHS, 3 h": ["ckpt_graphs_q3.pt", true, 800], "GRAPHS, 4 h": ["ckpt_graphs.pt", true, 800]}' \
  OUT=eval_graphs OMP_NUM_THREADS=4 python eval_views_model.py > eval_graphs_log.txt 2>&1
touch /root/DONE2

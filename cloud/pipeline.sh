#!/bin/bash
# Box 6 (Dec 20): Asher's pipeline (combo of the night's ideas). Planner (per-dimension blur + weight) trained 2 h
# through frozen s1; then picker practice data, picker, and the dev check of the whole pipeline.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - > pipeline_smoke.txt 2>&1 <<'PY'
import torch, numpy as np
from train_convention import load_conv
from pipeline_model import Planner, transform
from train_views import puzzle_batch
from model import loss_fn
dev = "cuda"
s1 = load_conv("ckpt_conv_s1.pt", dev).eval(); plan = Planner().to(dev)
r = np.random.default_rng(0)
xp, yp, xa, c = puzzle_batch(12, r)
xp, yp, xa = [torch.from_numpy(v).to(dev) for v in (xp, yp, xa)]
ma = torch.ones(xa.shape[:2], dtype=torch.bool, device=dev); f = torch.full(xp.shape[:2], float(c), device=dev)
blur, w, live, _ = plan(xa, ma, xp); z = transform(xp, xa, ma, blur, w, live)
with torch.no_grad():
    a, _ = s1(xp, f); b, _ = s1(z, f)
print("pipeline vs s1 at init: max |diff| of pair logits", (a - b).abs().max().item(), "| mean blur", blur.sum().item() / live.sum().item())
lg, nl = s1(z, f); loss = loss_fn(lg.float(), nl.float(), yp)[0]; loss.backward()
print("blur/weight head gets gradient:", plan.head.weight.grad.abs().sum().item() > 0, "| peak GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9))
PY
python train_pipeline.py --minutes 120 --out ckpt_planner.pt > pipeline_train_log.txt 2>&1
OMP_NUM_THREADS=1 python picker.py gen ckpt_planner.pt 6000 > picker_gen_log.txt 2>&1
OMP_NUM_THREADS=4 python picker.py train > picker_train_log.txt 2>&1
OMP_NUM_THREADS=1 python picker.py eval ckpt_planner.pt > eval_pipeline_log.txt 2>&1
touch /root/DONE2

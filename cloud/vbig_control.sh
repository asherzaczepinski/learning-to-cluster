#!/bin/bash
# Box 2 (Dec 19-20): CONTROL for Asher's views model: the big model trained on exactly the same puzzles for the same
# 8 hours, no views. Then dev scores of the control checkpoints and the untrained baselines.
cd /root/ltc/proto
for i in $(seq 1 180); do [ -f /root/ltc/cloud/vbig_bs.txt ] && break; sleep 20; done  # set after the smoke test
BS=$(cat /root/ltc/cloud/vbig_bs.txt 2>/dev/null || echo 8)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train_views.py --init ckpt_big.pt --out ckpt_vbig_control.pt --minutes 480 --workers 20 --bs $BS --control > vbig_control_log.txt 2>&1
MODELS='{"s1 (no extra training), 400 points": ["ckpt_conv_s1.pt", false, 400], "big (no extra training), 800 points": ["ckpt_big.pt", false, 800], "control, 2 h": ["ckpt_vbig_control_q1.pt", false, 800], "control, 4 h": ["ckpt_vbig_control_q2.pt", false, 800], "control, 6 h": ["ckpt_vbig_control_q3.pt", false, 800], "control, 8 h": ["ckpt_vbig_control.pt", false, 800]}' \
  OUT=eval_vbig_control python eval_views_model.py > eval_vbig_control_log.txt 2>&1
touch /root/DONE2

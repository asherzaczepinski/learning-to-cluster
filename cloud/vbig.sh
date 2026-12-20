#!/bin/bash
# Box 1 (Dec 19-20): Asher's views model built on the big model, 8 hours. Control runs on box 2 (cloud/vbig_control.sh).
# Batch size: BS from cloud/vbig_bs.txt (chosen by the smoke test; the control uses the same).
cd /root/ltc/proto
[ -f /root/DONE3 ] || { python views.py > views_log.txt 2>&1; touch /root/DONE3; }
BS=$(cat /root/ltc/cloud/vbig_bs.txt 2>/dev/null || echo 8)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train_views.py --init ckpt_big.pt --out ckpt_vbig.pt --minutes 480 --workers 20 --bs $BS > vbig_train_log.txt 2>&1
MODELS='{"VIEWS, 2 h": ["ckpt_vbig_q1.pt", true, 800], "VIEWS, 4 h": ["ckpt_vbig_q2.pt", true, 800], "VIEWS, 6 h": ["ckpt_vbig_q3.pt", true, 800], "VIEWS, 8 h": ["ckpt_vbig.pt", true, 800]}' \
  OUT=eval_vbig python eval_views_model.py > eval_vbig_log.txt 2>&1
touch /root/DONE4

#!/bin/bash
# Dec 20: fine-tune the main model on overlapping many-group blobs + shapes + real pool tables (train_overlap.py),
# 4 h, then check every checkpoint against GMM + BIC (overlap_check.py; gate written in that file before the run).
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pip install -q pandas pyarrow >/dev/null 2>&1
python train_overlap.py --init ckpt_vbig_control_q2.pt --out ckpt_overlap.pt --minutes 240 --workers 20 --bs 12 --control > overlap_train_log.txt 2>&1
MODELS="ckpt_vbig_control_q2.pt ckpt_overlap_q1.pt ckpt_overlap_q2.pt ckpt_overlap_q3.pt ckpt_overlap.pt ckpt_overlap_best.pt" python overlap_check.py > overlap_check_log.txt 2>&1
touch /root/DONE2

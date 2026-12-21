#!/bin/bash
# Dec 20: Asher's full experts model (shapes transformer, bells, sphere, neighbours, graph; attention gate over
# experts; every expert starts at 1/5) on the balanced six-family mix, 4 h; then the check (gate in overlap_check.py).
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python train_experts.py --full --init ckpt_vbig_control_q2.pt --out ckpt_full.pt --minutes 240 > full_train_log.txt 2>&1
MODELS="ckpt_vbig_control_q2.pt ckpt_full_q1.pt ckpt_full_q2.pt ckpt_full_q3.pt ckpt_full.pt ckpt_full_best.pt" python overlap_check.py > full_check_log.txt 2>&1
cp results/overlap_check.md results/full_check.md; cp results/overlap_check.json results/full_check.json
touch /root/DONE2

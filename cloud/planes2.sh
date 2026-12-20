#!/bin/bash
# Box 4 (Dec 20): Asher's every-pair model, FULL version (learned blur per plane + final transformer), frozen s1.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python train_planes.py --v2 --minutes 240 --bs 8 --out ckpt_planes2.pt > planes2_train_log.txt 2>&1
V2=1 OMP_NUM_THREADS=4 python eval_planes.py ckpt_planes2_q1.pt ckpt_planes2_q2.pt ckpt_planes2_q3.pt ckpt_planes2.pt > eval_planes2_log.txt 2>&1
touch /root/DONE2

#!/bin/bash
# Box 3 (Dec 20): Asher's every-pair model. Train the focus transformer on frozen s1 for 150 min, then dev check.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # forked data workers + BLAS threads hung on Dec 20
python train_planes.py --minutes 240 --out ckpt_planes.pt > planes_train_log.txt 2>&1
OMP_NUM_THREADS=4 python eval_planes.py ckpt_planes_q1.pt ckpt_planes_q2.pt ckpt_planes_q3.pt ckpt_planes.pt > eval_planes_log.txt 2>&1
touch /root/DONE2

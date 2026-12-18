#!/bin/bash
# Runs ON the rented GPU: continue the definition-switch model with REAL OpenML datasets mixed in
# (35% of batches, component convention), bigger batches. Held-out real datasets are tracked in the log.
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # 14 workers x 16 threads stalled the first run
pip install -q pandas pyarrow >/dev/null 2>&1
python train_convention.py --init ckpt_conv_s1.pt --real-frac 0.35 --minutes ${RM_MIN:-60} --bs 48 --workers 12 --lr 1.5e-4 --out ckpt_real.pt > /root/realmix.log 2>&1
cp /root/realmix.log /root/ltc/proto/realmix_log.txt
touch /root/DONE2

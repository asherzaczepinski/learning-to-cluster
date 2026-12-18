#!/bin/bash
# Runs ON the rented GPU: continue the definition-switch model with ADAPTIVE training data
# (curriculum.py: practise more of what it is still learning) + repaired, quality-weighted real data.
# Refuses to train if any benchmark dataset is found in the real pool (leak_check.py).
cd /root/ltc/realpool
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pip install -q pandas pyarrow scipy scikit-learn >/dev/null 2>&1
if ! python leak_check.py > /root/leak_check.txt 2>&1; then
  cp /root/leak_check.txt /root/ltc/proto/adaptive_log.txt; touch /root/DONE2; exit 1
fi
cd /root/ltc/proto
python train_convention.py --init ckpt_conv_s1.pt --adaptive --real-frac 0.3 --minutes ${RM_MIN:-60} --bs 48 --workers 12 --lr 1.5e-4 --out ckpt_adapt.pt > /root/adaptive.log 2>&1
cat /root/leak_check.txt /root/adaptive.log > /root/ltc/proto/adaptive_log.txt
touch /root/DONE2

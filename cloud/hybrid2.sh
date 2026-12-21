#!/bin/bash
# Hybrid v2 (Dec 20): entropy features, varied switch training, cautious margin; then the DEV check.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python hybrid2.py gen 480 > hybrid2_gen_log.txt 2>&1
OMP_NUM_THREADS=4 python hybrid2.py train > hybrid2_train_log.txt 2>&1
python hybrid2.py eval > hybrid2_eval_log.txt 2>&1
touch /root/DONE2

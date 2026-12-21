#!/bin/bash
# GMM-first hybrid (Dec 20): switch training data (training pool + fresh synthetic), switch, DEV check.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python hybrid.py gen 240 > hybrid_gen_log.txt 2>&1
OMP_NUM_THREADS=4 python hybrid.py train > hybrid_train_log.txt 2>&1
python hybrid.py eval > hybrid_eval_log.txt 2>&1
touch /root/DONE2

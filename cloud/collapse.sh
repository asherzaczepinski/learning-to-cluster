#!/bin/bash
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python collapse_check.py > collapse_log.txt 2>&1
touch /root/DONE2

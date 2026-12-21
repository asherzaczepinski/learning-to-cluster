#!/bin/bash
# Runs ON the rented GPU (Dec 21): why the bells expert is weak alone (proto/bells_check.py). Dev only, spent sets.
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results
python bells_check.py > bells_check_log.txt 2>&1
touch /root/DONE2

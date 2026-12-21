#!/bin/bash
# Runs ON the rented GPU (Dec 21): Asher's hard picker (picker/PLAN.md). Smoke -> practice problems -> CV + gate.
# Every log file always exists so the launcher's pull never waits on a missing file.
cd /root/ltc/picker
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results; touch smoke_log.txt gen_log.txt train_log.txt
python pick.py smoke > smoke_log.txt 2>&1 && grep -q "SMOKE OK" smoke_log.txt \
  && MINUTES=60 python pick.py gen > gen_log.txt 2>&1 \
  && python pick.py train > train_log.txt 2>&1
echo "exit $?" >> train_log.txt
touch /root/DONE2

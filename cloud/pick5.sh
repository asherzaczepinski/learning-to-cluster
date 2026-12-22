#!/bin/bash
# Runs ON the rented box (picker5/PLAN.md): v5 candidates V0-V4 on v4's practice file, gate, adoption. CPU only.
# Every log file always exists so the launcher's pull never waits on a missing file.
cd /root/ltc/picker5
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1   # parallel over models instead
mkdir -p results; touch smoke5_log.txt train5_log.txt
pip install -q -r ../picker4/requirements.txt > results/pip_log.txt 2>&1
python -c "import sklearn; assert sklearn.__version__ == '1.6.1', sklearn.__version__" \
  && SMOKE=1 python pick5.py train > smoke5_log.txt 2>&1 && grep -q "TRAIN5 DONE" smoke5_log.txt \
  && python pick5.py train > train5_log.txt 2>&1
echo "exit $?" >> train5_log.txt
tar czf results5.tgz results smoke5_log.txt train5_log.txt   # one file to pull, whatever the outcome
touch /root/DONE2

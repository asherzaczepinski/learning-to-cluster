#!/bin/bash
# Runs ON the rented GPU (picker4/PLAN.md): smoke -> practice problems -> versions A/B/C, CV, gate.
# Every log file always exists so the launcher's pull never waits on a missing file.
cd /root/ltc/picker4
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p results; touch smoke_log.txt gen_log.txt train_log.txt
TV=$(python -c "import torch; print(torch.__version__)")
pip install -q -r requirements.txt > results/pip_log.txt 2>&1
python -c "import torch; assert torch.__version__ == '$TV'" \
  && python pick4.py smoke > smoke_log.txt 2>&1 && grep -q "SMOKE OK" smoke_log.txt \
  && MINUTES=150 python pick4.py gen > gen_log.txt 2>&1 \
  && python pick4.py train > train_log.txt 2>&1
echo "exit $?" >> train_log.txt
tar czf results4.tgz results smoke_log.txt gen_log.txt train_log.txt   # one file to pull, whatever the outcome
touch /root/DONE2

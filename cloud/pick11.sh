#!/bin/bash
# Runs ON the rented GPU (picker11/PLAN.md): test 10's spent sets -> practice problems; arms R0/A1/A2/B/B-; gate.
cd /root/ltc/picker11
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p results; touch smoke11_log.txt gen11_log.txt train11_log.txt
TV=$(python -c "import torch; print(torch.__version__)")
pip install -q -r ../picker4/requirements.txt > results/pip_log.txt 2>&1
(cd ../final10 && sha256sum -c FROZEN_SHA256.txt 2>/dev/null | grep -v "synth\|manifest_synth" | grep -vc ": OK" > /root/sha_bad.txt)
python -c "import torch, sklearn; assert torch.__version__ == '$TV' and sklearn.__version__ == '1.6.1'" \
  && [ "$(cat /root/sha_bad.txt)" = "0" ] \
  && SMOKE=1 python pick11.py train > smoke11_log.txt 2>&1 && grep -q "TRAIN11 DONE" smoke11_log.txt \
  && MINUTES=60 python pick11.py gen > gen11_log.txt 2>&1 && grep -q "GEN11 DONE" gen11_log.txt \
  && python pick11.py train > train11_log.txt 2>&1
echo "exit $?" >> train11_log.txt
tar czf results11.tgz results/cv11.md results/cv11.json results/practice10.npz results/pip_log.txt smoke11_log.txt gen11_log.txt train11_log.txt results/cv11_smoke.md 2>/dev/null
touch /root/DONE2

#!/bin/bash
# Runs ON the rented GPU: test 5 (final5/PREREGISTRATION.md).
cd /root/ltc
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fail(){ cat /root/*.log > /root/ltc/final5/test5_log.txt 2>/dev/null; echo "FAILED: $1" >> /root/ltc/final5/test5_log.txt; touch /root/DONE2; exit 1; }
pip install -q genieclust einops psutil tqdm joblib pandas gdown > /root/pip.log 2>&1
mkdir -p baselines/TabClustPFN/checkpoints
[ -f baselines/TabClustPFN/checkpoints/step-10000.ckpt ] || gdown -q 1GzZBgVXwOB8y9JM89xa7ln-la6v2sUO3 -O baselines/TabClustPFN/checkpoints/step-10000.ckpt > /root/gdown.log 2>&1
echo "feb7ab7ad21cd4702b57ce92338ace65f0d852ef1bc00653f2d7049a235095a2  baselines/TabClustPFN/checkpoints/step-10000.ckpt" | sha256sum -c > /root/ckpt_sha.log 2>&1 || fail "TabClustPFN checkpoint"
(cd final5 && sha256sum -c FROZEN_SHA256.txt > /root/sha.log 2>&1) || fail "test-5 data checksum"
cd final5
python run5.py smoke > /root/smoke.log 2>&1 || fail "smoke test (dev data)"
python run5.py run > /root/t5.log 2>&1 || fail "run"
python run5.py analyze > /root/analyze.log 2>&1 || fail "analyze"
cat /root/ckpt_sha.log /root/sha.log /root/smoke.log /root/t5.log /root/analyze.log > /root/ltc/final5/test5_log.txt
touch /root/DONE2

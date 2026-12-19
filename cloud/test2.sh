#!/bin/bash
# Runs ON the rented GPU: the second pre-registered test (final2/PREREGISTRATION.md).
cd /root/ltc
ulimit -n 65536
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
pip install -q genieclust einops psutil tqdm joblib pandas > /root/pip.log 2>&1
fail(){ cat /root/*.log > /root/ltc/final2/test2_log.txt 2>/dev/null; echo "FAILED: $1" >> /root/ltc/final2/test2_log.txt; touch /root/DONE2; exit 1; }
# 1. the test data must be byte-identical to the frozen copy
(cd testsets2 && sha256sum -c FROZEN_SHA256.txt > /root/sha.log 2>&1) || fail "testsets2 checksum"
# 2. smoke test on 3 DEV datasets (never the test data) so a crash costs minutes, not the test
cd final2 && LIMIT=3 python run2.py ours dev > /root/smoke.log 2>&1 || fail "smoke test"
# 3. the test
python run2.py prepare > /root/t2.log 2>&1 || fail "prepare"
python run2.py ours t2 >> /root/t2.log 2>&1 || fail "ours"
cd /root/ltc && SUBSAMPLES=final/subsamples_t2.npz RAW_TAG=t2 DEVICE=cuda python baselines/run_baselines.py tabclustpfn > /root/tab.log 2>&1 || fail "tabclustpfn"
cd final2 && python analyze2.py > /root/analyze.log 2>&1 || fail "analyze"
cat /root/sha.log /root/smoke.log /root/t2.log /root/tab.log /root/analyze.log > /root/ltc/final2/test2_log.txt
touch /root/DONE2

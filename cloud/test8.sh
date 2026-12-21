#!/bin/bash
# Runs ON the rented GPU: test 8 (final8/PREREGISTRATION.md).
cd /root/ltc
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fail(){ cat /root/*.log > /root/ltc/final8/test8_log.txt 2>/dev/null; echo "FAILED: $1" >> /root/ltc/final8/test8_log.txt; touch /root/DONE2; exit 1; }
pip install -q scikit-learn scipy pandas joblib pyyaml torchsummary seaborn matplotlib tqdm > /root/pip.log 2>&1
pip install -q genieclust einops psutil gdown >> /root/pip.log 2>&1
mkdir -p baselines/TabClustPFN/checkpoints
[ -f baselines/TabClustPFN/checkpoints/step-10000.ckpt ] || gdown -q 1GzZBgVXwOB8y9JM89xa7ln-la6v2sUO3 -O baselines/TabClustPFN/checkpoints/step-10000.ckpt > /root/gdown.log 2>&1
echo "feb7ab7ad21cd4702b57ce92338ace65f0d852ef1bc00653f2d7049a235095a2  baselines/TabClustPFN/checkpoints/step-10000.ckpt" | sha256sum -c > /root/ckpt_sha.log 2>&1 || fail "TabClustPFN checkpoint"
C=2a0149f536e662ba594b86306f6e064209741cab
(git clone -q https://github.com/mrbakhtyari/ClustRecNet.git baselines/ClustRecNet && cd baselines/ClustRecNet && git checkout -q $C) > /root/crn.log 2>&1
(cd final8 && sed 's#ClustRecNet_ref/#ClustRecNet/models/#' CHECKPOINTS_SHA256.txt | grep -v "^#" | sha256sum -c > /root/sha.log 2>&1 && sha256sum -c FROZEN_SHA256.txt >> /root/sha.log 2>&1) || fail "test-8 data / picker / checkpoint checksum"
cd final8
python run8.py smoke > /root/smoke.log 2>&1 || fail "smoke test (dev data)"
python run8.py run > /root/t8.log 2>&1 || fail "run"
python run8.py analyze > /root/analyze.log 2>&1 || fail "analyze"
cat /root/crn.log /root/ckpt_sha.log /root/sha.log /root/smoke.log /root/t8.log /root/analyze.log > /root/ltc/final8/test8_log.txt
touch /root/DONE2

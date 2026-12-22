#!/bin/bash
# Runs ON the rented GPU: test 9 (final9/PREREGISTRATION.md). Stage 1 prepares the data and WAITS for /root/GO_RUN
# (written from the Mac after DEVIATIONS.md + FROZEN_SHA256.txt are pushed); stage 2 runs the test.
cd /root/ltc
ulimit -n 65536
L=/root/ltc/final9
fail(){ cat /root/*.log > $L/test9_log.txt 2>/dev/null; echo "FAILED: $1" >> $L/test9_log.txt; tar czf $L/stage.tgz -C $L data/manifest.json data/failed.txt prep_log.txt test9_log.txt 2>/dev/null; cp $L/stage.tgz $L/results9.tgz; touch /root/DONE2; exit 1; }
TV=$(python -c "import torch; print(torch.__version__)")
# stage 1: data (test 8's fixes: open_clip without deps, transformers < 4.50, batch decoding, caches cleared)
pip install -q --no-deps open_clip_torch timm ftfy > /root/pip.log 2>&1
pip install -q regex wcwidth datasets pandas scipy certifi ucimlrepo "transformers>=4.44,<4.50" "sentence-transformers>=3.0,<4" >> /root/pip.log 2>&1
pip install -q -r picker4/requirements.txt >> /root/pip.log 2>&1
python -c "import torch, open_clip, umap, leidenalg; assert torch.__version__ == '$TV'; assert torch.cuda.is_available()" >> /root/pip.log 2>&1 || fail "environment"
(cd final9 && python -X faulthandler prep9.py > prep_log.txt 2>&1) || fail "prep"
(cd final9 && sha256sum data/*.npz data/manifest.json > FROZEN_SHA256.box.txt)
tar czf $L/stage.tgz -C $L data/manifest.json prep_log.txt FROZEN_SHA256.box.txt $( [ -f $L/data/failed.txt ] && echo data/failed.txt )
touch /root/STAGE1
# wait (up to 3 h) for the Mac to push DEVIATIONS.md + FROZEN_SHA256.txt and release the run
for i in $(seq 1 360); do [ -f /root/GO_RUN ] && break; sleep 30; done
[ -f /root/GO_RUN ] || fail "never released"
# stage 2: the run
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
pip install -q joblib pyyaml torchsummary seaborn matplotlib tqdm genieclust einops psutil gdown >> /root/pip.log 2>&1
mkdir -p baselines/TabClustPFN/checkpoints
[ -f baselines/TabClustPFN/checkpoints/step-10000.ckpt ] || gdown -q 1GzZBgVXwOB8y9JM89xa7ln-la6v2sUO3 -O baselines/TabClustPFN/checkpoints/step-10000.ckpt > /root/gdown.log 2>&1
echo "feb7ab7ad21cd4702b57ce92338ace65f0d852ef1bc00653f2d7049a235095a2  baselines/TabClustPFN/checkpoints/step-10000.ckpt" | sha256sum -c > /root/ckpt_sha.log 2>&1 || fail "TabClustPFN checkpoint"
C=2a0149f536e662ba594b86306f6e064209741cab
(git clone -q https://github.com/mrbakhtyari/ClustRecNet.git baselines/ClustRecNet && cd baselines/ClustRecNet && git checkout -q $C) > /root/crn.log 2>&1
(cd final9 && sed 's#ClustRecNet_ref/#ClustRecNet/models/#' CHECKPOINTS_SHA256.txt | grep -v "^#" | sha256sum -c > /root/sha.log 2>&1 && sha256sum -c FROZEN_SHA256.txt >> /root/sha.log 2>&1) || fail "test-9 data / picker / checkpoint checksum"
cd final9
python run9.py smoke > /root/smoke.log 2>&1 || fail "smoke test (dev data)"
python run9.py run > /root/t9.log 2>&1 || fail "run"
python run9.py analyze > /root/analyze.log 2>&1 || fail "analyze"
cat /root/pip.log /root/crn.log /root/ckpt_sha.log /root/sha.log /root/smoke.log /root/t9.log /root/analyze.log > test9_log.txt
tar czf results9.tgz RESULTS.md results_tests.json raw9.json raw9_smoke.json test9_log.txt prep_log.txt
touch /root/DONE2

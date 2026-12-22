#!/bin/bash
# Runs ON the rented GPU: test 10 (final10/PREREGISTRATION.md). Stage 1 prepares the data and WAITS for /root/GO_RUN
# (written from the Mac after DEVIATIONS.md + FROZEN_SHA256.txt are pushed); stage 2 runs the test.
cd /root/ltc
ulimit -n 65536
L=/root/ltc/final10
fail(){ cat /root/*.log > $L/test10_log.txt 2>/dev/null; echo "FAILED: $1" >> $L/test10_log.txt; tar czf $L/stage.tgz -C $L data/manifest.json data/failed.txt prep_log.txt test10_log.txt 2>/dev/null; cp $L/stage.tgz $L/results10.tgz; touch /root/DONE2; exit 1; }
TV=$(python -c "import torch; print(torch.__version__)")
# stage 1: data (test 8's fixes: open_clip without deps, transformers < 4.50, batch decoding, caches cleared)
pip install -q --no-deps open_clip_torch timm ftfy > /root/pip.log 2>&1
pip install -q regex wcwidth datasets pandas scipy certifi ucimlrepo "transformers>=4.44,<4.50" "sentence-transformers>=3.0,<4" >> /root/pip.log 2>&1
pip install -q -r picker4/requirements.txt >> /root/pip.log 2>&1
pip install -q tifffile h5py openpyxl pyarrow rarfile >> /root/pip.log 2>&1   # raw table files (prep10.py)
(apt-get update -qq && apt-get install -y -qq libarchive-tools unrar-free) >> /root/pip.log 2>&1   # emg reserve: a RAR inside the UCI zip
python -c "import torch, open_clip, umap, leidenalg; assert torch.__version__ == '$TV'; assert torch.cuda.is_available()" >> /root/pip.log 2>&1 || fail "environment"
(cd final10 && python -X faulthandler prep10.py > prep_log.txt 2>&1) || fail "prep"
# shapes were built on the Mac (seeds 10000-10041); their checksums go into FROZEN_SHA256 with the real sets
(cd final10 && sha256sum data/*.npz data/manifest.json data/manifest_synth.json > FROZEN_SHA256.box.txt)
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
(cd final10 && sed 's#ClustRecNet_ref/#ClustRecNet/models/#' CHECKPOINTS_SHA256.txt | grep -v "^#" | sha256sum -c > /root/sha.log 2>&1 && sha256sum -c FROZEN_SHA256.txt >> /root/sha.log 2>&1) || fail "test-10 data / picker / checkpoint checksum"
cd final10
python run10.py smoke > /root/smoke.log 2>&1 || fail "smoke test (dev data)"
python run10.py run > /root/t10.log 2>&1 || fail "run"
python run10.py analyze > /root/analyze.log 2>&1 || fail "analyze"
# paper extras on DEVELOPMENT data (never test data; a failure here does not touch the test results)
(cd ../picker5 && timeout 3600 python extras5.py > /root/extras5.log 2>&1); cp ../picker5/results/extras5.md ../picker5/results/extras5.json . 2>/dev/null
cat /root/pip.log /root/crn.log /root/ckpt_sha.log /root/sha.log /root/smoke.log /root/t10.log /root/analyze.log /root/extras5.log > test10_log.txt
tar czf results10.tgz RESULTS.md results_tests.json raw10.json raw10_smoke.json test10_log.txt prep_log.txt $(ls extras5.md extras5.json 2>/dev/null)
touch /root/DONE2

#!/bin/bash
# Runs ON the rented box: EXPLORATORY ML2DAC comparison on test 10's data (final10/ml2dac_eval.py; NOT pre-registered,
# run after test 10's results were known), then the paper extras on development data (picker5/extras5.py, 2 h limit).
# CPU only (the GPU is not used). Launch from the Mac; *.npz is not uploaded by default and extras5 needs practice4.npz
# (test 10's data travels as final10/t10data.tgz):
#   EXP=cloud/ml2dac.sh EXTRA_RSYNC="--include picker4/results/practice4.npz" PULL="final10/ml2dac_results.tgz" \
#     MAX_HOURS=4 bash cloud/run_on_vast.sh --go
# Home: cd "Learning to Cluster" && tar xzf final10/ml2dac_results.tgz
cd /root/ltc
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
L=/root/ltc/final10
V=/root/ml2dac_venv
C=1e12f84eb04184c9bbbc9458bab2de4f56b5c71b   # ml2dac main, Dec 19 2026 (the authors' Python 3.11+ re-implementation)
MKR_SHA=a9c269013f030d3a762de614fc35a0ad03de2763172d53595c3f5403c7648877   # src/ml2dac/data/paper_mkr.json.gz at $C
rm -f $L/ML2DAC_EXPLORATORY.md $L/ml2dac_results.json $L/ml2dac_results.tgz picker5/results/extras5.md picker5/results/extras5.json   # no stale uploads
touch $L/ml2dac_log.txt /root/extras5.log
# main env: our scoring code and extras5, at the frozen versions (scikit-learn 1.6.1)
pip install -q -r picker4/requirements.txt joblib > /root/pip_main.log 2>&1
# test 10's frozen data (not rsynced as .npz): unpack and check against FROZEN_SHA256.txt
[ -f $L/data/acm_ccs.npz ] || (cd $L && tar xzf t10data.tgz)
(cd $L && sha256sum -c FROZEN_SHA256.txt > /root/sha.log 2>&1)
SHA_OK=$?
# ML2DAC in its own venv (its deps, optuna / pymfe / hdbscan, never touch the main env); scikit-learn pinned to ours
(GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/tschechlovdev/ml2dac.git baselines/ml2dac && cd baselines/ml2dac \
  && git checkout -q $C) > /root/ml2dac_pip.log 2>&1
echo "$MKR_SHA  baselines/ml2dac/src/ml2dac/data/paper_mkr.json.gz" | sha256sum -c >> /root/ml2dac_pip.log 2>&1
MKR_OK=$?
((python -m venv $V || (pip install -q virtualenv && python -m virtualenv $V)) && $V/bin/pip install -q --upgrade pip && $V/bin/pip install -q "scikit-learn==1.6.1" ./baselines/ml2dac) \
  >> /root/ml2dac_pip.log 2>&1
$V/bin/python -c "import sklearn, ml2dac; from ml2dac import ML2DAC, MetaKnowledgeRepository; assert sklearn.__version__ == '1.6.1'; print('ml2dac', ml2dac.__version__)" >> /root/ml2dac_pip.log 2>&1
ENV_OK=$?
$V/bin/pip freeze >> /root/ml2dac_pip.log 2>&1
nproc >> /root/ml2dac_pip.log
python -c "import sklearn; assert sklearn.__version__ == '1.6.1'" >> /root/pip_main.log 2>&1 \
  && [ $SHA_OK = 0 ] && [ $MKR_OK = 0 ] && [ $ENV_OK = 0 ] \
  && (cd $L && ML2DAC_PY=$V/bin/python ML2DAC_REPO=/root/ltc/baselines/ml2dac python ml2dac_eval.py > /root/ml2dac_eval.log 2>&1)
echo "ml2dac exit $? (sha $SHA_OK, mkr $MKR_OK, env $ENV_OK)" >> /root/ml2dac_eval.log
[ -f $L/ML2DAC_EXPLORATORY.md ] || printf "# ML2DAC on test 10's data: exploratory, not pre-registered, run after test 10's results were known\n\n**Not run: setup failed** (data checksums %s, MKR checksum %s, ML2DAC venv %s; 0 = ok). See ml2dac_log.txt.\n" $SHA_OK $MKR_OK $ENV_OK > $L/ML2DAC_EXPLORATORY.md
# only after it: paper extras on DEVELOPMENT data (never test data), 2 h limit; extras5 saves after every section
(cd picker5 && timeout 7200 python extras5.py > /root/extras5.log 2>&1)
echo "extras5 exit $?" >> /root/extras5.log
cp /root/extras5.log $L/extras5_log.txt
# the eval's own log (ml2dac_log.txt, the run's per-sample lines) gets the install and eval logs prepended
cat /root/pip_main.log /root/sha.log /root/ml2dac_pip.log /root/ml2dac_eval.log $L/ml2dac_log.txt > $L/ml2dac_full_log.txt 2>/dev/null
mv $L/ml2dac_full_log.txt $L/ml2dac_log.txt
tar czf $L/ml2dac_results.tgz -C /root/ltc $(cd /root/ltc && ls final10/ML2DAC_EXPLORATORY.md final10/ml2dac_results.json \
  final10/ml2dac_log.txt final10/extras5_log.txt picker5/results/extras5.md picker5/results/extras5.json 2>/dev/null)
touch /root/DONE2

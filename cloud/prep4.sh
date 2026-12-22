#!/bin/bash
# Runs ON the rented GPU (picker4/PLAN.md 2): the practice half of the split, embedded 3 ways each.
# Test 8's fixes kept: open_clip without deps (torch must not move), batch decoding, caches cleared between sets.
cd /root/ltc/picker4
ulimit -n 65536
LOG=/root/ltc/picker4/prep_log.txt
echo "== restart $(date)" >> $LOG
TV=$(python -c "import torch; print(torch.__version__)")
pip install -q --no-deps open_clip_torch timm ftfy >> $LOG 2>&1
# Dec 21: the newest transformers needs a newer torch ("PyTorch was not found", then NameError) -> pinned below 5
pip install -q regex wcwidth datasets pandas scipy scikit-learn certifi ucimlrepo "transformers>=4.44,<4.50" "sentence-transformers>=3.0,<4" >> $LOG 2>&1
python -c "import torch, open_clip, transformers, sentence_transformers; assert torch.__version__ == '$TV', torch.__version__; assert torch.cuda.is_available(); print('torch', torch.__version__, 'ok')" >> $LOG 2>&1 \
  && python -X faulthandler prep4.py >> $LOG 2>&1
echo "== done (exit $?)" >> $LOG
tar czf practice.tgz practice >> $LOG 2>&1   # one file to pull (the launcher cannot pull a nested glob)
# then the v4 smoke run (timing of all 11 options) on the same box, so the big run can be quoted before renting it
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p results; touch smoke_log.txt
pip install -q -r requirements.txt > results/pip_log.txt 2>&1
python -c "import torch; assert torch.__version__ == '$TV'" && python pick4.py smoke > smoke_log.txt 2>&1
touch results/practice4_smoke.npz
touch /root/DONE2

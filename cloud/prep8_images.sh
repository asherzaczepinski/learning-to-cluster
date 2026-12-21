#!/bin/bash
# Test 8: image datasets only (Dec 21). Pass 1 failed: 30 GB disk filled. Pass 2 failed: pip upgraded torch past the
# box's CUDA (open_clip pulled torch 2.16) and CLIP crashed silently. Now: open_clip without deps, torch must stay put.
cd /root/ltc/final8
ulimit -n 65536
LOG=/root/ltc/final8/prep_image_log.txt
: > $LOG
TV=$(python -c "import torch; print(torch.__version__)")
pip install -q --no-deps open_clip_torch timm ftfy >> $LOG 2>&1
pip install -q regex wcwidth datasets pandas scipy scikit-learn >> $LOG 2>&1
python -c "import torch, open_clip; assert torch.__version__ == '$TV', torch.__version__; assert torch.cuda.is_available(); print('torch', torch.__version__, 'ok')" >> $LOG 2>&1 \
  && python -X faulthandler prep8.py kind image >> $LOG 2>&1
echo "== done (exit $?)" >> $LOG
touch /root/DONE2

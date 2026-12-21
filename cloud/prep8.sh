#!/bin/bash
# Test 8 data preparation (Dec 21): final8/prep8.py (CLIP / mpnet on the GPU; UCI tables + training-pool leak check).
cd /root/ltc/final8
ulimit -n 65536
LOG=/root/ltc/final8/prep_log.txt
: > $LOG
pip install -q open_clip_torch sentence-transformers datasets pandas scipy scikit-learn openpyxl xlrd ucimlrepo transformers >> $LOG 2>&1
python prep8.py >> $LOG 2>&1
echo "== done" >> $LOG
touch /root/DONE2

#!/bin/bash
# Runs ON the rented GPU after the grid training (DONE2): Asher's views idea.
# 1. test 1, no training (proto/views.py)
# 2. views model and control (s1, same puzzles, no views) trained SIDE BY SIDE on the one GPU, 150 min each, so both
#    get the same hardware; each retries at batch 8 on out-of-memory. Checkpoints at 50 / 100 / 150 min.
# 3. dev comparison of every checkpoint (proto/eval_views_model.py, 800 sampled points).
cd /root/ltc/proto
python views.py > views_log.txt 2>&1; touch /root/DONE3
train(){ LOGF=$1; shift
  python train_views.py --minutes 150 --workers 10 --bs 12 "$@" > "$LOGF" 2>&1
  if grep -q "out of memory" "$LOGF"; then echo "== OOM at batch 12: restarting at batch 8" >> "$LOGF"
    python train_views.py --minutes 150 --workers 10 --bs 8 "$@" >> "$LOGF" 2>&1; fi; }
train views_train_log.txt --out ckpt_views.pt &
train views_control_log.txt --out ckpt_views_control.pt --control &
wait
python eval_views_model.py ckpt_views.pt ckpt_views_control.pt > eval_views_model_log.txt 2>&1
touch /root/DONE4

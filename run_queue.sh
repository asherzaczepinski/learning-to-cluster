#!/bin/bash
# Overnight queue (Dec 17). Each step logs to its own file; QUEUE_STATUS shows progress.
cd "$(dirname "$0")"
st(){ echo "[$(date '+%H:%M')] $*" >> QUEUE_STATUS.txt; }
st "queue started"
until grep -q "^done" proto/train2_log.txt 2>/dev/null; do sleep 20; done
st "clusterer v2 trained: $(tail -1 proto/train2_log.txt)"
(cd realdata && ../.venv/bin/python -u eval_real.py --v2 > eval_real_v2_log.txt 2>&1)
st "real benchmark v2 done"
(cd router && ../.venv/bin/python make_data.py train 24000 train_v2.npz > make_v2.log 2>&1 && ../.venv/bin/python make_data.py test 60 test_v2.npz >> make_v2.log 2>&1)
st "router v2 data built"
(cd router && (../.venv/bin/python router.py --data train_v2.npz --smooth 0.05 --minutes 25 --out router_v2.pt > train_router_v2_log.txt 2>&1 &) ; ../.venv/bin/python router.py --data train_v2.npz --global --minutes 25 --out router_global_v2.pt > train_router_global_v2_log.txt 2>&1; while pgrep -f "router.py --data train_v2.npz --smooth" >/dev/null; do sleep 5; done)
st "router v2 trained"
(cd router && TEST=test_v2.npz OUT=router_v2.md ../.venv/bin/python eval_router.py > eval_router_v2_log.txt 2>&1)
st "router v2 evaluated -> router/results/router_v2.md"
st "queue finished"

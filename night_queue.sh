#!/bin/bash
# Overnight queue (Dec 17-18): ONE job at a time, low priority, max 4 CPU threads per job,
# so the Mac stays responsive. Stops starting new work after 7:00 AM.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 NUMEXPR_NUM_THREADS=4
st(){ echo "[$(date '+%H:%M')] $*" >> QUEUE_STATUS.txt; }
late(){ [ "$(date +%H)" -ge 7 ] && [ "$(date +%H)" -lt 12 ]; }
run(){ late && { st "skipped (after 7 AM): $*"; return 1; }; st "start: $*"; nice -n 15 "$@"; st "done: $*"; }
st "night queue started"
# 1. wait for the universal model to come home (launcher deletes the box after pulling it)
while pgrep -f "run_on_vast.sh --go" >/dev/null; do sleep 30; done
.venv/bin/python -c "import torch; torch.load('proto/ckpt_universal.pt', map_location='cpu')" 2>/dev/null || { st "universal checkpoint missing or corrupt; stopping"; exit 1; }
# 2. wait for the 16-D clusterability test
until grep -q "^done" clusterability/train_test_hd_log.txt 2>/dev/null; do sleep 30; done
# 3. full universal evaluation, then multi-dimensional zoom-in
(cd proto && run ../.venv/bin/python -u eval_universal.py ckpt_universal.pt > eval_universal_log.txt 2>&1)
(cd zoom && run ../.venv/bin/python -u calibrate_hd.py ckpt_universal.pt > calibrate_hd_log.txt 2>&1)
(cd zoom && run ../.venv/bin/python -u eval_zoom_hd.py ckpt_universal.pt > eval_zoom_hd_log.txt 2>&1)
st "night queue finished"

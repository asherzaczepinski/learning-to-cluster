#!/bin/bash
# 5 repeats of the ORIGINAL v2 recipe (train_test.py --prior v2, 20 min each) on the Mac, then score them. Free.
cd "$(dirname "$0")/../clusterability" && mkdir -p runs_orig
st(){ echo "[$(date '+%H:%M')] $*" >> ../QUEUE_STATUS.txt; }
st "original-recipe seeds started"
for s in 0 1 2 3 4; do
  ../.venv/bin/python train_test.py --prior v2 --minutes 20 --seed $s --out runs_orig/v2orig_s$s.pt > runs_orig/log_s$s.txt 2>&1
  st "orig seed $s done: $(tail -1 runs_orig/log_s$s.txt)"
done
cp results/runs.md results/runs_cloud.md 2>/dev/null; cp results/runs.json results/runs_cloud.json 2>/dev/null
../.venv/bin/python -u eval_runs.py runs_orig/*.pt > runs_orig/eval_log.txt 2>&1
cp results/runs.md results/runs_orig.md; cp results/runs.json results/runs_orig.json
cp results/runs_cloud.md results/runs.md; cp results/runs_cloud.json results/runs.json
st "original-recipe seeds scored -> clusterability/results/runs_orig.md"

#!/bin/bash
# Same experiments as cloud/experiments.sh, sized for the M4 MacBook (free, ~4.5 h).
cd "$(dirname "$0")/../clusterability" && mkdir -p runs
st(){ echo "[$(date '+%H:%M')] $*" >> ../QUEUE_STATUS.txt; }
st "mac error-bar runs started"
for s in 0 1 2 3 4; do
  ../.venv/bin/python train_fast.py --minutes 20 --bs 32 --workers 6 --lr 3e-4 --seed "$s" --out "runs/v2_s$s.pt" > "runs/log_v2_s$s.txt" 2>&1
  st "seed $s done: $(tail -1 runs/log_v2_s$s.txt)"
done
for f in gaussian uniform_disk uniform_square heavy laplace skew core_halo unimodal_mix star_filled star_hollow curve; do
  ../.venv/bin/python train_fast.py --minutes 12 --bs 32 --workers 6 --lr 3e-4 --exclude "$f" --out "runs/lofo_$f.pt" > "runs/log_lofo_$f.txt" 2>&1
  st "leave-out $f done"
done
../.venv/bin/python -u eval_runs.py runs/*.pt > runs/eval_runs_log.txt 2>&1
st "error-bar evaluation done -> clusterability/results/runs.md"

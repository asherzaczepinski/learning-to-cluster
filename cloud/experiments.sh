#!/bin/bash
# Runs ON the rented GPU box. The paper's heavy experiments:
#   1. the v2 learned test trained 5 times with different seeds (error bars)
#   2. leave-one-family-out: 11 runs, each missing one single-cluster family
#   3. evaluate every run
set -u
cd /root/ltc/clusterability
mkdir -p runs
MIN_SEED=${MIN_SEED:-4}   # minutes per seed run
MIN_LOFO=${MIN_LOFO:-3}   # minutes per leave-one-out run
for s in 0 1 2 3 4; do
  python train_fast.py --minutes "$MIN_SEED" --seed "$s" --out "runs/v2_s$s.pt" 2>&1 | tail -2
done
for f in gaussian uniform_disk uniform_square heavy laplace skew core_halo unimodal_mix star_filled star_hollow curve; do
  python train_fast.py --minutes "$MIN_LOFO" --exclude "$f" --out "runs/lofo_$f.pt" 2>&1 | tail -1
done
python eval_runs.py runs/*.pt > runs_eval.log 2>&1
tail -25 runs_eval.log
touch /root/DONE

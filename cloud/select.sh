#!/bin/bash
# Runs ON box 1 after cloud/scale.sh: apply final2/DECISION_RULES.md (dev scores + one-cluster check, then the
# synthetic-regression suite for every candidate). Results: final2/dev_scores.json, final2/select_log.txt,
# proto/results/eval_convention_*.
cd /root/ltc/final2
export OMP_NUM_THREADS=4
python dev_select.py > /root/select.log 2>&1
cd /root/ltc/proto
ALL="ckpt_conv_s1.pt+ckpt_gauss.pt+ckpt_ab_control.pt+ckpt_ens1.pt+ckpt_ens2.pt+ckpt_ens3.pt"
for spec in "ckpt_conv_s1.pt" "ckpt_big.pt" "ckpt_ens1.pt+ckpt_ens2.pt+ckpt_ens3.pt" "$ALL" "ckpt_big.pt|$ALL"; do
  echo "== $spec" >> /root/select.log
  CONV_CKPT="$spec" python eval_convention.py >> /root/select.log 2>&1
done
cp /root/select.log /root/ltc/final2/select_log.txt
touch /root/DONE3

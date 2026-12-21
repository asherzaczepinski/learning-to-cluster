#!/bin/bash
# Dec 20: Asher's two-experts model (GMM expert + shape expert + per-pair confidence gate), 4 h on the overlap mix,
# then the same check as the overlap fine-tune (gate in overlap_check.py, written before the run).
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pip install -q pandas pyarrow >/dev/null 2>&1
python train_experts.py smoke > experts_smoke_log.txt 2>&1
python train_experts.py --init ckpt_vbig_control_q2.pt --out ckpt_experts.pt --minutes 240 > experts_train_log.txt 2>&1
MODELS="ckpt_vbig_control_q2.pt ckpt_experts_q1.pt ckpt_experts_q2.pt ckpt_experts_q3.pt ckpt_experts.pt ckpt_experts_best.pt" python overlap_check.py > experts_check_log.txt 2>&1
cp results/overlap_check.md results/experts_check.md; cp results/overlap_check.json results/experts_check.json
touch /root/DONE2

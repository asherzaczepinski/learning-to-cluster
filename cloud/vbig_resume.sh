#!/bin/bash
# Box 1 (Dec 20): continue the views training from its latest checkpoint (after a host restart), then the dev check.
# Safe to run again after another restart: it always resumes from ckpt_vbig.pt and its recorded elapsed time.
cd /root/ltc/proto
[ -f /root/DONE4 ] && exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BEST=$(grep -E "^step" vbig_train_log.txt | awk '{print $8}' | sort -n | head -1)
echo "== resume $(date -u +%H:%M) (best so far ${BEST:-none})" >> vbig_train_log.txt
python train_views.py --init ckpt_big.pt --out ckpt_vbig.pt --minutes 480 --workers 20 --bs 12 \
  --resume ckpt_vbig.pt --resume-min 244.6 --best-start ${BEST:-inf} >> vbig_train_log.txt 2>&1
grep -q "^done:" vbig_train_log.txt || exit 1   # interrupted again: the next boot resumes
MODELS='{"VIEWS, 2 h": ["ckpt_vbig_q1.pt", true, 800], "VIEWS, 4 h": ["ckpt_vbig_q2.pt", true, 800], "VIEWS, 6 h": ["ckpt_vbig_q3.pt", true, 800], "VIEWS, 8 h": ["ckpt_vbig.pt", true, 800]}' \
  OUT=eval_vbig OMP_NUM_THREADS=4 python eval_views_model.py > eval_vbig_log.txt 2>&1
touch /root/DONE4

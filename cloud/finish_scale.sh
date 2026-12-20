#!/bin/bash
# Runs ON the rented GPU (Dec 19 evening).
# A. Finish the size test (final3/): the 2 items the Mac run did not reach (gmix 8-D and shapes 2-D at n = 1,000,000).
#    Resumes from final3/raw_scale.json (29 items kept), grid checkpoint fixed at ckpt_grid.pt (DEVIATIONS.md 2),
#    6 HDBSCAN jobs like the Mac run (DEVIATIONS.md 1). Then the pre-registered analysis.
# B. Only after A: the 60-minute grid training that ran out of memory on the Mac (from ckpt_grid.pt -> ckpt_grid3.pt)
#    + its dev check. Exploratory: it cannot change the size test, whose checkpoint is already fixed.
cd /root/ltc
ulimit -n 65536
pip install -q genieclust hdbscan > /root/pip.log 2>&1
LOG=/root/ltc/final3/scale_log_vast.txt
: > $LOG
cd final3
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NJOBS=6 GRID_CKPT=ckpt_grid.pt python scale.py run >> $LOG 2>&1 || echo "FAILED scale run" >> $LOG
python scale.py analyze >> $LOG 2>&1 || echo "FAILED analyze" >> $LOG
echo "== size test part done" >> $LOG
cd ../proto
NC=$(python -c "q=open('/sys/fs/cgroup/cpu.max').read().split(); print(int(int(q[0])/int(q[1])) if q[0]!='max' else __import__('os').cpu_count())" 2>/dev/null || echo 16)
W=$(( NC - 2 )); [ $W -gt 14 ] && W=14; [ $W -lt 2 ] && W=2
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python grid.py --init ckpt_grid.pt --out ckpt_grid3.pt \
  --minutes 60 --bs 3 --workers $W --max-cells 1024 --lr 5e-5 > grid3_log.txt 2>&1
if grep -q "out of memory" grid3_log.txt; then
  echo "== OOM at batch 3: restarting at batch 2" >> grid3_log.txt
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python grid.py --init ckpt_grid.pt --out ckpt_grid3.pt \
    --minutes 60 --bs 2 --workers $W --max-cells 1024 --lr 5e-5 >> grid3_log.txt 2>&1
fi
OMP_NUM_THREADS=4 python eval_grid.py ckpt_grid3.pt grid3 >> grid3_log.txt 2>&1 || echo "FAILED grid3 dev eval" >> grid3_log.txt
touch /root/DONE2

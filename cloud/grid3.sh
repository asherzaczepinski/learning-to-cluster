#!/bin/bash
# Runs ON the rented GPU: part B of cloud/finish_scale.sh on its own (the first try failed: zoom/ was not uploaded).
# 60 more minutes of grid training from ckpt_grid.pt -> ckpt_grid3.pt, then its dev check. Exploratory.
cd /root/ltc/proto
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

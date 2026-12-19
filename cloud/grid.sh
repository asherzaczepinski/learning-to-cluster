#!/bin/bash
# Runs ON the rented GPU: Asher's grid model (occupied cubes as tokens, proto/grid.py), then its evaluation on the
# dev datasets (400-point protocol AND full datasets vs HDBSCAN), proto/eval_grid.py.
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python grid.py --minutes ${GRID_MIN:-45} --bs 6 --workers 12 --max-cells 1024 --lr 1e-4 > /root/grid.log 2>&1
if grep -q "out of memory" /root/grid.log; then  # fall back to the Mac-sized setting
  python grid.py --minutes ${GRID_MIN:-45} --bs 4 --workers 12 --max-cells 512 --lr 1e-4 >> /root/grid.log 2>&1
fi
OMP_NUM_THREADS=4 python eval_grid.py ckpt_grid.pt > /root/eval_grid.log 2>&1
cat /root/grid.log /root/eval_grid.log > /root/ltc/proto/grid_log.txt
touch /root/DONE2

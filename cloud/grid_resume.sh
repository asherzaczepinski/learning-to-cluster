#!/bin/bash
# Box 2, second try: the first grid run hit CUDA out-of-memory at step ~1750 (batch 6 x up to 1,024 cubes). Continue
# from its last checkpoint (step 1700) with batch 3 (half the memory), then evaluate.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rm -f /root/DONE2
cp ckpt_grid.pt ckpt_grid_try1.pt
python grid.py --init ckpt_grid_try1.pt --minutes ${GRID_MIN:-30} --bs 3 --workers 12 --max-cells 1024 --lr 7e-5 > /root/grid2.log 2>&1
OMP_NUM_THREADS=4 python eval_grid.py ckpt_grid.pt > /root/eval_grid.log 2>&1
cat /root/grid.log /root/grid2.log /root/eval_grid.log > /root/ltc/proto/grid_log.txt
touch /root/DONE2

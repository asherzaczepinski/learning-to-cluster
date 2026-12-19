#!/bin/bash
# Runs ON the rented GPU: the size test (final3/PREREGISTRATION.md).
# 1. train the grid model longer (from ckpt_grid.pt) -> ckpt_grid2.pt; 2. dev check picks grid2 or grid1 by the
# committed rule; 3. smoke test; 4. the test on full datasets; 5. analysis.
cd /root/ltc
ulimit -n 65536
pip install -q genieclust hdbscan > /root/pip.log 2>&1
NC=$(python -c "q=open('/sys/fs/cgroup/cpu.max').read().split(); print(int(int(q[0])/int(q[1])) if q[0]!='max' else __import__('os').cpu_count())" 2>/dev/null || echo 16)
fail(){ cat /root/*.log > /root/ltc/final3/scale_log.txt 2>/dev/null; echo "FAILED: $1" >> /root/ltc/final3/scale_log.txt; touch /root/DONE2; exit 1; }
(cd testsets2 && sha256sum -c FROZEN_SHA256.txt > /root/sha.log 2>&1) || fail "testsets2 checksum"
cd proto
W=$(( NC - 2 )); [ $W -gt 14 ] && W=14; [ $W -lt 2 ] && W=2
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python grid.py --init ckpt_grid.pt --out ckpt_grid2.pt \
  --minutes ${GRID_MIN:-60} --bs 3 --workers $W --max-cells 1024 --lr 5e-5 > /root/grid2.log 2>&1 || fail "grid training"
OMP_NUM_THREADS=4 python eval_grid.py ckpt_grid2.pt grid2 > /root/eval_grid2.log 2>&1 || fail "grid2 dev eval"
GRID_CKPT=$(python -c "
import json, numpy as np
o = json.load(open('results/eval_grid2.json'))['full']
s = (np.mean([v['grid'] for n, v in o.items() if n.endswith('(2-D)')]) + np.mean([v['grid'] for n, v in o.items() if not n.endswith('(2-D)')])) / 2
print('ckpt_grid2.pt' if s > 0.5748 else 'ckpt_grid.pt')")
echo "grid checkpoint for the test: $GRID_CKPT" > /root/choice.log
cd ../final3
export OMP_NUM_THREADS=$NC MKL_NUM_THREADS=$NC
SMOKE=1 GRID_CKPT=$GRID_CKPT python scale.py run > /root/smoke.log 2>&1 || fail "smoke test"
GRID_CKPT=$GRID_CKPT python scale.py run > /root/scale.log 2>&1 || fail "scale run"
python scale.py analyze > /root/analyze.log 2>&1 || fail "analyze"
cat /root/sha.log /root/grid2.log /root/eval_grid2.log /root/choice.log /root/smoke.log /root/scale.log /root/analyze.log > /root/ltc/final3/scale_log.txt
touch /root/DONE2

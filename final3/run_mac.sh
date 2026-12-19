#!/bin/bash
# The size test on the Mac (final3/DEVIATIONS.md 1). Same steps as cloud/scale_test.sh.
cd "$(dirname "$0")/.."
PY="$PWD/.venv/bin/python"
LOG=final3/scale_log.txt
: > $LOG
cd proto
OMP_NUM_THREADS=1 nice -n 10 "$PY" grid.py --init ckpt_grid.pt --out ckpt_grid2.pt --minutes 60 --bs 3 --workers 3 --max-cells 1024 --lr 5e-5 >> ../$LOG 2>&1
if grep -q "out of memory" ../$LOG; then
  echo "== OOM at batch 3: restarting at batch 2 (DEVIATIONS.md 1)" >> ../$LOG
  OMP_NUM_THREADS=1 nice -n 10 "$PY" grid.py --init ckpt_grid.pt --out ckpt_grid2.pt --minutes 60 --bs 2 --workers 3 --max-cells 1024 --lr 5e-5 >> ../$LOG 2>&1
fi
OMP_NUM_THREADS=4 nice -n 10 "$PY" eval_grid.py ckpt_grid2.pt grid2 >> ../$LOG 2>&1 || { echo "FAILED grid2 dev eval" >> ../$LOG; exit 1; }
GRID_CKPT=$("$PY" -c "
import json, numpy as np
o = json.load(open('results/eval_grid2.json'))['full']
s = (np.mean([v['grid'] for n, v in o.items() if n.endswith('(2-D)')]) + np.mean([v['grid'] for n, v in o.items() if not n.endswith('(2-D)')])) / 2
print('ckpt_grid2.pt' if s > 0.5748 else 'ckpt_grid.pt')")
echo "== grid checkpoint for the test: $GRID_CKPT" >> ../$LOG
cd ../final3
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NJOBS=6 GRID_CKPT
SMOKE=1 nice -n 10 "$PY" scale.py run >> ../$LOG 2>&1 || { echo "FAILED smoke" >> ../$LOG; exit 1; }
nice -n 10 "$PY" scale.py run >> ../$LOG 2>&1 || { echo "FAILED run" >> ../$LOG; exit 1; }
"$PY" scale.py analyze >> ../$LOG 2>&1
echo "== ALL DONE" >> ../$LOG

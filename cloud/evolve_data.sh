#!/bin/bash
# Box 7 (Dec 20): Asher's evolving data (proto/evolve_data.py): data genomes evolve so s1 fine-tuned on them clusters
# dev half A better; champion vs control checked on dev half B.
cd /root/ltc/proto
python -m py_compile datagen.py evolve_data.py evolve.py > evolve_data_log.txt 2>&1 || { echo "COMPILE FAILED" >> evolve_data_log.txt; touch /root/DONE2; exit 1; }
python - >> evolve_data_log.txt 2>&1 <<'PY'
import numpy as np, json
from datagen import BASE, batch
r = np.random.default_rng(0)
g = json.loads(json.dumps(BASE)); g["kinds"] = {"mix": 1, "gauss": 1, "many": 1, "nested": 1}; g["noise"] = 0.1
for _ in range(6):
    x, y, c = batch(12, r, g); print("smoke batch", x.shape, "labels", len(set(y[0].tolist())), "noise", float((y == -1).mean()), "switch", c)
PY
python evolve_data.py run >> evolve_data_log.txt 2>&1
touch /root/DONE2

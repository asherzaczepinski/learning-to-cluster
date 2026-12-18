"""Score every TRAIN-split dataset: what share of its puzzles have labels that really are clusters
(after repair)? -> quality.json {name: pass rate}. Training samples datasets in proportion.

    OMP_NUM_THREADS=2 nice -n 15 ../.venv/bin/python quality.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from puzzles import load_pool, repaired_puzzle  # noqa: E402

pool = load_pool("train")
r = np.random.default_rng(2024)
q = {}
for name, X, y in pool:
    ok = sum(repaired_puzzle(300, r, [(name, X, y)], tries=1) is not None for _ in range(30))
    q[name] = ok / 30
json.dump(q, open(os.path.join(HERE, "quality.json"), "w"), indent=1)
good = sorted(q.items(), key=lambda kv: -kv[1])
print(f"{len(q)} train datasets; {sum(v > 0 for v in q.values())} pass at least once; {sum(v >= 0.2 for v in q.values())} pass >= 20%")
print("best:", ", ".join(f"{k} {v:.0%}" for k, v in good[:15]))

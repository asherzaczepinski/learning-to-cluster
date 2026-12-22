"""Test 9, secondary column only (DEVIATIONS.md 9): TabClustPFN's code was not uploaded with the run (only its
checkpoint), so its column was empty. This runs it afterwards on the SAME saved samples (crn_in.npz, written by
run9.py), scores it exactly as run9.py does, adds it to raw9.json and re-runs analyze. Nothing else changes.

    python tab9.py
"""

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker4"))
import pick4  # noqa: E402,F401  (puts picker/ and proto/ on the path)
from hybrid import ari, spread  # noqa: E402

import run9  # noqa: E402

fin, fout = os.path.join(HERE, "crn_in.npz"), os.path.join(HERE, "tab_out.npz")
r = subprocess.run([sys.executable, os.path.join(ROOT, "final4", "run4.py"), "tabclust", fin, fout], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
tab = dict(np.load(fout))
raw = json.load(open(os.path.join(HERE, "raw9.json")))
items = []
for name, x, y, grp in run9.datasets():
    for seed in run9.SEEDS:
        items.append((name, seed))
key = {it: f"s{i}" for i, it in enumerate(items)}
data = {n: (x, y) for n, x, y, _ in run9.datasets()}
for name, (x, y) in data.items():
    sc = []
    for seed in run9.SEEDS:
        pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
        xs = x[pm[:min(800, len(x))]]
        k = key[name, seed]
        u = int(tab[f"{k}|used"])
        sc.append(ari(y, spread(x, xs[:u], tab[f"{k}|lab"][:u])))
    raw[name]["TabClustPFN"] = float(np.mean(sc))
json.dump(raw, open(os.path.join(HERE, "raw9.json"), "w"), indent=1)
run9.analyze()
print("TAB9 DONE", flush=True)

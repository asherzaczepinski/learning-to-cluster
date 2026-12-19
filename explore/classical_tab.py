"""Classical baselines on exploration groups (no oracle)."""
import json, os, sys
import torch  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "final"))
from run import classical, load, ari, true_k  # noqa: E402
auto, given, _ = classical()
res = {}
for g in sys.argv[1:]:
    rows = {}
    for m, subs in load(g):
        rec = {}
        for x, y in subs:
            for k, f in auto.items():
                rec.setdefault(k, []).append(ari(y, f(x)))
            for k, f in given.items():
                rec.setdefault(k, []).append(ari(y, f(x, true_k(y))))
        rows[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
    ns = sorted(rows)
    res[g] = {k: float(np.mean([rows[n][k] for n in ns])) for k in rows[ns[0]]}
    print(g, {k[:20]: round(v, 3) for k, v in res[g].items()}, flush=True)
json.dump(res, open(os.path.join(HERE, "classical_" + "_".join(sys.argv[1:]) + ".json"), "w"), indent=1)

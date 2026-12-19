"""Exploration: average the TTA pair probabilities of several checkpoints (model ensemble)."""
import itertools, os, sys, warnings
import torch  # noqa: F401
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "final"))
from run import load, ari  # noqa: E402
from decoders import avglink  # noqa: E402
TAGS = ["ckpt_conv_s1_t8", "ckpt_gauss_t8", "ckpt_ab_control_t8", "ckpt_adapt_best_t8"]
data = {g: load(g) for g in ("dev", "gmix")}
caches = {(g, t): np.load(os.path.join(HERE, f"cache_{g}_{t}.npz")) for g in data for t in TAGS}
combos = [c for r in (1, 2, 3, 4) for c in itertools.combinations(TAGS, r)]
for combo in combos:
    out = {}
    for g, items in data.items():
        rows = {}
        for i, (m, subs) in enumerate(items):
            v = []
            for j, (x, y) in enumerate(subs):
                P = np.mean([caches[(g, t)][f"P{i}_{j}"].astype(float) for t in combo], 0)
                nz = np.mean([caches[(g, t)][f"n{i}_{j}"].astype(float) for t in combo], 0)
                v.append(ari(y, avglink(P, 0.5, noise=nz > 0.5)))
            rows[m["name"]] = np.mean(v)
        if g == "dev":
            a = np.mean([v for n, v in rows.items() if n.endswith("(2-D)")]); b = np.mean([v for n, v in rows.items() if not n.endswith("(2-D)")])
            out.update(dev=(a + b) / 2, d2=a, hd=b)
        else:
            out["gmix"] = np.mean(list(rows.values()))
    name = " + ".join(t.replace("ckpt_", "").replace("_t8", "") for t in combo)
    print(f"{name:<45} dev {out['dev']:.3f}  2-D {out['d2']:.3f}  hi-D {out['hd']:.3f}  gmix {out['gmix']:.3f}", flush=True)

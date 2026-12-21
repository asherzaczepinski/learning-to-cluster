"""Why is the bells expert so weak alone (test 7 real: 0.03 vs GMM + BIC 0.26)? Development check only (Dec 21).

Sets (all spent): the real datasets of tests 4-7 with at most 20 groups, test 6's first 20 shape sets. One 800-point
sample per set (seed 0), ARI on all points after a 1-NN spread, groups found.

Variants of the Gaussian-mixture answer, each decoded alone exactly like the model (proto/model.py decode, no noise):
  GMM + BIC          the sklearn baseline (proto/hybrid.py gmm_fit), labels used directly
  bells as used      ckpt_full_q1.pt's bells expert after its learned rescaling (what test 7 called "expert alone")
  bells raw          the same GPU mixture before the rescaling (gmm_fits + gmm_pairs, T = 1)
  bells fixed        experts_full.gmm_best: the baseline's recipe on the GPU (k 1..10, 2 starts, reg 1e-4, best k only)
  FULL               the whole model, for reference
If 'bells raw' is fine and 'bells as used' is not, the rescaling broke it; if 'bells raw' is weak too, the GPU fit did,
and 'bells fixed' should come close to GMM + BIC.

    python bells_check.py   # -> results/bells_check.md, results/bells_check.json
"""

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NPTS", "800")
CK = "ckpt_full_q1.pt"
VARIANTS = ["GMM + BIC", "bells as used", "bells raw", "bells fixed", "FULL"]


def sets():
    from overlap_check import sets as old_sets

    out = [(g, n, x, y) for g, n, x, y in old_sets() if g != "dev"]
    man = json.load(open(os.path.join(HERE, "..", "final7", "data", "manifest.json")))
    for m in man:
        if m["kind"].startswith("synth"):
            continue
        z = np.load(os.path.join(HERE, "..", "final7", "data", m["name"] + ".npz"))
        out.append(("real", m["name"], z["X"].astype(float), z["y"]))
    return out


def main():
    import torch

    import blur_picker as bp
    from experts_full import fixed_experts, gmm_best, load_full
    from hd import DMAX
    from hybrid import ari, gmm_fit, spread
    from model import decode

    data = sets()
    samples = [x[np.random.default_rng([0, len(x)]).permutation(len(x))[:800]] for g, n, x, y in data]
    with Pool(20) as pool:
        gm = pool.map(gmm_fit, samples, chunksize=1)
    m = load_full(os.path.join(HERE, CK), bp.DEV)
    res = {v: {} for v in VARIANTS}
    t0 = time.time()
    for (g, name, x, y), xs, (lg, _) in zip(data, samples, gm):
        z = np.zeros((1, len(xs), DMAX), np.float32)
        z[0, :, :xs.shape[1]] = (xs - xs.mean(0)) / (xs.std() + 1e-9)
        t = torch.from_numpy(z).to(bp.DEV)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lgf, nl, Pc, _ = m(t, torch.ones(t.shape[:2], device=bp.DEV), parts=True)
            raw = fixed_experts(t, torch.ones((), device=bp.DEV))[0]
            used = (t.var(1) > 1e-8).any(0)
            fixed = gmm_best(t[..., used].float())
        mats = {"bells as used": Pc[0, 1], "bells raw": raw[0], "bells fixed": fixed[0], "FULL": torch.sigmoid(lgf[0].float())}
        labs = {"GMM + BIC": lg}
        for v, P in mats.items():
            noise = torch.sigmoid(nl[0].float()).cpu().numpy() > 0.5 if v == "FULL" else np.zeros(len(xs), bool)
            labs[v] = decode(P.float().cpu().numpy(), noise)
        for v, lab in labs.items():
            res[v][name] = (g, float(ari(y, spread(x, xs, lab))), len(set(np.asarray(lab)[np.asarray(lab) >= 0].tolist())) or 1)
        print(f"{time.time() - t0:5.0f}s {name:<22} " + "  ".join(f"{v}: {res[v][name][1]:.3f} ({res[v][name][2]})" for v in VARIANTS), flush=True)
    truek = {n: len(set(y[y >= 0].tolist())) for g, n, x, y in data}
    L = ["# Bells check (dev only, spent sets; one sample of 800; ARI on all points)", "",
         "| Variant | real (tests 4-7) | shapes (test 6) | median groups found / true, real |", "|---|---:|---:|---:|"]
    for v in VARIANTS:
        r = res[v]
        s = {gg: float(np.mean([a[1] for a in r.values() if a[0] == gg])) for gg in ("real", "shapes")}
        ratio = float(np.median([a[2] / truek[n] for n, a in r.items() if a[0] == "real"]))
        L.append(f"| {v} | {s['real']:.3f} | {s['shapes']:.3f} | {ratio:.2f} |")
    L += ["", "## Real sets", "", "| Dataset | true groups | " + " | ".join(VARIANTS) + " |", "|---|---:|" + "---:|" * len(VARIANTS)]
    for g, name, x, y in data:
        if g == "real":
            L.append(f"| {name} | {truek[name]} | " + " | ".join(f"{res[v][name][1]:.3f} ({res[v][name][2]})" for v in VARIANTS) + " |")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", "bells_check.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results", "bells_check.json"), "w"))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

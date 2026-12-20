"""Dev check of Asher's every-pair model: DEV datasets with 3+ features (2-D data has no pairs to choose from, so the
model equals s1 there), the same 3 samples of 400 points as pairs2d.py, nearest neighbour for the rest.
Compared with s1 alone (the model's frozen base) and the hand-made rule "top-k + s1" (results/eval_pairs2d.json).

    python eval_planes.py ckpt_planes_q1.pt ckpt_planes_q2.pt ckpt_planes_q3.pt ckpt_planes.pt
"""

import json
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_grid import full_sets  # noqa: E402  (puts final/ on the path)
from hd import DMAX  # noqa: E402
from model import decode  # noqa: E402
from planes2_model import PlaneFocus2, plane_inputs2  # noqa: E402
from planes_model import PlaneFocus, plane_inputs  # noqa: E402
from run import ari  # noqa: E402
from train_convention import load_conv  # noqa: E402

DEV = "cuda"
V2 = bool(os.environ.get("V2"))  # full version (planes2_model.py)


def main():
    from sklearn.neighbors import KNeighborsClassifier

    s1 = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), DEV).eval()
    cks = [c for c in sys.argv[1:] if os.path.exists(os.path.join(HERE, c))]
    models = {}
    for c in cks:
        m = (PlaneFocus2() if V2 else PlaneFocus()).to(DEV).eval()
        m.load_state_dict(torch.load(os.path.join(HERE, c), map_location=DEV)["model"])
        models[c] = m
    ref = json.load(open(os.path.join(HERE, "results", "eval_pairs2d.json")))
    out = {}
    for name, x, y, r in full_sets():
        if name.endswith("(2-D)"):
            continue
        acc = {k: [] for k in ["s1 alone"] + cks}
        trust = {c: [] for c in cks}
        for seed in range(3):
            i = np.random.default_rng([seed, len(x)]).choice(len(x), min(400, len(x)), replace=False)
            xs = x[i].astype(np.float32)
            xs = (xs - xs.mean(0)) / (xs.std() + 1e-9)
            pad = np.zeros((1, len(xs), DMAX), np.float32)
            pad[0, :, :xs.shape[1]] = xs
            t = torch.from_numpy(pad).to(DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ins = (plane_inputs2 if V2 else plane_inputs)(s1, t, torch.ones(t.shape[:2], device=DEV))
            lg, nl = ins[0], ins[1]
            outs = {"s1 alone": (lg[0, 0], nl[0, 0])}
            with torch.no_grad():
                for c, m in models.items():
                    clg, cnl, w = m(*ins)
                    outs[c] = (clg[0], cnl[0])
                    trust[c].append(w[0, 0].item())
            for k, (L, N) in outs.items():
                lab = decode(torch.sigmoid(L).float().cpu().numpy(), torch.sigmoid(N).float().cpu().numpy() > 0.5)
                keep = lab >= 0
                full = KNeighborsClassifier(1).fit(x[i][keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                acc[k].append(ari(y, full))
        rec = {"D": x.shape[1], "top-k + s1 (hand rule)": ref[name]["top-k + s1"]}
        rec.update({k: float(np.mean(v)) for k, v in acc.items()})
        rec.update({f"trust on all-features plane, {c}": float(np.mean(v)) for c, v in trust.items()})
        out[name] = rec
        print(f"{name:<32} D {x.shape[1]:2d}  s1 {rec['s1 alone']:.3f}  hand rule {rec['top-k + s1 (hand rule)']:.3f}  "
              + "  ".join(f"{c}: {rec[c]:.3f}" for c in cks), flush=True)
    keys = ["s1 alone", "top-k + s1 (hand rule)"] + cks
    L = ["# Asher's every-pair model (learned focus over feature-pair planes, s1 frozen): DEV data with 3+ features", "",
         "3 samples of 400 points per dataset (same as pairs2d.py), nearest neighbour for the rest.", "",
         "| Model | mean ARI | 3-D sets | 7-16-D sets | vs s1 [95% CI] |", "|---|---:|---:|---:|---:|"]
    rb = np.random.default_rng(0)
    for k in keys:
        a = np.array([v[k] for v in out.values()])
        d = a - np.array([v["s1 alone"] for v in out.values()])
        bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
        lo3 = np.mean([v[k] for v in out.values() if v["D"] == 3])
        hi = np.mean([v[k] for v in out.values() if v["D"] > 3])
        L.append(f"| {k} | {a.mean():.3f} | {lo3:.3f} | {hi:.3f} | {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] |")
    tag = "eval_planes2" if V2 else "eval_planes"
    open(os.path.join(HERE, "results", tag + ".md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "results", tag + ".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

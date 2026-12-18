"""Does the merge judge beat probability averaging? (Asher's idea)

Same clusterer (definition-switch model, run 2, switch = component) for both:
  A. probability averaging: merge while average P(same) > 1/2   (what we had)
  B. learned agglomeration: over-split at P > 0.9, then the judge merges by shape
Paired on the same data; bootstrap 95% CIs for B minus A.

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python eval_merge.py
"""

import gzip
import json
import os
import sys
import warnings

import torch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "zoom", "clusterability"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from agglo import cut, learned_agglo, pair_probs  # noqa: E402
from convention import tiny_many, touching  # noqa: E402
from data import task  # noqa: E402
from hd import DMAX, task_hd  # noqa: E402
from merge import load_judge  # noqa: E402
from multiscale import multiscale  # noqa: E402
from paired import boot_ci  # noqa: E402
from train_convention import load_conv  # noqa: E402
from universal import sample  # noqa: E402

warnings.filterwarnings("ignore")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
CLU = load_conv(os.path.join(HERE, os.environ.get("CLU", "ckpt_conv_s1.pt")), dev)
JUDGE = load_judge(os.path.join(HERE, os.environ.get("JUDGE", "merge_judge.pt")), dev)


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def both(x, y):
    P = pair_probs(CLU, x, dev, 1.0)
    return ari(y, cut(P, 0.5)), ari(y, learned_agglo(x, CLU, JUDGE, dev, P=P))


def suite(data):
    s = np.array([both(x, y) for x, y in data])
    return s[:, 0], s[:, 1]


def main():
    out, per = {}, {}
    gens = {
        "2-D: scenes": lambda r: task(300, r, "scenes"),
        "2-D: moons": lambda r: task(300, r, "moons"),
        "2-D: rings": lambda r: task(300, r, "rings"),
        "2-D: never-seen shapes": lambda r: task(300, r, "unseen"),
        "2-D: multi-scale": lambda r: multiscale(300, r),
        "touching shapes": lambda r: touching(300, r),
        "tiny clusters (20-50)": lambda r: tiny_many(300, r),
        "overlap": lambda r: (lambda s: (s[0][:, :2].astype(float), s[1]))(sample(300, r, 2, "overlap")),
        "10-D: shapes bent in high-D": lambda r: (lambda s: (s[0][:, :10].astype(float), s[1]))(task_hd(300, r, 10, "embedded")),
        "10-D: hidden clusters": lambda r: (lambda s: (s[0][:, :s[3]].astype(float), s[1]))(sample(300, r, 10, "hidden")),
    }
    for i, (name, g) in enumerate(gens.items()):
        r = np.random.default_rng(66_000 + i)
        data = [g(r) for _ in range(25)]
        a, b = suite(data)
        per[name] = (a, b)
        print(name, round(a.mean(), 3), round(b.mean(), 3), flush=True)
    d = os.path.join(ROOT, "realdata", "data")
    real = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith(".data.gz")):
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, f.replace(".data.gz", ".labels0.gz"))), dtype=int) - 1
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > DMAX:
                x = PCA(DMAX).fit_transform(x)
        name = f"real: {f.replace('.data.gz', '').replace('hd_', '').replace('__', '/')} ({x.shape[1]}-D)"
        r = np.random.default_rng(sum(map(ord, f)))
        sa, sb = [], []
        for _ in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = x[idx]
            a, b = both((xs - xs.mean(0)) / (xs.std() + 1e-12), y[idx])
            sa.append(a)
            sb.append(b)
        real[name] = (float(np.mean(sa)), float(np.mean(sb)))  # duplicates overwrite: each dataset counted once
    L = ["# Merge judge (learned agglomeration) vs probability averaging", "",
         "Same clusterer for both (definition-switch model run 2, switch = component). Paired; bootstrap 95% CI.", "",
         "| Data | Probability averaging | Merge judge | Judge minus averaging [95% CI] |", "|---|---:|---:|---:|"]
    for name, (a, b) in per.items():
        d_ = boot_ci(b - a)
        L.append(f"| {name} (25) | {a.mean():.3f} | {b.mean():.3f} | {d_[0]:+.3f} [{d_[1]:+.3f}, {d_[2]:+.3f}] |")
    for g, ks in (("Real, 2-D", [k for k in real if "(2-D)" in k]), ("Real, 3-60 features", [k for k in real if "(2-D)" not in k])):
        a = np.array([real[k][0] for k in ks])
        b = np.array([real[k][1] for k in ks])
        d_ = boot_ci(b - a)
        out[g] = {"averaging": float(a.mean()), "judge": float(b.mean()), "ci": d_, "n": len(ks)}
        L.append(f"| **{g} ({len(ks)})** | {a.mean():.3f} | {b.mean():.3f} | {d_[0]:+.3f} [{d_[1]:+.3f}, {d_[2]:+.3f}] |")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", "eval_merge.md"), "w").write("\n".join(L) + "\n")
    json.dump({"synthetic": {k: [float(v[0].mean()), float(v[1].mean())] for k, v in per.items()}, "real": real, "summary": out}, open(os.path.join(HERE, "results", "eval_merge.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

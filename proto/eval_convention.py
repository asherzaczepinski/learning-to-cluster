"""Does the definition switch fix the universal model's real-data shortfall?

Uses EXACTLY the datasets / subsamples / seeds of eval_universal.py, so the numbers
pair with results/eval_ckpt_universal.json. The switch setting is fixed in advance:
  real benchmarks -> c = 1 (component convention, how these benchmarks are labeled)
  synthetic suites -> both c = 0 and c = 1 (check nothing else got worse)

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python eval_convention.py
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
for sub in ("proto", "zoom"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from data import task  # noqa: E402
from hd import DMAX, task_hd  # noqa: E402
from model import decode  # noqa: E402
from multiscale import multiscale  # noqa: E402
from paired import boot_ci  # noqa: E402
from train_convention import load_conv  # noqa: E402
from universal import sample  # noqa: E402

warnings.filterwarnings("ignore")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CK = os.environ.get("CONV_CKPT", "ckpt_conv.pt")
TAG = "" if CK == "ckpt_conv.pt" else "_" + os.path.splitext(CK)[0].replace("ckpt_", "")
# CONV_CKPT may name an ensemble: groups separated by "|", members by "+"; pair probabilities are averaged within
# each group, then the groups are averaged with equal weight (final2/DECISION_RULES.md).
GROUPS = [[load_conv(os.path.join(HERE, m), dev) for m in g.split("+")] for g in CK.split("|")]
M = GROUPS[0][0]
if len(GROUPS) > 1 or len(GROUPS[0]) > 1:
    TAG = "_" + "_".join(os.path.splitext(m)[0].replace("ckpt_", "") for g in CK.split("|") for m in g.split("+"))
U = json.load(open(os.path.join(HERE, "results", "eval_ckpt_universal.json")))["res"]


def pad(x):
    x = (x - x.mean(0)) / (x.std() + 1e-9)
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, : x.shape[1]] = x
    return out


@torch.no_grad()
def run(x, c):
    xp = torch.from_numpy(pad(x)[None]).to(dev)
    f = torch.full(xp.shape[:2], float(c), device=dev)
    P, nz = 0.0, 0.0
    for g in GROUPS:
        outs = [m(xp, f) for m in g]
        P = P + np.mean([torch.sigmoid(lg[0]).float().cpu().numpy() for lg, _ in outs], 0) / len(GROUPS)
        nz = nz + np.mean([torch.sigmoid(nl[0]).float().cpu().numpy() for _, nl in outs], 0) / len(GROUPS)
    return decode(P, nz > 0.5)


def ari(y, lab):
    k = y >= 0
    return adjusted_rand_score(y[k], lab[k])


def main():
    res = {}
    for i, s in enumerate(["scenes", "noisy", "moons", "rings", "spirals", "unseen", "multiscale"]):
        r = np.random.default_rng(90_000 + i)
        data = [multiscale(300, r) if s == "multiscale" else task(300, r, s) for _ in range(40)]
        res[f"2-D: {s}"] = {f"switch={c}": float(np.mean([ari(y, run(x, c)) for x, y in data])) for c in (0, 1)}
    for i, kind in enumerate(["many", "overlap", "density", "unbalanced", "nested", "chains"]):
        r = np.random.default_rng(91_000 + i)
        data = [(lambda s: (s[0][:, :2].astype(float), s[1]))(sample(300, r, 2, kind)) for _ in range(30)]
        res[f"new type: {kind}"] = {f"switch={c}": float(np.mean([ari(y, run(x, c)) for x, y in data])) for c in (0, 1)}
    r = np.random.default_rng(92_000)
    singles = [sample(300, r, 2, "single")[:2] for _ in range(40)]
    one = {f"switch={c}": float(np.mean([len(set(run(x[:, :2], c)[run(x[:, :2], c) >= 0].tolist())) <= 1 for x, _ in singles])) for c in (0, 1)}
    for kind in ("hd_blobs", "embedded", "hidden"):
        for D in (3, 5, 10, 16):
            r = np.random.default_rng(93_000 + 31 * D + len(kind))
            data = []
            for _ in range(30):
                if kind == "embedded":
                    x, y = task_hd(300, r, D, "embedded")
                    data.append((x[:, :D].astype(float), y))
                else:
                    x, y, _, d = sample(300, r, D, kind)
                    data.append((x[:, :d].astype(float), y))
            res[f"{D}-D: {kind}"] = {f"switch={c}": float(np.mean([ari(y, run(x, c)) for x, y in data])) for c in (0, 1)}
        print("synthetic done", kind, flush=True)
    d = os.path.join(ROOT, "realdata", "data")
    real = []
    for f in sorted(x for x in os.listdir(d) if x.endswith(".data.gz")):
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, f.replace(".data.gz", ".labels0.gz"))), dtype=int) - 1
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > DMAX:
                x = PCA(DMAX).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, f)))
        sc = []
        for _ in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = x[idx]
            sc.append(ari(y[idx], run((xs - xs.mean(0)) / (xs.std() + 1e-12), 1)))
        name = f"real: {f.replace('.data.gz', '').replace('hd_', '').replace('__', '/')} ({x.shape[1]}-D)"
        res[name] = {"switch=1": float(np.mean(sc))}
        if name not in real:  # hepta is downloaded twice; count each dataset once
            real.append(name)
    out = [f"# Definition switch: universal model fine-tuned with a gap/component switch ({CK})", ""]
    groups = {
        "2-D classics": [k for k in res if k.startswith("2-D:") and "multiscale" not in k],
        "Multi-scale": ["2-D: multiscale"],
        "New puzzle types (2-D)": [k for k in res if k.startswith("new type")],
        "Higher dimensions (3-16)": [k for k in res if "-D: " in k and not k.startswith("2-D") and not k.startswith("real")],
    }
    out += ["## Synthetic (no regressions?)", "", "| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |", "|---|---:|---:|---:|"]
    for g, ks in groups.items():
        out.append(f"| {g} | {np.mean([U[k]['Universal (one pass)'] for k in ks]):.3f} | {np.mean([res[k]['switch=0'] for k in ks]):.3f} | {np.mean([res[k]['switch=1'] for k in ks]):.3f} |")
    out.append(f"| Says 'one cluster' on single clusters | 100% | {one['switch=0']:.0%} | {one['switch=1']:.0%} |")
    out += ["", "## Real benchmarks (switch = component, fixed in advance)", "", "| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |", "|---|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for g, ks in (("Real, 2-D (56)", [k for k in real if "(2-D)" in k]), ("Real, 3-60 features (15)", [k for k in real if "(2-D)" not in k])):
        sw = np.array([res[k]["switch=1"] for k in ks])
        un = np.array([U[k]["Universal (one pass)"] for k in ks])
        hd = np.array([U[k]["HDBSCAN"] for k in ks])
        sp = np.array([U[k].get("2-D specialist (clusterer v2)", U[k]["High-D specialist"]) for k in ks])
        a, b = boot_ci(sw - un), boot_ci(sw - hd)
        summary[g] = {"switch": float(sw.mean()), "universal": float(un.mean()), "specialist": float(sp.mean()), "hdbscan": float(hd.mean()), "vs_universal": a, "vs_hdbscan": b, "vs_specialist": boot_ci(sw - sp)}
        out.append(f"| {g} | {sw.mean():.3f} | {un.mean():.3f} | {sp.mean():.3f} | {hd.mean():.3f} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] |")
    out += ["", "Switch minus specialist: " + "; ".join(f"{g}: {v['vs_specialist'][0]:+.3f} [{v['vs_specialist'][1]:+.3f}, {v['vs_specialist'][2]:+.3f}]" for g, v in summary.items())]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", f"eval_convention{TAG}.md"), "w").write("\n".join(out) + "\n")
    json.dump({"res": res, "summary": summary, "one": one}, open(os.path.join(HERE, "results", f"eval_convention{TAG}.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()

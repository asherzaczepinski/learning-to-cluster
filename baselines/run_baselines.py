"""Published learned clusterers as baselines on the project's real-data protocol.

Baselines (pretrained weights, no training):
  TabClustPFN  (arXiv 2601.21656)  github.com/Tianqi-Zhao/TabClustPFN   ckpt: Google Drive (README link)
  Cluster-PFN  (arXiv 2510.24318)  github.com/pbhaskaran/Cluster-PFN    ckpts: models/ in the repo (= Google Drive)

Setup (done Dec 18, 2026):
  git clone --depth 1 https://github.com/Tianqi-Zhao/TabClustPFN   # commit 5f81dae39ec6fbb4e1978abbb1f89f1da1dcb44a
  git clone --depth 1 https://github.com/pbhaskaran/Cluster-PFN    # commit b4a34338507a66493fe88ebfb4694132c347e8fa
  TabClustPFN/checkpoints/step-10000.ckpt  <- gdown 1GzZBgVXwOB8y9JM89xa7ln-la6v2sUO3 (README "Download Checkpoint")
  Cluster-PFN/models/models_original/*.pt  ships with the repo (sha1 identical to the Drive "normal_models" copies);
  Cluster-PFN/models/drive_normal/5D_Easy.pt <- gdown 11b4l5EWMaFtqaIyuGXK-eQXAp1kyfapZ (only on Drive)
  uv venv --python 3.11 <repo>/.venv; uv pip install torch numpy pandas scikit-learn scipy
    (+ einops psutil tqdm joblib for TabClustPFN; tensorboard/transformers were also installed but are not needed)

Each method runs in its own venv, so this file has four stages:

  ../.venv/bin/python run_baselines.py prepare                 # exact subsamples of eval_universal.py -> subsamples.npz
  TabClustPFN/.venv/bin/python run_baselines.py tabclustpfn    # -> raw_tabclustpfn.json
  Cluster-PFN/.venv/bin/python run_baselines.py clusterpfn     # -> raw_clusterpfn.json
  ../.venv/bin/python run_baselines.py report                  # -> results_baselines.json / .md

`prepare` copies the real-data block of proto/eval_universal.py line for line (same venv, same sklearn), so every
method sees byte-identical inputs. Optional: ONLY2D=1 restricts a method run to the 2-D files.
Run heavy stages with:  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 15 <python> run_baselines.py <stage>
"""

import ast
import gzip
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
NPZ = os.environ.get("SUBSAMPLES") or os.path.join(HERE, "subsamples.npz")  # final/run.py groups: SUBSAMPLES=../final/subsamples_<group>.npz
DMAX = 16  # proto/hd.py


# ---------------------------------------------------------------- stage 1: subsamples (copied from eval_universal)
def prepare():
    from sklearn.decomposition import PCA

    d = os.path.join(ROOT, "realdata", "data")
    files = sorted(f for f in os.listdir(d) if f.endswith(".data.gz"))
    arrays, meta = {}, []
    for fi, f in enumerate(files):
        x = np.loadtxt(gzip.open(os.path.join(d, f)), ndmin=2)
        y = np.loadtxt(gzip.open(os.path.join(d, f.replace(".data.gz", ".labels0.gz"))), dtype=int) - 1
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > DMAX:
                x = PCA(DMAX).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, f)))
        for j in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = x[idx]
            arrays[f"x{fi}_{j}"] = (xs - xs.mean(0)) / (xs.std() + 1e-12)
            arrays[f"y{fi}_{j}"] = y[idx]
        name = f"real: {f.replace('.data.gz', '').replace('hd_', '').replace('__', '/')} ({x.shape[1]}-D)"
        meta.append({"file": f, "name": name, "D": int(x.shape[1])})
    np.savez_compressed(NPZ, meta=json.dumps(meta), **arrays)
    print(f"saved {len(files)} files x 3 subsamples -> {NPZ}")


def load_subsamples():
    z = np.load(NPZ)
    meta = json.loads(str(z["meta"]))
    if os.environ.get("ONLY2D") == "1":
        meta = [m for m in meta if m["D"] == 2]
    out = []
    for fi, m in enumerate(json.loads(str(z["meta"]))):
        if m not in meta:
            continue
        out.append((m, [(z[f"x{fi}_{j}"], z[f"y{fi}_{j}"]) for j in range(3)]))
    return out


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    keep = y >= 0
    return float(adjusted_rand_score(y[keep], np.asarray(lab)[keep]))


def true_k(y):
    return max(1, len(set(y[y >= 0].tolist())))  # same as eval_universal.score


def run_method(tag, variants):
    """variants: {column name: f(xs, K_true) -> (labels, k_used)}. Writes raw_<tag>.json (per subsample)."""
    data = load_subsamples()
    raw = {"method": tag, "files": []}
    t0 = time.time()
    for m, subs in data:
        rec = {**m, "true_k": [], "ari": {v: [] for v in variants}, "k": {v: [] for v in variants}, "sec": {v: 0.0 for v in variants}}
        for xs, y in subs:
            rec["true_k"].append(true_k(y))
            for v, f in variants.items():
                t = time.time()
                lab, k = f(xs, true_k(y))
                rec["sec"][v] += time.time() - t
                rec["ari"][v].append(ari(y, lab))
                rec["k"][v].append(int(k))
        raw["files"].append(rec)
        print(f"{time.time() - t0:7.1f}s  {m['name']:<40} trueK={rec['true_k']}  " +
              "  ".join(f"{v}: {np.mean(rec['ari'][v]):.3f} k={rec['k'][v]}" for v in variants), flush=True)
    suffix = "_2d" if os.environ.get("ONLY2D") == "1" else ""
    if os.environ.get("RAW_TAG"):
        suffix += "_" + os.environ["RAW_TAG"]
    path = os.path.join(HERE, f"raw_{tag}{suffix}.json")
    json.dump(raw, open(path, "w"), indent=1)
    print("saved", path, f"total {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- stage 2a: TabClustPFN
def tabclustpfn():
    import torch

    repo = os.path.join(HERE, "TabClustPFN")
    sys.path.insert(0, repo)
    from cluster import load_model  # their loader (weights_only, strict=True)
    from configs.inference_config import InferenceConfig, MgrConfig
    from utils.preprocess import DataPreprocessor
    import pandas as pd

    # exp.run_Softari imports the training stack (tensorboard, transformers, rpy2 + R for the MixSim prior), which is
    # not needed for inference. Its TrainerProb.predict_labels is a pure function: take its source verbatim.
    src = open(os.path.join(repo, "exp", "run_Softari.py")).read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "predict_labels")
    ns = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "run_Softari.predict_labels", "exec"), ns)
    predict_labels = ns["predict_labels"]

    dev = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(os.path.join(repo, "checkpoints", "step-10000.ckpt"), dev)
    print("TabClustPFN on", dev, "| max_classes", model.max_classes)
    mgr = MgrConfig(use_amp=False, device=dev)
    icfg = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, CLUSTER_CONFIG=mgr, K_BATCH_SIZE=None)

    def prep(xs, normalization):
        # cluster.py's default pipeline: DataPreprocessor(label enc., nan=zero, z-norm, drop zero-variance columns)
        return DataPreprocessor(categorical_encoding="label", nan_strategy="zero", normalization=normalization,
                                remove_zero_variance=True).fit_transform(pd.DataFrame(xs))

    @torch.no_grad()
    def run(xs, k=None, normalization="z-norm"):  # mirrors cluster.cluster()
        X = torch.from_numpy(prep(xs, normalization).astype(np.float64)).float().to(dev).unsqueeze(0)
        if k is None:
            out = model(X, num_classes=torch.tensor([model.max_classes], device=dev), predict_k=True, inference_config=icfg)
            pred, kk = predict_labels(out, None, config={"use_true_k": False})
        else:
            kt = torch.tensor([k], device=dev)
            out = model(X, num_classes=kt, inference_config=icfg, predict_k=False)
            pred, kk = predict_labels(out if isinstance(out, tuple) else (out,), kt, config={"use_true_k": True})
        return pred.squeeze(0).cpu().numpy(), int(kk.reshape(-1)[0].item())

    def given_k(xs, k):
        if k < 2:  # model has no K=1 option
            return np.zeros(len(xs), int), 1
        return run(xs, min(k, model.max_classes))  # K > 10 not supported: capped at 10

    run_method("tabclustpfn", {
        "auto K": lambda xs, k: run(xs),
        "given K": given_k,
        "auto K, no re-norm": lambda xs, k: run(xs, normalization="none"),
    })


# ---------------------------------------------------------------- stage 2b: Cluster-PFN
def clusterpfn():
    import torch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    repo = os.path.join(HERE, "Cluster-PFN")
    sys.path.insert(0, repo)
    import transformer  # their architecture file

    dev = torch.device(os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
    transformer.device = dev  # PATCH: module hard-codes device = torch.device("cuda"); forward() reads this global

    def load(path, in_features):
        m = transformer.Transformer(256, 4, 512, 4, in_features=in_features, buckets_size=10)  # demo.ipynb settings
        m.load_state_dict(torch.load(os.path.join(repo, path), map_location="cpu", weights_only=True)["model_state_dict"])
        return m.to(dev).eval()

    models = {"hard": {2: load("models/models_original/pfn_hard_2D.pt", 2), 5: load("models/models_original/pfn_hard_5D.pt", 5)},
              "easy": {2: load("models/models_original/pfn_easy_2D.pt", 2), 5: load("models/drive_normal/5D_Easy.pt", 5)}}
    print("Cluster-PFN on", dev)

    def to_input(xs):
        """2-D -> 2-D model. D>5 -> PCA to 5 then 5-D model. D=3,4 -> zero-pad to 5 (no 3/4-D checkpoint exists).
        D=1 (g2mg/h2mg) -> a constant zero column added: the 2-D model sees the same points on a line."""
        if xs.shape[1] == 1:
            xs = np.pad(xs, ((0, 0), (0, 1)))
        D = xs.shape[1]
        if D > 5:
            xs = PCA(5).fit_transform(xs)
        x = np.nan_to_num(MinMaxScaler().fit_transform(xs))  # constant column -> 0; their prior + demo: per-feature min-max to [0, 1]
        if 2 < D < 5:
            x = np.pad(x, ((0, 0), (0, 5 - D)))
        return x, (2 if D == 2 else 5)

    @torch.no_grad()
    def run(xs, which, k=None):  # demo.ipynb: pass 1 with K token 0 -> K; pass 2 conditioned on K -> labels
        x, F = to_input(xs)
        m = models[which][F]
        X = torch.tensor(x, dtype=torch.float32, device=dev).unsqueeze(1)  # (S, B=1, F)
        if k is None:
            _, co = m(X, torch.full((1, 1), 0, dtype=torch.long, device=dev))
            k = int(torch.argmax(co, dim=-1).item()) + 1
        k = min(k, 10)  # K > 10 not supported: capped at 10
        logits, _ = m(X, torch.full((1, 1), k, dtype=torch.long, device=dev))
        return torch.argmax(logits.squeeze(1), dim=1).cpu().numpy(), k

    run_method("clusterpfn", {
        "auto K (hard)": lambda xs, k: run(xs, "hard"),
        "given K (hard)": lambda xs, k: run(xs, "hard", k),
        "auto K (easy)": lambda xs, k: run(xs, "easy"),
        "given K (easy)": lambda xs, k: run(xs, "easy", k),
    })


# ---------------------------------------------------------------- stage 3: report
def boot_ci_from_paired():
    """zoom/paired.py's boot_ci, loaded from its source (importing paired.py pulls in the zoom models)."""
    src = open(os.path.join(ROOT, "zoom", "paired.py")).read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "boot_ci")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "paired.boot_ci", "exec"), ns)
    return ns["boot_ci"]


def report():
    boot_ci = boot_ci_from_paired()
    P = os.path.join(ROOT, "proto", "results")
    U = json.load(open(os.path.join(P, "eval_ckpt_universal.json")))["res"]
    SW = json.load(open(os.path.join(P, "eval_convention.json")))["res"]
    SW1 = json.load(open(os.path.join(P, "eval_convention_conv_s1.json")))["res"]

    res, extra = {}, {}
    cols = []
    for tag, label in (("tabclustpfn", "TabClustPFN"), ("clusterpfn", "Cluster-PFN")):
        path = os.path.join(HERE, f"raw_{tag}.json")
        if not os.path.exists(path):
            path = os.path.join(HERE, f"raw_{tag}_2d.json")
        if not os.path.exists(path):
            continue
        raw = json.load(open(path))
        for rec in raw["files"]:  # in sorted file order: later files overwrite earlier ones, as in eval_universal
            for v, a in rec["ari"].items():
                col = f"{label} {v}"
                if col not in cols:
                    cols.append(col)
                res.setdefault(rec["name"], {})[col] = float(np.mean(a))
                extra.setdefault(rec["name"], {})[col] = {"k": rec["k"][v], "true_k": rec["true_k"], "ari": a, "sec": rec["sec"][v]}

    real = [k for k in U if k.startswith("real: ")]
    groups = {"Real, 2-D (56)": [k for k in real if "(2-D)" in k], "Real, 3-60 features (15)": [k for k in real if "(2-D)" not in k]}
    proj = {"Universal (one pass)": lambda k: U[k]["Universal (one pass)"], "HDBSCAN": lambda k: U[k]["HDBSCAN"],
            "2-D specialist (clusterer v2)": lambda k: U[k].get("2-D specialist (clusterer v2)"),
            "Spectral (given K)": lambda k: U[k]["Spectral (given K)"],
            "Switch model (eval_convention, switch=1)": lambda k: SW[k]["switch=1"],
            "Switch model s1 (conv_s1, switch=1)": lambda k: SW1[k]["switch=1"]}

    def gmean(ks, f):
        v = [f(k) for k in ks]
        if any(x is None for x in v):
            return None
        return float(np.mean(v))

    # eval_universal / eval_convention average the 3-60 group over their real_names LIST, which holds fcps/hepta twice
    # (fcps__hepta and hd_fcps__hepta map to one key). Shown as an extra column so numbers line up with their .md files.
    groups16 = dict(groups)
    groups16["Real, 3-60 (project's 16-entry list, hepta x2)"] = json.load(open(os.path.join(P, "eval_ckpt_universal.json")))["groups"]["Real, 3-60 features (12)"]
    summary, cis = {}, {}
    for g, ks in groups16.items():
        summary[g] = {"n": len(ks)}
        for m, f in proj.items():
            summary[g][m] = gmean(ks, f)
        for c in cols:
            summary[g][c] = gmean(ks, lambda k: res.get(k, {}).get(c))
        if g not in groups:
            continue
        sw = np.array([SW[k]["switch=1"] for k in ks])
        for c in cols:
            if all(c in res.get(k, {}) for k in ks):
                cis[f"{g} | switch minus {c}"] = boot_ci(sw - np.array([res[k][c] for k in ks]))

    # K > 10 datasets (neither baseline can express them)
    big = [k for k in real if k in extra and max(next(iter(extra[k].values()))["true_k"]) > 10]
    json.dump({"res": res, "detail": extra, "groups": groups, "summary": summary, "cis": cis, "k_over_10": big},
              open(os.path.join(HERE, "results_baselines.json"), "w"), indent=1)

    allc = list(proj) + cols
    L = ["# Published learned clusterers on the project's real-data protocol", "",
         "Same 72 files, same 3 subsamples of <= 400 points, same seeds and preprocessing as `proto/eval_universal.py`; "
         "mean ARI over the 3 subsamples, then over datasets (points with label -1 = noise ignored). "
         "Produced by `baselines/run_baselines.py`.", "",
         "Primary baseline settings (fixed before looking at real data): **TabClustPFN auto K** (their `cluster.py` "
         "default: per-column z-norm, K predicted in 2..10) and **Cluster-PFN auto K (hard)** (pfn_hard_2D / pfn_hard_5D, "
         "the checkpoints their external-metrics notebook uses). Other rows are secondary.", "",
         "| Method | " + " | ".join(groups16) + " |", "|---|" + "---:|" * len(groups16)]
    for c in allc:
        L.append(f"| {c} | " + " | ".join("n/a" if summary[g][c] is None else f"{summary[g][c]:.3f}" for g in groups16) + " |")
    L += ["", "## Switch model (eval_convention.json, switch=1) minus baseline: paired bootstrap 95% CI over datasets", "",
          "| Group | Baseline | Difference [95% CI] |", "|---|---|---:|"]
    for key, (mu, lo, hi) in cis.items():
        g, c = key.split(" | switch minus ")
        L.append(f"| {g} | {c} | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 else (' (baseline better) *' if hi < 0 else '')} |")
    L += ["", "\\* = interval excludes zero.", "",
          "## Caveats", "",
          "- Both baselines can only output 2..10 (TabClustPFN) or 1..10 (Cluster-PFN) clusters; 9 of the 56 2-D sets have "
          "more than 10 true clusters (given-K runs are capped at 10 there). Table below drops them.",
          "- TabClustPFN cannot answer K = 1; given-K with K = 1 is scored as all-one-cluster.",
          "- Cluster-PFN has only 2-D and 5-D checkpoints: 3-4 feature data is min-max scaled then zero-padded to 5 columns "
          "(never seen in training); 7-16 feature data is PCA'd to 5 first. Its prior is a plain Gaussian mixture.",
          "- TabClustPFN re-z-normalizes each column (its default), which changes the aspect ratio of 2-D shapes; "
          "the 'no re-norm' row feeds the protocol's globally scaled points directly.",
          "- All inputs are <= 400 points (both models' training ranges cover this; TabClustPFN: <= 1000 rows, <= 64 features).",
          ""]
    ks_ex = [k for k in groups["Real, 2-D (56)"] if k not in big]
    if big and cols:
        L += [f"## 2-D group without the {len(big)} datasets with more than 10 true clusters ({len(ks_ex)} left)", "",
              "| Method | Mean ARI |", "|---|---:|"]
        for c in allc:
            v = gmean(ks_ex, proj[c] if c in proj else (lambda k, c=c: res.get(k, {}).get(c)))
            L.append(f"| {c} | {'n/a' if v is None else f'{v:.3f}'} |")
        L.append("")
    L += ["## Every dataset", "", "| Dataset | true K | Switch | Universal | HDBSCAN | " + " | ".join(cols) + " |",
          "|---|---:|---:|---:|---:|" + "---:|" * len(cols)]
    for k in real:
        tk = next(iter(extra[k].values()))["true_k"] if k in extra else []
        L.append(f"| {k} | {max(tk) if tk else ''} | {SW[k]['switch=1']:.2f} | {U[k]['Universal (one pass)']:.2f} | {U[k]['HDBSCAN']:.2f} | "
                 + " | ".join(f"{res[k][c]:.2f}" if c in res.get(k, {}) else "" for c in cols) + " |")
    open(os.path.join(HERE, "results_baselines.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[: 8 + len(allc) + 6 + len(cis) + 20]))


if __name__ == "__main__":
    {"prepare": prepare, "tabclustpfn": tabclustpfn, "clusterpfn": clusterpfn, "report": report}[sys.argv[1]]()

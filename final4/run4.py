"""Test 4 (PREREGISTRATION.md): every method on the same 800-point samples of the 19 frozen real datasets.

    python run4.py smoke     # 2 DEV datasets only (never test data): crash check
    python run4.py run       # the test -> raw4.json
    python run4.py analyze   # -> RESULTS.md, results_tests.json
"""

import ast
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

os.environ.setdefault("CKPT", "ckpt_vbig_control_q2.pt")   # read by blur_picker at import (frozen in the plan)
os.environ.setdefault("NPTS", "800")
os.environ.setdefault("TAG", "_big4h800")

import numpy as np  # noqa: E402
import torch  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "final", "final2"):
    sys.path.insert(0, os.path.join(ROOT, sub))
NS, REF, SEEDS = 800, 1024, (0, 1, 2)
EXCLUDED = {"pendigits", "optdigits", "usps"}          # DEVIATIONS.md 3
FAMILY = {"cellbench3": "cellbench", "cellbench5": "cellbench", "stl10": "imagenet-derived", "imagenette": "imagenet-derived"}
KIND = {}
METHODS = ["OURS", "GMM + BIC", "TabClustPFN", "HDBSCAN", "Ensemble (test 2)", "Main model alone", "s1 + TTA"]


def datasets(smoke=False):
    if smoke:  # two DEV datasets (realdata), never test data
        from eval_grid import full_sets

        out = []
        for name, x, y, r in full_sets():
            if name.startswith(("fcps/hepta", "uci/wine")):
                out.append((name, x.astype(np.float32), y))
        return out
    man = json.load(open(os.path.join(HERE, "data", "manifest.json")))
    out = []
    for m in man:
        if m["name"] in EXCLUDED:
            continue
        z = np.load(os.path.join(HERE, "data", m["name"] + ".npz"))
        KIND[m["name"]] = m["kind"]
        out.append((m["name"], z["X"], z["y"]))
        if m.get("secondary"):
            s = m["secondary"]
            z = np.load(os.path.join(HERE, "data", s["name"] + ".npz"))
            KIND[s["name"]] = "secondary: " + s["kind"]
            out.append((s["name"], z["X"], z["y"]))
    return out


def spread(x, xs, lab):
    from sklearn.neighbors import KNeighborsClassifier

    lab = np.asarray(lab)
    keep = lab >= 0
    return KNeighborsClassifier(1).fit(xs[keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    k = y >= 0
    return float(adjusted_rand_score(y[k], np.asarray(lab)[k]))


def gmm_bic(xs):
    from sklearn.mixture import GaussianMixture

    best, lab = np.inf, np.zeros(len(xs), int)
    for k in range(1, 11):
        try:
            g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(xs)
        except ValueError:
            continue
        b = g.bic(xs)
        if b < best:
            best, lab = b, g.predict(xs)
    return lab


def hdbscan(xs):
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=10).fit_predict(xs)


def cpu_baselines(xs):
    return {"GMM + BIC": gmm_bic(xs), "HDBSCAN": hdbscan(xs)}


class TabClust:
    """TabClustPFN choosing K, exactly as baselines/run_baselines.py tabclustpfn() 'auto K' (test 2). Runs in its own
    process (run4.py tabclust ...), with only its repo on the path: proto/model.py would shadow its 'model' package."""

    def __init__(self):
        import pandas as pd

        repo = os.path.join(ROOT, "baselines", "TabClustPFN")
        sys.path[:] = [repo] + [q for q in sys.path if not q.startswith(ROOT)]
        from cluster import load_model
        from configs.inference_config import InferenceConfig, MgrConfig
        from utils.preprocess import DataPreprocessor

        src = open(os.path.join(repo, "exp", "run_Softari.py")).read()
        fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "predict_labels")
        ns = {"torch": torch, "np": np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "run_Softari.predict_labels", "exec"), ns)
        self.predict_labels = ns["predict_labels"]
        self.model = load_model(os.path.join(repo, "checkpoints", "step-10000.ckpt"), "cuda")
        mgr = MgrConfig(use_amp=False, device="cuda")
        self.icfg = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, CLUSTER_CONFIG=mgr, K_BATCH_SIZE=None)
        self.prep = lambda xs: DataPreprocessor(categorical_encoding="label", nan_strategy="zero", normalization="z-norm",
                                                remove_zero_variance=True).fit_transform(pd.DataFrame(xs))

    @torch.no_grad()
    def __call__(self, xs):
        X = torch.from_numpy(self.prep(xs).astype(np.float64)).float().cuda().unsqueeze(0)
        out = self.model(X, num_classes=torch.tensor([self.model.max_classes], device="cuda"), predict_k=True, inference_config=self.icfg)
        pred, _ = self.predict_labels(out, None, config={"use_true_k": False})
        return pred.squeeze(0).cpu().numpy()


def run(smoke=False):
    import joblib

    import blur_picker as bp
    from run import Ours
    from run2 import WINNER, Ens

    main = bp.S1()                                                    # the main model (ckpt_vbig_control_q2.pt)
    picker = joblib.load(os.path.join(ROOT, "proto", "results", "blur_picker_big4h800.joblib"))
    ens, s1 = Ens(WINNER), Ours("ckpt_conv_s1.pt", 8)
    # TabClustPFN first, in its own process, on exactly the samples used below
    data = list(datasets(smoke))
    tin = {}
    for name, x, y in data:
        for seed in SEEDS:
            pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
            tin[f"{name}|{seed}"] = x[pm[:min(NS, len(x))]].astype(np.float64)
    fin, fout = os.path.join(HERE, "tab_in.npz"), os.path.join(HERE, "tab_out.npz")
    np.savez(fin, **tin)
    import subprocess

    r = subprocess.run([sys.executable, os.path.abspath(__file__), "tabclust", fin, fout], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError("TabClustPFN process failed")
    tout = np.load(fout)
    out = {}
    t0 = time.time()
    with Pool(20) as pool:
        for name, x, y in data:
            x = x.astype(np.float64)
            rec = {m: [] for m in METHODS}
            rec["choice"], rec["tab_points"] = [], []
            for seed in SEEDS:
                pm = np.random.default_rng([seed, len(x)]).permutation(len(x))
                si, ri = pm[:min(NS, len(x))], pm[:min(REF, len(x))]
                xs = x[si]
                sc, feats = bp.score_many(main, pool, [(x, y, si, ri)])[0]
                pred = np.array([m.predict(feats[None])[0] for m in picker])
                choice = bp.PAIRS[int(np.argmax(pred))]
                rec["OURS"].append(sc[choice])
                rec["Main model alone"].append(sc[(0.0, "s1")])
                rec["choice"].append(f"blur {choice[0]} + {choice[1]}")
                cb = pool.apply(cpu_baselines, (xs,))
                for k, lab in cb.items():
                    rec[k].append(ari(y, spread(x, xs, lab)))
                lab = tout[f"{name}|{seed}|lab"]
                used = int(tout[f"{name}|{seed}|used"])
                rec["tab_points"].append(used)
                rec["TabClustPFN"].append(ari(y, spread(x, xs[:used], lab[:used])))
                rec["Ensemble (test 2)"].append(ari(y, spread(x, xs, ens.auto(xs))))
                rec["s1 + TTA"].append(ari(y, spread(x, xs, s1.auto(xs))))
            out[name] = {**{m: float(np.mean(rec[m])) for m in METHODS}, "choice": rec["choice"], "tab_points": rec["tab_points"],
                         "n": int(len(x)), "kind": KIND.get(name, "dev"), "family": FAMILY.get(name, name)}
            print(f"{time.time() - t0:6.0f}s {name:<22} " + "  ".join(f"{m}: {out[name][m]:.3f}" for m in METHODS) + f"  | {rec['choice'][0]}", flush=True)
    path = os.path.join(HERE, "raw4_smoke.json" if smoke else "raw4.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


def analyze():
    raw = json.load(open(os.path.join(HERE, "raw4.json")))
    prim = {n: v for n, v in raw.items() if not v["kind"].startswith("secondary")}
    fams = sorted({v["family"] for v in prim.values()})

    def fam_means(m):
        return np.array([np.mean([v[m] for v in prim.values() if v["family"] == f]) for f in fams])

    rb = np.random.default_rng(0)
    L = ["# Test 4 results (real data, 4 kinds; plan in PREREGISTRATION.md, committed before the run)", "",
         f"{len(prim)} datasets, {len(fams)} families. ARI on all points, mean of 3 samples of 800 points; family-weighted.", "",
         "## Pre-registered hypotheses (paired bootstrap over families, 4,000 resamples)", "",
         "| | Comparison | OURS | other | Difference [95% CI] | Verdict |", "|---|---|---:|---:|---:|---|"]
    res = {}
    ours = fam_means("OURS")
    for h, other in (("H1", "GMM + BIC"), ("H2", "TabClustPFN"), ("H3", "HDBSCAN"), ("H4", "Ensemble (test 2)")):
        o = fam_means(other)
        d = ours - o
        bs = [rb.choice(d, len(d)).mean() for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        verdict = "**better**" if lo > 0 else ("**worse**" if hi < 0 else "not significant")
        res[h] = {"other": other, "diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "verdict": verdict}
        L.append(f"| {h} | OURS vs {other} | {ours.mean():.3f} | {o.mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {verdict} |")
    claim = res["H1"]["verdict"] == "**better**" and res["H2"]["verdict"] == "**better**"
    L += ["", f"Claim rule (H1 and H2 both better): **{'MET' if claim else 'NOT MET'}**", "",
          "## Every method (family-weighted mean ARI) and by kind (secondary)", ""]
    kinds = sorted({v["kind"] for v in prim.values()})
    L += ["| Method | All | " + " | ".join(kinds) + " |", "|---|---:|" + "---:|" * len(kinds)]
    for m in METHODS:
        row = [f"{fam_means(m).mean():.3f}"] + [f"{np.mean([v[m] for v in prim.values() if v['kind'] == k]):.3f}" for k in kinds]
        L.append(f"| {m} | " + " | ".join(row) + " |")
    sec = {n: v for n, v in raw.items() if v["kind"].startswith("secondary")}
    if sec:
        L += ["", "Cytometry with all cells kept (secondary): " + ", ".join(f"{n}: OURS {v['OURS']:.3f}, GMM {v['GMM + BIC']:.3f}, TabClustPFN {v['TabClustPFN']:.3f}" for n, v in sec.items())]
    ch = [c for v in prim.values() for c in v["choice"]]
    L += ["", "OURS chose: " + ", ".join(f"{c} ({ch.count(c)})" for c in sorted(set(ch), key=ch.count, reverse=True)),
          "", "## Every dataset", "", "| Dataset | kind | n | " + " | ".join(METHODS) + " |", "|---|---|---:|" + "---:|" * len(METHODS)]
    for n, v in raw.items():
        L.append(f"| {n} | {v['kind']} | {v['n']:,} | " + " | ".join(f"{v[m]:.3f}" for m in METHODS) + " |")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HERE, "results_tests.json"), "w"), indent=1)
    print("\n".join(L))


def tabclust_process(fin, fout):
    """Own process: TabClustPFN on every sample in fin; fallback to the first 400 points if 800 fails (plan)."""
    tab = TabClust()
    z = np.load(fin)
    out = {}
    for k in z.files:
        xs = z[k]
        try:
            lab, used = tab(xs), len(xs)
        except Exception as e:  # noqa: BLE001
            print(f"TabClustPFN on {len(xs)} points failed for {k} ({e!r}); using the first 400", flush=True)
            lab, used = np.concatenate([tab(xs[:400]), -np.ones(len(xs) - 400, int)]), 400
        out[k + "|lab"], out[k + "|used"] = np.asarray(lab, int), np.array(used)
    np.savez(fout, **out)
    print(f"TabClustPFN done: {len(z.files)} samples", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "tabclust":
        tabclust_process(sys.argv[2], sys.argv[3])
    else:
        {"smoke": lambda: run(True), "run": run, "analyze": analyze}[sys.argv[1]]()

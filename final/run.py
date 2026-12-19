"""The final, pre-registered comparison (see final/PREREGISTRATION.md for what is fixed in advance).

Same protocol as every earlier real-data table: per dataset, columns z-scored when D > 2, PCA to 16 when
D > 16, 3 random subsamples of <= 400 points (seed = sum of the file name's characters), each subsample
centered and scaled; ARI ignoring noise points (label -1); mean over subsamples, then over datasets.

    # 1. make the subsamples for a group of datasets (folder of .data.gz/.labels0.gz or .npz files)
    ../.venv/bin/python run.py prepare dev ../realdata/data
    # 2. run our models + classical baselines on them (writes raw_<group>_ours.json)
    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python run.py ours dev
    # 3. competitors: SUBSAMPLES=final/subsamples_dev.npz RAW_TAG=dev python ../baselines/run_baselines.py ...
    # 4. table with paired bootstrap CIs
    ../.venv/bin/python run.py report dev
"""

import gzip
import json
import os
import sys
import time
import warnings

import torch  # noqa: F401  (import torch before sklearn/scipy: macOS OpenMP crash otherwise)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
for sub in ("proto", "zoom"):
    sys.path.insert(0, os.path.join(ROOT, sub))
warnings.filterwarnings("ignore")
DMAX = 16


# ------------------------------------------------------------------ data
def load_file(path):
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        X, y = d["X"].astype(float), d["y"].astype(int)
        if "cat_mask" in d and np.asarray(d["cat_mask"]).any():  # one-hot categorical columns (TabClustPFN's
            cm = np.asarray(d["cat_mask"]).astype(bool)  # protocol for every method other than their own)
            cols = [X[:, ~cm]]
            for j in np.where(cm)[0]:
                v = np.nan_to_num(X[:, j], nan=-1)
                cols.append((v[:, None] == np.unique(v)[None]).astype(float))
            X = np.concatenate(cols, 1)
        if np.isnan(X).any():  # missing values: column mean
            X = np.where(np.isnan(X), np.nanmean(X, 0), X)
        X = X[:, np.nanstd(X, 0) > 0]
        lab = y >= 0
        y = np.full(len(y), -1)
        y[lab] = np.unique(d["y"].astype(int)[lab], return_inverse=True)[1]
        return X, y, str(d["name"]) if "name" in d else os.path.basename(path)[:-4]
    X = np.loadtxt(gzip.open(path), ndmin=2)
    y = np.loadtxt(gzip.open(path.replace(".data.gz", ".labels0.gz")), dtype=int) - 1  # 0 = noise -> -1
    name = os.path.basename(path).replace(".data.gz", "").replace("hd_", "").replace("__", "/")
    return X, y, name


def prepare(group, folder):
    """folder: a directory of datasets, or a .txt file listing dataset paths (relative to the project root)."""
    from sklearn.decomposition import PCA

    if folder.endswith(".txt"):
        paths = [os.path.join(ROOT, line.strip()) for line in open(folder) if line.strip() and not line.startswith("#")]
    else:
        paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".data.gz") or f.endswith(".npz")]
    arrays, meta, seen = {}, [], set()
    for path in paths:
        f = os.path.basename(path)
        x, y, name = load_file(path)
        if (y >= 0).sum() == 0:  # unlabelled (Old Faithful): nothing to score
            continue
        if name in seen:  # the same dataset twice (e.g. hepta in two batteries): count once
            continue
        seen.add(name)
        ok = np.isfinite(x).all(1)
        x, y = x[ok], y[ok]
        if x.shape[1] > 2:
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            if x.shape[1] > DMAX:
                x = PCA(DMAX).fit_transform(x)
        r = np.random.default_rng(sum(map(ord, f)))
        fi = len(meta)
        for j in range(3):
            idx = r.choice(len(x), min(400, len(x)), replace=False)
            xs = x[idx]
            arrays[f"x{fi}_{j}"] = (xs - xs.mean(0)) / (xs.std() + 1e-12)
            arrays[f"y{fi}_{j}"] = y[idx]
        meta.append({"file": f, "name": f"{name} ({x.shape[1]}-D)", "D": int(x.shape[1]), "n": int(len(x))})
    path = os.path.join(HERE, f"subsamples_{group}.npz")
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
    print(f"{group}: {len(meta)} datasets x 3 subsamples -> {path}")


def load(group):
    z = np.load(os.path.join(HERE, f"subsamples_{group}.npz"))
    meta = json.loads(str(z["meta"]))
    return [(m, [(z[f"x{i}_{j}"], z[f"y{i}_{j}"]) for j in range(3)]) for i, m in enumerate(meta)]


def ari(y, lab):
    from sklearn.metrics import adjusted_rand_score

    k = y >= 0
    return float(adjusted_rand_score(y[k], np.asarray(lab)[k]))


def true_k(y):
    return max(1, len(set(y[y >= 0].tolist())))


# ------------------------------------------------------------------ our models
class Ours:
    """The definition-switch clusterer (switch fixed to 1 = component). tta > 1: average the pair and noise
    probabilities over the identity + (tta - 1) random rotations/reflections of the data (seeded)."""

    def __init__(self, ckpt, tta=1):
        from train_convention import load_conv

        self.dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.m = load_conv(os.path.join(ROOT, "proto", ckpt), self.dev)
        self.tta = tta

    @torch.no_grad()
    def probs(self, x):
        n, D = x.shape
        r = np.random.default_rng(1234)
        P, nz = 0.0, 0.0
        for t in range(self.tta):
            xr = x if t == 0 else x @ np.linalg.qr(r.normal(size=(D, D)))[0]
            xp = np.zeros((n, DMAX), np.float32)
            xp[:, :D] = (xr - xr.mean(0)) / (xr.std() + 1e-9)
            xt = torch.from_numpy(xp[None]).to(self.dev)
            lg, nl = self.m(xt, torch.ones(xt.shape[:2], device=self.dev))
            P = P + torch.sigmoid(lg[0]).float().cpu().numpy()
            nz = nz + torch.sigmoid(nl[0]).float().cpu().numpy()
        return P / self.tta, nz / self.tta

    def auto(self, x):
        from model import decode

        P, nz = self.probs(x)
        return decode(P, nz > 0.5)

    def given_k(self, x, k):
        """Same pair probabilities, average-linkage tree cut at the true K (for the given-K comparison)."""
        from sklearn.cluster import AgglomerativeClustering

        if k < 2:
            return np.zeros(len(x), int)
        P, _ = self.probs(x)
        D = 1 - (P + P.T) / 2
        np.fill_diagonal(D, 0)
        return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)


# ------------------------------------------------------------------ classical baselines (fixed settings)
def classical():
    import genieclust
    from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    def gmm_bic(x):
        best, lab = np.inf, np.zeros(len(x), int)
        for k in range(1, 11):
            try:
                g = GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=0).fit(x)
            except ValueError:
                continue
            b = g.bic(x)
            if b < best:
                best, lab = b, g.predict(x)
        return lab

    def spectral(x, k):
        if k < 2:
            return np.zeros(len(x), int)
        try:
            return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=0, assign_labels="cluster_qr").fit_predict(x)
        except Exception:
            return KMeans(k, n_init=4, random_state=0).fit_predict(x)

    def genie(x, k):
        if x.shape[1] == 1:  # its MST code rejects one column; a constant second column keeps every distance
            x = np.c_[x, np.zeros(len(x))]
        return np.zeros(len(x), int) if k < 2 else genieclust.Genie(n_clusters=k, verbose=False).fit_predict(x)

    def hdbscan_oracle(x, y):
        """UPPER BOUND, not a real method: HDBSCAN with the settings that score best against the true labels."""
        best = -1.0
        for mcs in (5, 10, 15, 25, 40, 60):
            for ms in (None, 3, 10):
                if max(mcs if ms is None else ms, mcs) > len(x):  # setting impossible for this many points (final2/DEVIATIONS.md)
                    continue
                best = max(best, ari(y, HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(x)))
        return best

    auto = {
        "HDBSCAN (default, min_cluster_size=10)": lambda x: HDBSCAN(min_cluster_size=10).fit_predict(x),
        "GMM + BIC": gmm_bic,
    }
    given = {
        "Genie (given K)": genie,
        "Spectral (given K)": spectral,
        "k-means (given K)": lambda x, k: np.zeros(len(x), int) if k < 2 else KMeans(k, n_init=4, random_state=0).fit_predict(x),
    }
    return auto, given, hdbscan_oracle


def run_ours(group, models):
    """models: {label: (ckpt, tta)}. Writes raw_<group>_ours.json: ARI per dataset per method (mean of 3)."""
    data = load(group)
    auto, given, oracle = classical()
    ours = {lab: Ours(ck, tta) for lab, (ck, tta) in models.items()}
    out, t0 = {}, time.time()
    for m, subs in data:
        rec = {}
        for xs, y in subs:
            k = true_k(y)
            for lab, o in ours.items():
                rec.setdefault(f"{lab} (auto K)", []).append(ari(y, o.auto(xs)))
                rec.setdefault(f"{lab} (given K)", []).append(ari(y, o.given_k(xs, k)))
            for lab, f in auto.items():
                rec.setdefault(lab, []).append(ari(y, f(xs)))
            for lab, f in given.items():
                rec.setdefault(lab, []).append(ari(y, f(xs, k)))
            rec.setdefault("HDBSCAN, best settings per dataset (oracle upper bound)", []).append(oracle(xs, y))
        out[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
        print(f"{time.time() - t0:7.0f}s {m['name']:<45} " + "  ".join(f"{k[:14]} {v:.2f}" for k, v in list(out[m['name']].items())[:4]), flush=True)
    path = os.path.join(HERE, f"raw_{group}_ours.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    for name, rec in out.items():  # merge, so models can be added later without rerunning the rest
        old.setdefault(name, {}).update(rec)
    json.dump(old, open(path, "w"), indent=1)
    print("saved", path)


def report(group, primary, against, split_2d=True):
    """Mean ARI per method, and paired bootstrap CI of primary minus each method in `against`."""
    from paired import boot_ci

    raw = json.load(open(os.path.join(HERE, f"raw_{group}_ours.json")))
    for comp in ("tabclustpfn", "clusterpfn"):  # competitor runs on the same subsamples, if present
        p = os.path.join(ROOT, "baselines", f"raw_{comp}_{group}.json")
        if os.path.exists(p):
            for rec in json.load(open(p))["files"]:
                nm = rec["name"]
                if nm in raw:
                    for v, a in rec["ari"].items():
                        raw[nm][f"{'TabClustPFN' if comp == 'tabclustpfn' else 'Cluster-PFN'} {v}"] = float(np.mean(a))
    names = sorted(raw)
    groups = {"all": names}
    if split_2d:
        groups = {"2-D": [n for n in names if n.endswith("(2-D)")], "3+ features": [n for n in names if not n.endswith("(2-D)")]}
    lines = []
    for g, ns in groups.items():
        if not ns:
            continue
        meths = [k for k in raw[ns[0]] if all(k in raw[n] for n in ns)]
        lines += [f"\n### {group}: {g} ({len(ns)} datasets)\n", "| Method | Mean ARI | Primary minus method [95% CI] |", "|---|---:|---:|"]
        pv = np.array([raw[n][primary] for n in ns])
        for k in sorted(meths, key=lambda k: -np.mean([raw[n][k] for n in ns])):
            v = np.array([raw[n][k] for n in ns])
            ci = "" if k == primary or k not in against else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*boot_ci(pv - v))
            lines.append(f"| {'**' + k + '**' if k == primary else k} | {v.mean():.3f} | {ci} |")
    txt = "\n".join(lines)
    open(os.path.join(HERE, f"report_{group}.md"), "w").write(f"# Results: {group}\n\nPrimary: {primary}\n{txt}\n")
    print(txt)


if __name__ == "__main__":
    cmd, group = sys.argv[1], sys.argv[2]
    if cmd == "prepare":
        prepare(group, sys.argv[3])
    elif cmd == "ours":
        models = json.loads(os.environ["MODELS"])  # e.g. '{"Switch s1": ["ckpt_conv_s1.pt", 1]}'
        run_ours(group, models)
    elif cmd == "report":
        report(group, os.environ["PRIMARY"], json.loads(os.environ.get("AGAINST", "[]")))

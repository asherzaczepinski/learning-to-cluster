"""For the site's 3D explorer (runs on the rented GPU, never on the Mac): test 8's seed-0 sample of every real dataset
and of 10 shape datasets, the answer of each of the picker's five options on it (same code as test 8), the true
groups, and a 3-D view (PCA of the sample). Picks come from final8/raw8.json (seed 0). -> site/viz_data.json

    python site/viz_labels.py
"""

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker"))
sys.path.insert(0, os.path.join(ROOT, "proto"))
import pick  # noqa: E402


def main():
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score as AR

    raw = json.load(open(os.path.join(ROOT, "final8", "raw8.json")))
    man = json.load(open(os.path.join(ROOT, "final8", "data", "manifest.json")))
    syn = json.load(open(os.path.join(ROOT, "final8", "data", "manifest_synth.json")))
    names = [(m["name"], m["kind"].split(" ")[0]) for m in man] + [(m["name"], "shapes") for m in syn[:10]]
    data = []
    for n, kind in names:
        z = np.load(os.path.join(ROOT, "final8", "data", n + ".npz"))
        x, y = z["X"].astype(np.float64), z["y"]
        pm = np.random.default_rng([0, len(x)]).permutation(len(x))   # test 8's seed-0 sample
        xs = x[pm[:min(pick.NS, len(x))]]
        data.append((n, kind, xs, y[pm[:len(xs)]]))
    pool = Pool(max(2, min(16, (os.cpu_count() or 4) - 2)))
    gpu = pick.GPU()
    t0 = time.time()
    cpu = pool.map_async(pick.cpu_methods, [d[2] for d in data], chunksize=1)
    g = [gpu.run(d[2]) for d in data]
    dec = pool.map(pick.decode_job, [jobs[0] for jobs, _ in g] + [jobs[4] for jobs, _ in g], chunksize=1)
    c = cpu.get()
    out = []
    for i, ((n, kind, xs, ys), (cf, _, _, _)) in enumerate(zip(data, c)):
        lab = {**{k: np.asarray(v) for k, v in cf.items()}, "SHAPES": dec[i], "GRAPH": dec[len(data) + i]}
        P = PCA(3, random_state=0).fit_transform(xs) if xs.shape[1] >= 3 else np.c_[xs, np.zeros((len(xs), 3 - xs.shape[1]))]
        P = P / (np.abs(P).max(0) + 1e-9)
        r = raw[n]
        out.append({"id": n, "kind": kind, "k": int(len(set(ys.tolist()))), "pick": r["picks"][0],
                    "pts": np.round(P, 3).tolist(), "truth": ys.astype(int).tolist(),
                    "labels": {m: lab[m].astype(int).tolist() for m in pick.METHODS},
                    "ari": {m: round(float(AR(ys, lab[m])), 3) for m in pick.METHODS},
                    "full": {"picker": r["PICKER"], "gmm": r["GMM + BIC"], "crn": r["ClustRecNet"]}})
        print(f"{time.time() - t0:5.0f}s {n:<20} pick {r['picks'][0]:<8} sample ARI " + " ".join(f"{m} {out[-1]['ari'][m]:.2f}" for m in pick.METHODS), flush=True)
    json.dump(out, open(os.path.join(HERE, "viz_data.json"), "w"), separators=(",", ":"))
    print("VIZ DONE", len(out), flush=True)


if __name__ == "__main__":
    main()

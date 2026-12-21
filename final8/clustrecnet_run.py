"""ClustRecNet (github.com/mrbakhtyari/ClustRecNet, commit in CHECKPOINTS_SHA256.txt) by its own real-data recipe
(src/analysis/real_world_dataset_ablation.py), as fixed in PREREGISTRATION.md: StandardScaler, its prepare_tensor,
the released models/resnet.pth picks one of its 10 algorithms, the number of groups 2-15 by silhouette ("SIL");
DBSCAN / HDBSCAN / OPTICS with library defaults (its per-dataset configs do not exist for our data).

    python clustrecnet_run.py <repo dir> <in.npz> <out.npz>     (in: key -> sample; out: key|lab, key|algo)
"""

import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ALGOS = ["kmeans", "kmedians", "spectral_clustering", "ward", "agglomerative", "dbscan", "hdbscan", "optics", "birch", "gaussian"]
K_PARAM = {"kmeans": "n_clusters", "kmedians": "n_clusters", "spectral_clustering": "n_clusters", "ward": "n_clusters",
           "agglomerative": "n_clusters", "birch": "n_clusters", "gaussian": "n_components"}


def main(repo, fin, fout):
    sys.path.insert(0, repo)
    import torch
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    from src.clust_utils import build_model, prepare_tensor
    from src.clustering.algorithms import ClusteringAlgorithmFactory

    data = dict(np.load(fin))
    names = sorted(data)
    std = {k: {"X_standard": StandardScaler().fit_transform(data[k]), "labels": np.zeros(len(data[k]))} for k in names}
    padded = prepare_tensor(std, names, seed=0)
    model = build_model("resnet", f"{repo}/models/resnet.pth")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fac = ClusteringAlgorithmFactory()
    out = {}
    for i, k in enumerate(names):
        X = std[k]["X_standard"]
        with torch.no_grad():
            algo = ALGOS[int(np.argmax(model(torch.tensor(padded[i]).float().to(dev)).cpu().numpy()[0]))]
        if algo in K_PARAM:
            best, lab = -np.inf, np.zeros(len(X), int)
            for n in range(2, 16):
                cfg = {K_PARAM[algo]: n}
                if algo in ("kmeans", "kmedians", "spectral_clustering", "gaussian"):
                    cfg["random_state"] = 0
                if algo == "ward":
                    cfg["linkage"] = "ward"
                try:
                    lb = fac.create_algorithm(algo, cfg).fit_predict(X)
                    s = silhouette_score(X, lb) if len(np.unique(lb)) > 1 else -1
                except Exception:  # noqa: BLE001
                    continue
                if s > best:
                    best, lab = s, lb
        else:
            lab = fac.create_algorithm(algo, {}).fit_predict(X)
        out[f"{k}|lab"] = np.asarray(lab)
        out[f"{k}|algo"] = np.array(algo)
        print(f"{k}: {algo}, {len(set(np.asarray(lab).tolist()))} groups", flush=True)
    np.savez(fout, **out)


if __name__ == "__main__":
    main(*sys.argv[1:4])

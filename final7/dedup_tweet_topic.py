"""Test 7 deviation 3 (before any model run): tweet_topic's "all splits" overlap (train_all repeats the other training
splits), so most tweets appear 2-3 times. Keep the first copy of each repeated row (rounded to 5 decimals), then
z-score again. Same rows, same PCA basis; only the copies go."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(HERE, "data", "tweet_topic.npz")
z = np.load(p)
X, y = z["X"].astype(np.float64), z["y"]
_, first, inv = np.unique(np.round(X, 5), axis=0, return_index=True, return_inverse=True)
clash = sum(len(set(y[inv.ravel() == g].tolist())) > 1 for g in range(len(first)))
keep = np.sort(first)
X, y = X[keep], y[keep]
X = (X - X.mean(0)) / (X.std(0) + 1e-12)
np.savez_compressed(p, X=X.astype(np.float32), y=y)
man = json.load(open(os.path.join(HERE, "data", "manifest.json")))
for m in man:
    if m["name"] == "tweet_topic":
        m["n"], m["note"] = int(len(X)), "deduplicated (DEVIATIONS.md 3)"
json.dump(man, open(os.path.join(HERE, "data", "manifest.json"), "w"), indent=1)
print(f"tweet_topic: {len(keep)} unique rows kept of {len(inv)}; repeated rows with conflicting labels: {clash}; "
      f"groups {len(set(y.tolist()))}, sizes {np.bincount(y).tolist()}")

"""Dev check for Asher's views model: does seeing heat maps of ALL points help?

DEV datasets only (realdata/data, full size up to 50,000 points; the same sets as eval_grid.py). For each dataset and
3 random samples of n points: the model clusters the sample, every other point takes its nearest sampled point's group.
One view each (no test-time averaging), so views model and control differ only in the views.

    MODELS='{"VIEWS, 8 h": ["ckpt_vbig.pt", true, 800]}' OUT=eval_vbig python eval_views_model.py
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
from model import PairClusterer, decode  # noqa: E402
from run import ari  # noqa: E402
from train_convention import load_conv  # noqa: E402
from views_model import ViewsClusterer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_views(path):
    ck = torch.load(os.path.join(HERE, path), map_location="cpu")
    a = ck["args"]
    base = PairClusterer(d=a["d"], layers=a["layers"], heads=a["heads"], in_dim=a["in_dim"], sigma=a["sigma"], focus=True)
    if ck.get("graphs"):
        from graphs_model import GraphsClusterer

        m = GraphsClusterer(base)
    else:
        m = ViewsClusterer(base)
    m.load_state_dict(ck["model"])
    return m.to(DEV).eval()


def pad(x):
    out = np.zeros((len(x), DMAX), np.float32)
    out[:, :x.shape[1]] = x
    return torch.from_numpy(out[None]).to(DEV)


@torch.no_grad()
def cluster(model, xs, xall, views):
    xp = pad(xs)
    f = torch.ones(xp.shape[:2], device=DEV)
    if views:
        xa = pad(xall)
        lg, nl = model(xp, f, xa, torch.ones(xa.shape[:2], dtype=torch.bool, device=DEV))
    else:
        lg, nl = model(xp, f)
    return decode(torch.sigmoid(lg[0]).float().cpu().numpy(), torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5)


def main():
    """MODELS (JSON env): {"label": [checkpoint, uses_views, n_sampled_points]}. Writes results/<OUT>.json. Each box
    scores its own models; merge_views.py combines them (same datasets, same samples: seeds depend only on the data)."""
    from sklearn.neighbors import KNeighborsClassifier

    spec = json.loads(os.environ["MODELS"])
    spec = {k: v for k, v in spec.items() if os.path.exists(os.path.join(HERE, v[0]))}
    loaded = {k: ((load_views(ck) if views else load_conv(os.path.join(HERE, ck), DEV)), views, ns) for k, (ck, views, ns) in spec.items()}
    out = {}
    for name, x, y, r in full_sets():
        rec = {"n": len(x)}
        for mname, (m, views, ns) in loaded.items():
            s = []
            for seed in range(3):
                i = np.random.default_rng([seed, len(x), ns]).choice(len(x), min(ns, len(x)), replace=False)
                lab = cluster(m, x[i], x, views)
                keep = lab >= 0
                full = KNeighborsClassifier(1).fit(x[i][keep], lab[keep]).predict(x) if keep.any() else np.zeros(len(x), int)
                s.append(ari(y, full))
            rec[mname] = float(np.mean(s))
        out[name] = rec
        print(f"{name:<36} n {len(x):6d}  " + "  ".join(f"{k}: {v:.3f}" for k, v in rec.items() if k != "n"), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", os.environ.get("OUT", "eval_views_model") + ".json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()

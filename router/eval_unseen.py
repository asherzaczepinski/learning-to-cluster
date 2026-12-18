"""Router on mixed scenes it never practiced on (stretched touching blobs +
interlocking spirals + a uniform square). Paired bootstrap CIs vs the oracle."""
import os, sys
import torch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto")); sys.path.insert(0, os.path.join(HERE, "..", "zoom"))
from eval_router import ari, cut_k, lwca, dev
from experts import EXPERTS, coassign as coassign_np
from model import PairClusterer, decode
from paired import boot_ci
from router import coassign_t, load
T = np.load(os.path.join(HERE, "test_unseen.npz"))
X, Y, E = T["mixed_unseen_X"], T["mixed_unseen_Y"].astype(int), T["mixed_unseen_E"].astype(int)
per_exp = np.array([[ari(Y[d], E[d, a]) for a in range(len(EXPERTS))] for d in range(len(X))])
res = {"Best single algorithm (oracle)": per_exp.max(1), "Best fixed algorithm overall": per_exp[:, per_exp.mean(0).argmax()]}
best_name = EXPERTS[per_exp.mean(0).argmax()]
with torch.no_grad():
    for name, f in (("Router v3 (varied training)", "router_v3.pt"), ("Router v2", "router_v2.pt"), ("Global router v2", "router_global_v2.pt"), ("Router v1", "router.pt")):
        m = load(os.path.join(HERE, f), dev)
        sc = []
        for d in range(len(X)):
            S, g = m(torch.from_numpy(X[d:d+1]).to(dev), coassign_t(torch.from_numpy(E[d:d+1]).to(dev)))
            sc.append(ari(Y[d], decode(S[0].cpu().numpy(), np.zeros(X.shape[1], bool))))
        res[name] = np.array(sc)
    ck = torch.load(os.path.join(HERE, "..", "proto", "ckpt.pt"), map_location="cpu")
    e2e = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"]); e2e.load_state_dict(ck["model"]); e2e = e2e.to(dev).eval()
    sc = []
    for d in range(len(X)):
        lg, nl = e2e(torch.from_numpy(X[d:d+1]).to(dev))
        sc.append(ari(Y[d], decode(torch.sigmoid(lg[0]).cpu().numpy(), torch.sigmoid(nl[0]).cpu().numpy() > 0.5)))
    res["End-to-end transformer"] = np.array(sc)
ks = [len(set(Y[d][Y[d] >= 0].tolist())) for d in range(len(X))]
res["LWCA 2018 (given true K)"] = np.array([ari(Y[d], cut_k(lwca(E[d]), ks[d])) for d in range(len(X))])
ref = res["Router v2"]
L = [f"# Router on never-practiced mixed scenes ({len(X)} datasets, 200 points)", "",
     "Stretched touching blobs + interlocking spirals + a uniform square. Router v2 minus each method, bootstrap 95% CI.", "",
     "| Method | Mean ARI | Router v2 minus this [95% CI] |", "|---|---:|---:|"]
for k, v in res.items():
    d = None if k == "Router v2" else boot_ci(ref - v)
    L.append(f"| {k}{' (' + best_name + ')' if k == 'Best fixed algorithm overall' else ''} | {v.mean():.3f} | " + ("(reference)" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]") + " |")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
open(os.path.join(HERE, "results", "router_unseen.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

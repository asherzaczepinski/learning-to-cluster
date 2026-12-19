"""Exploration: score a checkpoint on dev (score = mean of 2-D and higher-D mean ARI) and gmix, plus a small
one-cluster check (fresh synthetic single clusters: share called one).

    OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python quick_eval.py <ckpt> [<ckpt> ...]
"""

import json
import os
import sys

import torch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final"))
sys.path.insert(0, os.path.join(ROOT, "proto"))
from run import DMAX, Ours, ari, load, true_k  # noqa: E402
from model import decode  # noqa: E402


class Eval(Ours):
    @torch.no_grad()
    def views(self, x, tta=8):
        n, D = x.shape
        r = np.random.default_rng(1234)
        out = []
        for t in range(tta):
            xr = x if t == 0 else x @ np.linalg.qr(r.normal(size=(D, D)))[0]
            xp = np.zeros((n, DMAX), np.float32)
            xp[:, :D] = (xr - xr.mean(0)) / (xr.std() + 1e-9)
            xt = torch.from_numpy(xp[None]).to(self.dev)
            f = torch.ones(xt.shape[:2], device=self.dev)
            h = self.m.encode(xt, f)
            u = torch.nn.functional.normalize(self.m.pair(h), dim=-1)
            P = torch.sigmoid(self.m.temp.exp() * (u @ u.transpose(1, 2)) + self.m.bias)[0].float().cpu().numpy()
            nz = torch.sigmoid(self.m.noise(h).squeeze(-1))[0].float().cpu().numpy()
            S = torch.softmax(self.m.slots(h)[0].float(), -1).cpu().numpy() if hasattr(self.m, "slots") else None
            out.append((P, nz, S))
        return out


def methods(o, x, k):
    v = o.views(x)
    P = np.mean([a for a, _, _ in v], 0)
    nz = np.mean([b for _, b, _ in v], 0)
    res = {"pair TTA auto": decode(P, nz > 0.5), "pair 1-view auto": decode(v[0][0], v[0][1] > 0.5)}
    if v[0][2] is not None:
        from slots import slot_labels

        res["SLOTS direct, 1 view"] = slot_labels(torch.from_numpy(v[0][2]), v[0][1])
        res["SLOTS direct, 1 view, no noise"] = slot_labels(torch.from_numpy(v[0][2]))
        C = np.mean([S @ S.T for _, _, S in v], 0)  # co-assignment probability averaged over views
        res["slots co-assign TTA + merge"] = decode(C, nz > 0.5)
    return res


def single(r, D, N=300):
    kind = r.integers(4)
    if kind == 0:
        x = r.normal(size=(N, D)) @ (np.eye(D) + 0.6 * r.normal(size=(D, D)))
    elif kind == 1:
        v = r.normal(size=(N, D))
        x = v / np.linalg.norm(v, axis=1, keepdims=True) * r.random((N, 1)) ** (1 / D)
    elif kind == 2:
        x = r.standard_t(3, size=(N, D))
    else:
        t = r.uniform(-1.2, 1.2, N)
        z = np.c_[t, 0.6 * t**2 + r.normal(0, 0.18, N)]
        Q = np.linalg.qr(r.normal(size=(D, D)))[0][:, :2] if D > 2 else np.eye(2)
        x = z @ Q.T + (r.normal(0, 0.05, (N, D)) if D > 2 else 0)
    return (x - x.mean(0)) / x.std()


def main():
    allres = {}
    for ck in sys.argv[1:]:
        o = Eval(ck, 8)
        res = {}
        for g in os.environ.get("GROUPS", "dev,gmix").split(","):
            rows = {}
            for m, subs in load(g):
                rec = {}
                for x, y in subs:
                    for k, lab in methods(o, x, true_k(y)).items():
                        rec.setdefault(k, []).append(ari(y, lab))
                rows[m["name"]] = {k: float(np.mean(v)) for k, v in rec.items()}
            names = sorted(rows)
            for k in rows[names[0]]:
                if g == "dev":
                    a = np.mean([rows[n][k] for n in names if n.endswith("(2-D)")])
                    b = np.mean([rows[n][k] for n in names if not n.endswith("(2-D)")])
                    res.setdefault(k, {}).update({"dev": (a + b) / 2, "2-D": a, "hi-D": b})
                else:
                    res.setdefault(k, {})[g] = float(np.mean([rows[n][k] for n in names]))
        r = np.random.default_rng(777)
        ones = [single(r, D) for D in (2, 3, 5, 10, 16) for _ in range(8)]
        for x in ones:
            for k, lab in methods(o, x, 1).items():
                lab = np.asarray(lab)
                res[k].setdefault("_ones", []).append(len(set(lab[lab >= 0].tolist())) <= 1)
        for k in res:
            res[k]["one-cluster"] = float(np.mean(res[k].pop("_ones")))
        allres[ck] = res
        print(f"\n{ck}\n{'method':<34}{'dev':>7}{'2-D':>7}{'hi-D':>7}{'gmix':>7}{'tab':>7}{'single':>8}")
        for k, v in res.items():
            print(f"{k:<34}{v.get('dev', np.nan):7.3f}{v.get('2-D', np.nan):7.3f}{v.get('hi-D', np.nan):7.3f}{v.get('gmix', np.nan):7.3f}{v.get('tab', np.nan):7.3f}{v['one-cluster']:8.0%}", flush=True)
    p = os.path.join(HERE, "quick_eval.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(allres)
    json.dump(old, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()

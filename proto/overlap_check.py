"""Check of the overlap fine-tune (train_overlap.py), the model alone (no blur, no picker).

Sets (none used to train): (a) the real datasets of tests 4-6 with at most 20 groups (spent test data: they are
used here as development data and will not be used for any claim again; test 7, if any, uses new data); (b) 20 of
test 6's synthetic shape sets (spent too); (c) the dev datasets. One 800-point sample per set, ARI on all points
after a 1-NN spread, number of groups found. GMM + BIC on the same samples.

Gate, fixed before the run: the best checkpoint (by mean of real + shapes) passes if on the real sets it is within
0.03 of GMM + BIC and on the shape sets it drops at most 0.03 below the old model.

    MODELS="ckpt_vbig_control_q2.pt ckpt_overlap_q1.pt ..." python overlap_check.py
"""

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NPTS", "800")
import blur_picker as bp  # noqa: E402
from hybrid import ari, gmm_fit, spread  # noqa: E402


class ExpertsRunner:
    """Same interface as blur_picker.S1 for the two-experts model; gmm_only -> its GMM block alone (BIC-weighted)."""

    def __init__(self, ck, gmm_only):
        from experts_model import load_experts

        self.m, self.gmm_only = load_experts(os.path.join(HERE, ck), bp.DEV), gmm_only

    def __call__(self, zs):
        import torch

        from hd import DMAX
        from model import decode

        out = []
        for z in zs:
            x = np.zeros((1, len(z), DMAX), np.float32)
            x[0, :, :z.shape[1]] = (z - z.mean(0)) / (z.std() + 1e-9)
            t = torch.from_numpy(x).to(bp.DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg, nl, Pg, _ = self.m(t, torch.ones(t.shape[:2], device=bp.DEV), parts=True)
            P = (Pg if self.gmm_only else torch.sigmoid(lg.float()))[0].float().cpu().numpy()
            noise = np.zeros(len(z), bool) if self.gmm_only else torch.sigmoid(nl[0].float()).cpu().numpy() > 0.5
            lab = decode(P, noise)
            out.append((lab, len(set(lab[lab >= 0].tolist())) or 1, None, None))
        return out


def sets():
    out = []
    for f in ("final4", "final5", "final6"):
        man = json.load(open(os.path.join(HERE, "..", f, "data", "manifest.json")))
        for m in man:
            p = os.path.join(HERE, "..", f, "data", m["name"] + ".npz")
            if not os.path.exists(p):
                continue
            syn = m["kind"].startswith("synth")
            if syn and (f != "final6" or int(m["name"][5:]) >= 6020):
                continue
            z = np.load(p)
            y = z["y"]
            if not syn and len(set(y.tolist())) > 20:
                continue
            out.append(("shapes" if syn else "real", m["name"], z["X"].astype(float), y))
    from eval_grid import full_sets

    for name, x, y, _ in full_sets():
        out.append(("dev", name, x.astype(float), y))
    return out


def main():
    data = sets()
    samples = []
    for g, name, x, y in data:
        pm = np.random.default_rng([0, len(x)]).permutation(len(x))
        samples.append(x[pm[:800]])
    with Pool(20) as pool:
        gm = pool.map(gmm_fit, samples, chunksize=1)
    res = {"GMM + BIC": {}}
    for (g, name, x, y), xs, (lg, _) in zip(data, samples, gm):
        res["GMM + BIC"][name] = (g, ari(y, spread(x, xs, lg)), len(set(lg.tolist())))
    for ck in os.environ["MODELS"].split():
        if not os.path.exists(os.path.join(HERE, ck)):
            continue
        import torch

        if torch.load(os.path.join(HERE, ck), map_location="cpu").get("experts"):   # two-experts model
            runs = {ck: ExpertsRunner(ck, False)}
            if not any(m.startswith("GMM block") for m in res):
                runs[f"GMM block alone ({ck})"] = ExpertsRunner(ck, True)
        else:
            bp.CKPT = ck
            runs = {ck: bp.S1()}
        for label, s1 in runs.items():
            res[label] = {}
            for (g, name, x, y), xs in zip(data, samples):
                lab, k, _, _ = s1([xs])[0]
                res[label][name] = (g, ari(y, spread(x, xs, lab)), k)
        del runs
    L = ["# Overlap fine-tune check (model alone; one sample of 800; ARI on all points)", "",
         "| Model | real (spent tests 4-6, <=20 groups) | shapes (spent test 6) | dev | median groups found / true, real |", "|---|---:|---:|---:|---:|"]
    truek = {name: len(set(y[y >= 0].tolist())) for g, name, x, y in data}
    summ = {}
    for m, r in res.items():
        s = {g: float(np.mean([v[1] for v in r.values() if v[0] == g])) for g in ("real", "shapes", "dev")}
        ratio = float(np.median([v[2] / truek[n] for n, v in r.items() if v[0] == "real"]))
        summ[m] = s
        L.append(f"| {m} | {s['real']:.3f} | {s['shapes']:.3f} | {s['dev']:.3f} | {ratio:.2f} |")
    news = [m for m in res if m not in ("GMM + BIC", "ckpt_vbig_control_q2.pt") and not m.startswith("GMM block")]
    if news and "ckpt_vbig_control_q2.pt" in summ:
        best = max(news, key=lambda m: summ[m]["real"] + summ[m]["shapes"])
        ok = summ[best]["real"] >= summ["GMM + BIC"]["real"] - 0.03 and summ[best]["shapes"] >= summ["ckpt_vbig_control_q2.pt"]["shapes"] - 0.03
        L += ["", f"Best new checkpoint: {best}. Gate (real within 0.03 of GMM, shapes at most 0.03 below the old model): **{'PASS' if ok else 'FAIL'}**"]
    L += ["", "## Real sets", "", "| Dataset | true groups | " + " | ".join(res) + " |", "|---|---:|" + "---:|" * len(res)]
    for g, name, x, y in data:
        if g == "real":
            L.append(f"| {name} | {truek[name]} | " + " | ".join(f"{res[m][name][1]:.3f} ({res[m][name][2]})" for m in res) + " |")
    open(os.path.join(HERE, "results", "overlap_check.md"), "w").write("\n".join(L) + "\n")
    json.dump({m: {n: list(v) for n, v in r.items()} for m, r in res.items()}, open(os.path.join(HERE, "results", "overlap_check.json"), "w"))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

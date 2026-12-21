"""Diagnosis (Dec 20): does our model collapse to one or two groups on real embeddings where it scores ~0?

On real datasets from tests 4-6 (already used, so looking is fine), one 800-point sample each:
  main model (extra-trained big model, no blur): number of groups, share of the largest group, share called noise,
  mean pair probability; the full test-4 method (blur + method picker): its choice and number of groups;
  GMM + BIC: number of groups; the true number of groups. ARI of each on the sample.

    python collapse_check.py
"""

import os
import sys
import warnings

os.environ.setdefault("CKPT", "ckpt_vbig_control_q2.pt")
os.environ.setdefault("NPTS", "800")
os.environ.setdefault("TAG", "_big4h800")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SETS = [("final6", "yahoo"), ("final6", "cifar100_20"), ("final6", "imagewoof"), ("final6", "trec"), ("final6", "svhn"),
        ("final5", "newsgroups20"), ("final5", "reddit"), ("final4", "agnews"), ("final4", "bbcnews"), ("final4", "cifar10")]


def main():
    from multiprocessing import Pool

    from sklearn.metrics import adjusted_rand_score

    from hybrid import gmm_fit
    from hybrid2 import Ours2

    ours = Ours2()
    bp = ours.bp
    print(f"{'dataset':<14} {'true K':>6} | {'main K':>6} {'largest':>7} {'noise':>6} {'meanP':>6} {'ARI':>6} | {'picked':<18} {'K':>3} {'ARI':>6} | {'GMM K':>5} {'ARI':>6}", flush=True)
    with Pool(20) as pool:
        for folder, name in SETS:
            z = np.load(os.path.join(HERE, "..", folder, "data", name + ".npz"))
            x, y = z["X"].astype(float), z["y"]
            pm = np.random.default_rng([0, len(x)]).permutation(len(x))
            si, ri = pm[:800], pm[:1024]
            xs, ys = x[si], y[si]
            lab0, k0, st0, ent0 = ours.main([xs])[0]                      # main model, no blur
            sizes = np.bincount(lab0[lab0 >= 0]) if (lab0 >= 0).any() else np.array([0])
            (lab_p, f), = ours.run_many(pool, [(xs, x[ri])])                # full test-4 method
            b_idx, m_idx = int(f[22]), int(f[23])
            lg, _ = gmm_fit(xs)
            kt = len(set(ys.tolist()))
            print(f"{name:<14} {kt:>6} | {k0:>6} {sizes.max() / max(1, (lab0 >= 0).sum()):>7.0%} {np.mean(lab0 < 0):>6.0%} {st0[1]:>6.2f} "
                  f"{adjusted_rand_score(ys, lab0):>6.3f} | blur {bp.BLURS[b_idx]} {bp.METHODS[m_idx]:<9} {len(set(lab_p[lab_p >= 0].tolist())):>3} "
                  f"{adjusted_rand_score(ys, lab_p):>6.3f} | {len(set(lg.tolist())):>5} {adjusted_rand_score(ys, lg):>6.3f}", flush=True)


if __name__ == "__main__":
    main()

"""ML2DAC (Treder-Tschechlov et al., SIGMOD 2023; github.com/tschechlovdev/ml2dac, branch main at the commit pinned in
cloud/ml2dac.sh) on each sample, for the EXPLORATORY comparison in ml2dac_eval.py (not pre-registered).

main is the authors' modernised Python 3.11+ re-implementation (Optuna TPE instead of SMAC; the paper's code is on the
`paper` branch, Python 3.9 / scikit-learn 0.24). Settings = its README's `--preset paper` (experiments/real_world.py),
the SIGMOD '23 application settings, with the paper's meta-knowledge (src/ml2dac/data/paper_mkr.json.gz, 78 synthetic
meta-datasets, shipped with the repo):
  CVI predicted by the MKR's random forest (cvi="auto"); 50 warm starts from the single most similar meta-dataset;
  search space limited to the warm starts' algorithms; k up to min(200, n / 2); clustering on a standardised copy;
  Optuna TPE, seed 0; 100 trials.
Budget: 100 trials or SECONDS (300 s) per sample, whichever comes first (ML2DAC's own time_limit, checked between
trials; the paper allowed 2 h, the preset 15 min). A worker still running after HARD (900 s) is killed. Samples run in
parallel (one process each, one BLAS thread each). Fails soft: an error, a kill or "no valid clustering" gives ONE
group for that sample and is logged.

    python ml2dac_run.py <repo dir> <in.npz> <out.npz>
    in: s<i> -> sample; out: s<i>|lab, s<i>|used, s<i>|algo, s<i>|cvi, s<i>|info (JSON), _meta (JSON)
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")
TRIALS = int(os.environ.get("ML2DAC_TRIALS", "100"))
SECONDS = float(os.environ.get("ML2DAC_SECONDS", "300"))
HARD = float(os.environ.get("ML2DAC_HARD", str(3 * SECONDS)))
MKR_FILE = os.path.join("src", "ml2dac", "data", "paper_mkr.json.gz")
PRESET = {"cvi": "auto", "n_trials": TRIALS, "n_warmstarts": 50, "n_similar": 1, "limit_algorithms": True,
          "time_limit": SECONDS}
_MKR = None   # loaded once in the parent; forked workers inherit it


def kmax(n):
    return min(200, n // 2)   # the preset's label-free range (real_world.py also adds true k + 2: not used, needs labels)


def one(key, X, path):
    """Worker: one ML2DAC run; writes labels + info to path (never raises)."""
    t0, c0 = time.time(), time.process_time()
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
        from ml2dac import ML2DAC

        r = ML2DAC(_MKR, optimizer="optuna", seed=0, normalize=True).fit(X, max_clusters=kmax(len(X)), **PRESET)
        lab = np.asarray(r.labels, dtype=np.int64)
        tr = r.optimization.trials
        info = {"ok": True, "algo": r.best_config["algorithm"], "params": r.best_config["params"], "cvi": r.cvi,
                "cvi_probabilities": {c: float(v) for c, v in r.cvi_probabilities.items()},
                "best_score": float(r.best_score), "trials": len(tr), "valid_trials": int(sum(t.valid for t in tr)), "warmstarts": len(r.warmstarts),
                "similar": r.similar_datasets, "hit_time_limit": len(tr) < TRIALS,
                "groups": int(len(set(lab[lab >= 0].tolist()))), "noise_share": float(np.mean(lab < 0))}
    except Exception as e:  # noqa: BLE001  (includes NoValidClusteringError)
        lab = np.zeros(len(X), np.int64)
        info = {"ok": False, "algo": "FAILED", "cvi": "-", "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-3000:], "groups": 1}
    info.update(seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)
    np.savez(path, lab=lab, info=np.array(json.dumps(info, default=str)))


def versions(repo, mkr_path):
    from importlib.metadata import PackageNotFoundError, version

    v = {"python": platform.python_version()}
    for p in ("ml2dac", "scikit-learn", "numpy", "scipy", "pandas", "optuna", "hdbscan", "pymfe"):
        try:
            v[p] = version(p)
        except PackageNotFoundError:
            v[p] = None
    try:
        v["ml2dac commit"] = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                                            text=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        v["ml2dac commit"] = None
    v["MKR"] = MKR_FILE
    v["MKR sha256"] = hashlib.sha256(open(mkr_path, "rb").read()).hexdigest()
    return v


def cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 4


def main(repo, fin, fout):
    global _MKR
    from ml2dac import MetaKnowledgeRepository

    mkr_path = os.path.join(repo, MKR_FILE)
    _MKR = MetaKnowledgeRepository.load(mkr_path)
    data = dict(np.load(fin))
    names = sorted(data, key=lambda k: int(k[1:]))
    jobs = int(os.environ.get("ML2DAC_JOBS", "0")) or max(1, cpus() - 2)
    meta = {"versions": versions(repo, mkr_path), "preset": {**PRESET, "max_clusters": "min(200, n // 2)",
            "optimizer": "optuna", "seed": 0, "normalize": True}, "hard_kill_seconds": HARD, "parallel_jobs": jobs,
            "samples": len(names)}
    print(json.dumps(meta, indent=1), flush=True)
    tmp = fout + ".parts"
    os.makedirs(tmp, exist_ok=True)
    ctx = mp.get_context("fork")
    pending, running, out, t0 = list(names), {}, {}, time.time()
    while pending or running:
        while pending and len(running) < jobs:
            k = pending.pop(0)
            p = ctx.Process(target=one, args=(k, data[k], os.path.join(tmp, f"{k}.npz")))
            p.start()
            running[k] = (p, time.time())
        time.sleep(0.5)
        for k, (p, ts) in list(running.items()):
            killed = False
            if p.is_alive() and time.time() - ts > HARD:
                p.kill()
                p.join()
                killed = True
            if p.is_alive():
                continue
            p.join()
            del running[k]
            f = os.path.join(tmp, f"{k}.npz")
            if os.path.exists(f) and not killed:
                z = np.load(f)
                lab, info = z["lab"], json.loads(str(z["info"]))
            else:
                lab = np.zeros(len(data[k]), np.int64)
                why = f"killed after {HARD:.0f} s" if killed else f"worker exited with code {p.exitcode}"
                info = {"ok": False, "algo": "FAILED", "cvi": "-", "error": why, "groups": 1, "seconds": time.time() - ts}
            out[f"{k}|lab"] = lab
            out[f"{k}|used"] = np.array(len(data[k]))
            out[f"{k}|algo"] = np.array(str(info["algo"]))
            out[f"{k}|cvi"] = np.array(str(info["cvi"]))
            out[f"{k}|info"] = np.array(json.dumps(info, default=str))
            msg = (f"{info['algo']} by {info['cvi']}, {info['groups']} groups, {info.get('trials', 0)} trials"
                   if info["ok"] else f"!! FAILED (one group): {info['error']}")
            print(f"{time.time() - t0:6.0f}s {k}: {msg}, {info.get('seconds', 0):.0f} s "
                  f"[{len(out) // 5}/{len(names)}]", flush=True)
    out["_meta"] = np.array(json.dumps({**meta, "wall_seconds": time.time() - t0}, default=str))
    np.savez(fout, **out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"ML2DAC RUN DONE: {len(names)} samples, {sum(not json.loads(str(out[f'{k}|info']))['ok'] for k in names)} "
          f"failed, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])

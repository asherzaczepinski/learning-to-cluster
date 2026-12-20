"""Asher's evolving DATA (Dec 20): the puzzle generator's settings (a data genome, datagen.py) evolve so that a model
trained on them clusters REAL data better ("learning to simulate"). Fitness of a genome: fine-tune s1 on its puzzles
for MINUTES, then the dev score on dev half A (same split as evolve.py). s1's own recipe (datagen.BASE) is fine-tuned
the same way as the control. Best half survives, mutated children refill. The champion and the control then get a
longer fine-tune and are scored on dev half B, which evolution never sees.

    python evolve_data.py run            # the whole thing (orchestrates 4 trainings at a time on one GPU)
    python evolve_data.py train G OUT M  # (internal) fine-tune s1 on genome file G for M minutes -> OUT
    python evolve_data.py score CK HALF  # (internal) dev score of checkpoint CK on half A or B -> stdout JSON
"""

import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WORK = os.path.join(HERE, "results", "evolve_data")
MINUTES, POP, GENS, SLOTS, FINAL_MIN = 12, 8, 4, 4, 60


# ------------------------------------------------------------------ one fine-tune (subprocess)
def train(gpath, out, minutes):
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    from datagen import batch
    from model import loss_fn
    from train_convention import load_conv

    torch.multiprocessing.set_sharing_strategy("file_system")
    g = json.load(open(gpath))

    class Stream(IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            r = np.random.default_rng([abs(hash(gpath)) % 10**6, info.id if info else 0])
            while True:
                x, y, c = batch(12, r, g)
                yield torch.from_numpy(x), torch.from_numpy(y), torch.tensor(c)

    dev = "cuda"
    m = load_conv(os.path.join(HERE, "ckpt_conv_s1.pt"), dev).train()
    opt = torch.optim.AdamW(m.parameters(), 5e-5, weight_decay=0.01)
    dl = DataLoader(Stream(), batch_size=None, num_workers=5, persistent_workers=True, prefetch_factor=4)
    t0, step, budget = time.time(), 0, minutes * 60
    for x, y, c in dl:
        el = time.time() - t0
        if el > budget:
            break
        for gr in opt.param_groups:
            gr["lr"] = 5e-5 * min(1, step / 100) * (0.5 * (1 + math.cos(math.pi * el / budget)) * 0.9 + 0.1)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, nl = m(x, torch.full(x.shape[:2], float(c), device=dev))
        loss = loss_fn(lg.float(), nl.float(), y)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
    ck = torch.load(os.path.join(HERE, "ckpt_conv_s1.pt"), map_location="cpu")
    ck["model"] = m.state_dict()
    torch.save(ck, out)
    print(json.dumps({"steps": step}), flush=True)


# ------------------------------------------------------------------ dev score (subprocess)
def score(ck, half):
    from sklearn.neighbors import KNeighborsClassifier

    from eval_grid import full_sets
    from evolve import halves
    from model import decode
    from run import ari
    from train_convention import load_conv
    import torch

    from hd import DMAX

    sets = list(full_sets())
    A, B = halves([s[0] for s in sets])
    keep = set(A if half == "A" else B)
    m = load_conv(ck if os.path.isabs(ck) else os.path.join(HERE, ck), "cuda")
    res = {}
    for name, x, y, r in sets:
        if name not in keep:
            continue
        s = []
        for seed in range(3):
            i = np.random.default_rng([seed, len(x)]).choice(len(x), min(400, len(x)), replace=False)
            xs = x[i]
            xs = (xs - xs.mean(0)) / (xs.std() + 1e-9)
            xp = np.zeros((1, len(i), DMAX), np.float32)
            xp[0, :, :x.shape[1]] = xs
            t = torch.from_numpy(xp).to("cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg, nl = m(t, torch.ones(t.shape[:2], device="cuda"))
            lab = decode(torch.sigmoid(lg[0]).float().cpu().numpy(), torch.sigmoid(nl[0]).float().cpu().numpy() > 0.5)
            k = lab >= 0
            full = KNeighborsClassifier(1).fit(x[i][k], lab[k]).predict(x) if k.any() else np.zeros(len(x), int)
            s.append(ari(y, full))
        res[name] = float(np.mean(s))
    two = [v for n, v in res.items() if n.endswith("(2-D)")]
    hi = [v for n, v in res.items() if not n.endswith("(2-D)")]
    print(json.dumps({"dev": (np.mean(two) + np.mean(hi)) / 2, "two": float(np.mean(two)), "hi": float(np.mean(hi)), "per": res}), flush=True)


# ------------------------------------------------------------------ evolution
def mutate(g, r):
    from datagen import KINDS

    g = json.loads(json.dumps(g))
    for _ in range(int(r.integers(1, 4))):
        k = r.choice(["kind", "kind", "dim", "noise", "many", "nested"])
        if k == "kind":
            kk = KINDS[int(r.integers(len(KINDS)))]
            g["kinds"][kk] = float(np.clip(g["kinds"][kk] * np.exp(r.normal(0, 0.8)) + (0.15 if g["kinds"][kk] == 0 and r.random() < 0.6 else 0), 0, 5))
        elif k == "dim":
            d = list(g["dims"])[int(r.integers(len(g["dims"])))]
            g["dims"][d] = float(np.clip(g["dims"][d] * np.exp(r.normal(0, 0.7)), 0.05, 10))
        elif k == "noise":
            g["noise"] = float(np.clip(g["noise"] + r.normal(0, 0.05), 0, 0.3))
        elif k == "many":
            g["many_kmax"] = int(np.clip(g["many_kmax"] + r.normal(0, 15), 12, 100))
        else:
            g["nested_ratio"] = float(np.clip(g["nested_ratio"] * np.exp(r.normal(0, 0.4)), 1.5, 20))
    if sum(g["kinds"].values()) <= 0:
        g["kinds"]["mix"] = 1.0
    return g


def evaluate_many(genomes, tag, minutes, half="A"):
    """Fine-tune s1 on each genome (SLOTS at a time), then score each on the dev half. -> list of score dicts."""
    os.makedirs(WORK, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = []
    for i, g in enumerate(genomes):
        gp = os.path.join(WORK, f"{tag}_{i}.json")
        json.dump(g, open(gp, "w"))
        jobs.append((gp, os.path.join(WORK, f"{tag}_{i}.pt")))
    for k in range(0, len(jobs), SLOTS):
        procs = [subprocess.Popen([sys.executable, __file__, "train", gp, out, str(minutes)], env=env, cwd=HERE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for gp, out in jobs[k:k + SLOTS]]
        for p in procs:
            p.wait()
    scores = []
    for gp, out in jobs:
        o = subprocess.run([sys.executable, __file__, "score", out, half], env=dict(env, OMP_NUM_THREADS="4"), cwd=HERE,
                           capture_output=True, text=True)
        try:
            scores.append(json.loads(o.stdout.strip().splitlines()[-1]))
        except (IndexError, ValueError):
            print(f"   scoring failed for {out}: {o.stderr[-300:]}", flush=True)
            scores.append({"dev": -1, "two": -1, "hi": -1, "per": {}})
        if os.path.exists(out) and not tag.startswith("final"):
            os.remove(out)
    return scores


def describe(g):
    k = g["kinds"]
    t = sum(k.values())
    d = g["dims"]
    td = sum(d.values())
    return (", ".join(f"{n} {v / t:.0%}" for n, v in k.items() if v > 0) + f" | high-D share {sum(v for kk, v in d.items() if int(kk) >= 6) / td:.0%}"
            f" | noise {g['noise']:.2f} many_kmax {g['many_kmax']} nested_ratio {g['nested_ratio']:.1f}")


def run():
    from datagen import BASE

    r = np.random.default_rng(11)
    os.makedirs(WORK, exist_ok=True)
    s0 = json.loads(subprocess.run([sys.executable, __file__, "score", "ckpt_conv_s1.pt", "A"], cwd=HERE, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    print(f"s1, no fine-tune: dev A {s0['dev']:.3f} (2-D {s0['two']:.3f}, higher-D {s0['hi']:.3f})", flush=True)
    base = json.loads(json.dumps(BASE))
    popn = [base] + [mutate(base, r) for _ in range(POP - 1)]
    scores = evaluate_many(popn, "g0", MINUTES)
    ctrl = scores[0]
    print(f"control (s1's own recipe, {MINUTES} min): dev A {ctrl['dev']:.3f}", flush=True)
    hist = []
    for gen in range(GENS):
        order = np.argsort([-s["dev"] for s in scores])
        popn, scores = [popn[i] for i in order], [scores[i] for i in order]
        hist.append({"gen": gen, "best": scores[0]["dev"], "genome": popn[0], "all": [s["dev"] for s in scores]})
        everyone = " ".join("%.3f" % s["dev"] for s in scores)
        print(f"gen {gen}: best dev A {scores[0]['dev']:.3f} (2-D {scores[0]['two']:.3f}, higher-D {scores[0]['hi']:.3f}) | "
              f"all {everyone} | best data: {describe(popn[0])}", flush=True)
        if gen == GENS - 1:
            break
        keep = POP // 2                                   # the best half survives, the rest goes away
        kids = [mutate(popn[int(r.integers(keep))], r) for _ in range(POP - keep)]
        ks = evaluate_many(kids, f"g{gen + 1}", MINUTES)
        popn, scores = popn[:keep] + kids, scores[:keep] + ks
    champ = popn[0]
    print(f"champion data: {describe(champ)}\nfinal: champion and control, {FINAL_MIN} min each, scored on dev half B", flush=True)
    fin = evaluate_many([champ, base], "final", FINAL_MIN, half="B")
    L = ["# Asher's evolving DATA, version 1: DEV data", "",
         f"Data genomes (datagen.py) evolve: fitness = dev half A after a {MINUTES}-min fine-tune of s1 on that data; population",
         f"{POP}, best half survives, {GENS} generations. Control = s1's own recipe, same fine-tune. Final: {FINAL_MIN}-min fine-tunes",
         "scored on dev half B (never used by evolution).", "",
         f"- s1 without fine-tuning: dev A {s0['dev']:.3f}",
         f"- control recipe, {MINUTES} min: dev A {ctrl['dev']:.3f}",
         f"- best evolved data, {MINUTES} min: dev A {hist[-1]['best']:.3f}",
         f"- **held-out half B, {FINAL_MIN}-min fine-tunes: evolved data {fin[0]['dev']:.3f} (2-D {fin[0]['two']:.3f}, higher-D {fin[0]['hi']:.3f})"
         f" vs control data {fin[1]['dev']:.3f} (2-D {fin[1]['two']:.3f}, higher-D {fin[1]['hi']:.3f})**", "",
         f"Champion data: {describe(champ)}"]
    open(os.path.join(HERE, "results", "evolve_data.md"), "w").write("\n".join(L) + "\n")
    json.dump({"s1": s0, "control_A": ctrl, "history": hist, "champion": champ, "final_B": fin}, open(os.path.join(HERE, "results", "evolve_data.json"), "w"), indent=1)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    elif sys.argv[1] == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        run()

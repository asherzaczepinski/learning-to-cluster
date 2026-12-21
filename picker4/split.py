"""PLAN.md 1: deal the candidate FAMILIES at random (seed 9) into test 9, its reserves, and v4 practice. Nobody picks.
Within a kind, families are sorted by name, shuffled, then dealt in order: test 9, reserves, practice. A test-9 or
reserve family contributes ONE set (its first in candidates.json); its other sets are unused (never practice).

    python split.py      # candidates.json -> split.json, SPLIT.md
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 9
TEST = {"image": 14, "text": 12, "table": 6}
RESERVE = {"image": 4, "text": 3, "table": 4}


def main():
    cands = json.load(open(os.path.join(HERE, "candidates.json")))
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "test9": [], "reserves": [], "practice": [], "unused": []}
    rows = []
    for kind in ("image", "text", "table"):
        fams = {}
        for c in cands:
            if c["kind"] == kind:
                fams.setdefault(c["family"], []).append(c["name"])
        order = sorted(fams)
        order = [order[i] for i in rng.permutation(len(order))]
        nt, nr = TEST[kind], RESERVE[kind]
        for i, f in enumerate(order):
            role = "test9" if i < nt else ("reserves" if i < nt + nr else "practice")
            if role == "practice":
                out["practice"] += fams[f]
            else:
                out[role].append(fams[f][0])
                out["unused"] += fams[f][1:]
            rows.append((kind, i + 1, f, role, fams[f]))
    json.dump(out, open(os.path.join(HERE, "split.json"), "w"), indent=1)
    L = ["# v4 / test 9 split (split.py, seed 9; written before anything is downloaded)", "",
         f"Test 9: {len(out['test9'])} sets; reserves (in order, per kind): {len(out['reserves'])}; practice: "
         f"{len(out['practice'])} sets; unused (other sets of a test-9 / reserve family): {len(out['unused'])}.", "",
         "| Kind | Deal order | Family | Role | Sets |", "|---|---:|---|---|---|"]
    L += [f"| {k} | {i} | {f} | {r} | {', '.join(s)} |" for k, i, f, r, s in rows]
    open(os.path.join(HERE, "SPLIT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

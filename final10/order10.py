"""picker5/PLAN.md 3: put the test-10 candidate FAMILIES in a random order per kind (seed 10). Nobody picks.
Candidates: final10/candidates.json (new, [DOUBT] rows already left out) plus the 7 test-9 reserves no model ever ran
on. Within a kind, families are sorted by name, shuffled, then dealt in order: the first NEED go to test 10, the rest
are reserves in that order. A family contributes ONE set (its first listed); its other sets are unused.

    python order10.py      # -> order.json, ORDER.md
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SEED = 10
NEED = {"image": 16, "text": 16, "table": 8}
OLD_RESERVES = ["sorghum_weeds", "malaria_cells", "hurricane_damage", "student_question_subject", "rosetta_code_language",
                "mathqa_category", "mhealth_activity"]


def candidates():
    new = json.load(open(os.path.join(HERE, "candidates.json")))
    old = {c["name"]: c for c in json.load(open(os.path.join(ROOT, "picker4", "candidates.json")))}
    out = new + [old[n] | {"from": "test-9 reserve (never run)"} for n in OLD_RESERVES]
    names = [c["name"] for c in out]
    assert len(names) == len(set(names)), "duplicate names"
    return out


def main():
    cands = candidates()
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "need": NEED, "test10": [], "reserves": [], "unused": []}
    rows = []
    for kind in ("image", "text", "table"):
        fams = {}
        for c in cands:
            if c["kind"] == kind:
                fams.setdefault(c["family"], []).append(c["name"])
        order = sorted(fams)
        order = [order[i] for i in rng.permutation(len(order))]
        for i, f in enumerate(order):
            role = "test10" if i < NEED[kind] else "reserves"
            out[role].append(fams[f][0])
            out["unused"] += fams[f][1:]
            rows.append((kind, i + 1, f, role, fams[f]))
    json.dump(cands, open(os.path.join(HERE, "candidates_all.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(HERE, "order.json"), "w"), indent=1)
    L = ["# Test 10 order (order10.py, seed 10; written before anything is downloaded)", "",
         f"Test 10: {len(out['test10'])} sets; reserves (in order, per kind): {len(out['reserves'])}; unused (other sets of "
         f"a family): {len(out['unused'])}. Needed: {NEED}.", "",
         "| Kind | Order | Family | Role | Sets |", "|---|---:|---|---|---|"]
    L += [f"| {k} | {i} | {f} | {r} | {', '.join(s)} |" for k, i, f, r, s in rows]
    open(os.path.join(HERE, "ORDER.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

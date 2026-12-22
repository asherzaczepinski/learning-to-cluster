"""Test 8 results -> site/compare_data.js for compare.html (no models run: it reads final8/raw8.json and re-draws the
paired bootstrap of RESULTS.md with the same seed for the picture).

    .venv/bin/python site/make_compare_data.py
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F8 = os.path.join(HERE, "..", "final8")
raw = json.load(open(os.path.join(F8, "raw8.json")))
kind = {m["name"]: m["kind"].split(" ")[0] for m in json.load(open(os.path.join(F8, "data", "manifest.json")))}
tests = json.load(open(os.path.join(F8, "results_tests.json")))
OPTS = ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH"]
PRETTY = {"trashnet": "TrashNet", "fmd_materials": "Materials (FMD)", "kth_tips": "Textures (KTH-TIPS)", "scene15": "Scene-15",
          "intel_scenes": "Intel scenes", "whu_rs19": "Aerial WHU-RS19", "galaxy10_decals": "Galaxy10", "kvasir_v2": "Kvasir (endoscopy)",
          "rsscn7": "Aerial RSSCN7", "siri_whu": "Aerial SIRI-WHU", "kather2016": "Tissue (Kather)", "brain_tumor_mri": "Brain MRI",
          "deepweeds": "DeepWeeds", "fashion_master": "Fashion photos", "massive_scenario": "Voice requests (MASSIVE)",
          "mtop_domain": "Voice requests (MTOP)", "medical_abstracts": "Medical abstracts", "reuters_r8": "Reuters R8",
          "patent_cpc": "Patents (CPC)", "scotus_issue": "Supreme Court cases", "bitext_support": "Support chats",
          "code_language": "Code language", "language_id": "Language ID", "nigeria_news": "Nigerian news",
          "pavia_university": "Pavia (hyperspectral)", "urban_land_cover": "Urban land cover", "wireless_indoor": "Wi-Fi rooms",
          "hcv": "Hepatitis C", "libras": "Libras gestures"}


def row(n, v):
    opt = {o: (v["GMM + BIC"] if o == "GMM" else v[f"alone: {o}"]) for o in OPTS}
    return {"id": n, "name": PRETTY.get(n, n), "kind": "shapes" if v["group"] == "synthetic" else kind.get(n, "shapes"), "n": v["n"], "k": v["true groups"],
            "picker": v["PICKER"], "gmm": v["GMM + BIC"], "crn": v["ClustRecNet"], "tab": v["TabClustPFN"],
            "perfect": v["perfect pick"], "opt": opt, "picks": v["picks"], "best": max(opt, key=opt.get),
            "crnAlgos": v.get("ClustRecNet algos", [])}


real = [row(n, v) for n, v in raw.items() if v["group"] == "real"]
syn = [row(n, v) for n, v in raw.items() if v["group"] == "synthetic"]
d = np.array([r["picker"] - r["gmm"] for r in real])
rb = np.random.default_rng(0)   # same draws as run8.analyze for H1
boot = np.array([rb.choice(d, len(d)).mean() for _ in range(4000)])
hist, edges = np.histogram(boot, bins=48)
mean = lambda rows, k: float(np.mean([r[k] for r in rows if r[k] is not None]))  # noqa: E731
board = [{"label": lab, "key": k, "real": mean(real, k) if k in real[0] else None, "shapes": mean(syn, k) if k in syn[0] else None}
         for lab, k in (("Perfect pick (ceiling)", "perfect"), ("Your picker", "picker"), ("GMM + BIC", "gmm"),
                        ("TabClustPFN (2026)", "tab"), ("ClustRecNet (2025)", "crn"))]
for o, lab in (("SPHERE", "Sphere GMM alone"), ("GRAPH", "kNN graph alone"), ("HDBSCAN", "HDBSCAN alone"), ("SHAPES", "Shapes model alone")):
    board.append({"label": lab, "key": "opt." + o, "real": float(np.mean([r["opt"][o] for r in real])),
                  "shapes": float(np.mean([r["opt"][o] for r in syn]))})
out = {"real": real, "shapes": syn, "tests": tests, "board": board,
       "boot": {"hist": hist.tolist(), "lo": float(edges[0]), "hi": float(edges[-1]), "mean": float(d.mean()), "pos": float((boot > 0).mean()),
                "wins": int((d > 0.005).sum()), "losses": int((d < -0.005).sum()), "ties": int((abs(d) <= 0.005).sum())}}
open(os.path.join(HERE, "compare_data.js"), "w").write("window.T8 = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(len(real), "real,", len(syn), "shapes; board:", [(b["label"], round(b["real"], 3)) for b in board])

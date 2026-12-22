"""Tests 8, 9 and 10 results -> site/compare_data.js for compare.html and the home page (no models run: it reads
final8/raw8.json, final9/raw9.json and final10/raw10.json and re-draws each test's paired bootstrap with the same seed
for the picture).

    .venv/bin/python site/make_compare_data.py
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRETTY = {"trashnet": "TrashNet", "fmd_materials": "Materials (FMD)", "kth_tips": "Textures (KTH-TIPS)", "scene15": "Scene-15",
          "intel_scenes": "Intel scenes", "whu_rs19": "Aerial WHU-RS19", "galaxy10_decals": "Galaxy10", "kvasir_v2": "Kvasir (endoscopy)",
          "rsscn7": "Aerial RSSCN7", "siri_whu": "Aerial SIRI-WHU", "kather2016": "Tissue (Kather)", "brain_tumor_mri": "Brain MRI",
          "deepweeds": "DeepWeeds", "fashion_master": "Fashion photos", "massive_scenario": "Voice requests (MASSIVE)",
          "mtop_domain": "Voice requests (MTOP)", "medical_abstracts": "Medical abstracts", "reuters_r8": "Reuters R8",
          "patent_cpc": "Patents (CPC)", "scotus_issue": "Supreme Court cases", "bitext_support": "Support chats",
          "code_language": "Code language", "language_id": "Language ID", "nigeria_news": "Nigerian news",
          "pavia_university": "Pavia (hyperspectral)", "urban_land_cover": "Urban land cover", "wireless_indoor": "Wi-Fi rooms",
          "hcv": "Hepatitis C", "libras": "Libras gestures",
          "pamap2_activity": "Activity sensors (PAMAP2)", "person_localization": "Person location tags", "uji_indoor_building": "Wi-Fi buildings (UJI)",
          "gas_home_activity": "Home gas sensors", "arem_activity": "Radio activity (AReM)", "mocap_hand_postures": "Hand postures (mocap)",
          "humaid_category": "Disaster tweets", "competition_math_type": "Competition maths", "atis_intent": "Flight requests (ATIS)",
          "medquad_question_type": "Medical questions", "biorxiv_subject": "bioRxiv subjects", "wine_variety": "Wine varieties",
          "guardian_section": "Guardian sections", "nsf_directorate": "NSF grants", "clothing_review_department": "Clothing reviews",
          "play_store_genre": "Play Store apps", "djinni_job_category": "Job ads (Djinni)", "news_aggregator_uci": "News headlines",
          "ccmt_crop_pest": "Crop pests (CCMT)", "fruitnet": "FruitNet", "rice_leaf_disease": "Rice leaf disease", "nasc_tg2": "Space-station scenes",
          "sat6": "Land cover (SAT-6)", "cretan_pollen": "Cretan pollen", "large_scale_fish": "Fish species", "rvl_cdip": "Document scans (RVL-CDIP)",
          "alzheimer_mri": "Alzheimer MRI", "smallnorb": "Toy objects (NORB)", "airbus_wind_turbines": "Wind turbines (Airbus)",
          "human_action_images": "Human actions", "mh_weed16": "Weeds (MH-16)", "cnmc_leukemia": "Leukemia cells (C-NMC)",
          "hipparcos_spectral_class": "Star spectra (Hipparcos)", "mhealth_activity": "Activity sensors (mHealth)",
          "harth_activity": "Activity sensors (HARTH)", "tiselac_landcover": "Land cover (TiSeLaC)", "selfback_activity": "Activity sensors (SelfBACK)",
          "botswana_hyperspectral": "Botswana (hyperspectral)", "fermi_4fgl_class": "Gamma-ray sources (Fermi)", "hyrank_dioni": "Dioni (hyperspectral)",
          "osha_event_type": "Workplace accidents (OSHA)", "nhtsa_component": "Car complaints (NHTSA)", "youtube_category": "YouTube videos",
          "xglue_news_category": "News (XGLUE)", "no_robots_category": "Chat prompts (No Robots)", "cve_cwe_type": "Security flaws (CVE)",
          "opentrivia_category": "Trivia questions", "yc_industry": "Startups (YC)", "recipe_dish_type": "Recipes", "student_question_subject": "Student questions",
          "icd10_chapter": "Diagnoses (ICD-10)", "sib200_topic": "Sentences (SIB-200)", "osdg_sdg": "UN goals (OSDG)", "shopify_category": "Shop products",
          "acm_ccs": "CS papers (ACM)", "resume_category": "Resumes", "ccsn_clouds": "Clouds (CCSN)", "pavement_surfaces": "Pavement surfaces",
          "domars16k_landforms": "Mars landforms", "damage_social": "Damage photos", "recycling_ddg": "Recycling items", "nffa_sem": "Microscope images (SEM)",
          "phytoplankton": "Phytoplankton", "bd_herbal_plants": "Herbal plants", "water_hyacinth": "Water hyacinth", "ign_france_aerial": "Aerial France (IGN)",
          "mineral_species": "Minerals", "defungi": "Fungi (DeFungi)", "malaysian_fish": "Fish (Malaysia)", "hurricane_damage": "Hurricane damage",
          "sorghum_weeds": "Sorghum weeds", "jute_pest": "Jute pests"}
LABEL = {"SPHERE": "Sphere GMM", "GRAPH": "kNN graph", "HDBSCAN": "HDBSCAN", "SHAPES": "Shapes model", "KMEANS": "k-means",
         "WARD": "Ward", "SPECTRAL": "Spectral", "LEIDEN": "Leiden", "UMAP-HDBSCAN": "UMAP + HDBSCAN", "UMAP-GMM": "UMAP + GMM"}
# other pickers scored on the same samples (row key -> raw key); raw keys that are not methods ("AMI", "index picks",
# "CPU seconds ...", "pick v5", "picks v4") are never read
OTHERS = {"v4": "PICKER v4", "sil": "pick by silhouette", "ch": "pick by Calinski-Harabasz", "db": "pick by Davies-Bouldin",
          "stab": "pick by stability", "agree": "pick by agreement"}


def build(folder, raw_name, picker_key, opts, extra_board):
    F = os.path.join(HERE, "..", folder)
    raw = json.load(open(os.path.join(F, raw_name)))
    kind = {m["name"]: m["kind"].split(" ")[0] for m in json.load(open(os.path.join(F, "data", "manifest.json")))}
    tests = json.load(open(os.path.join(F, "results_tests.json")))

    def row(n, v):
        opt = {o: (v["GMM + BIC"] if o == "GMM" else v[f"alone: {o}"]) for o in opts}
        return {"id": n, "name": PRETTY.get(n, n), "kind": "shapes" if v["group"] == "synthetic" else kind.get(n, "shapes"),
                "n": v["n"], "k": v["true groups"], "picker": v[picker_key], "gmm": v["GMM + BIC"], "crn": v["ClustRecNet"],
                "tab": v.get("TabClustPFN"), "v2": v.get("PICKER v2"), "perfect": v["perfect pick"], "opt": opt,
                "picks": v["picks"] if "picks" in v else [v["pick v5"]],   # v5 makes one pick per dataset
                "best": max(opt, key=opt.get), **{k: v[rk] for k, rk in OTHERS.items() if rk in v and rk != picker_key}}

    real = [row(n, v) for n, v in raw.items() if v["group"] == "real"]
    syn = [row(n, v) for n, v in raw.items() if v["group"] == "synthetic"]
    d = np.array([r["picker"] - r["gmm"] for r in real])
    rb = np.random.default_rng(0)   # same draws as the test's analyze() for H1
    boot = np.array([rb.choice(d, len(d)).mean() for _ in range(4000)])
    hist, edges = np.histogram(boot, bins=48)
    mean = lambda rows, k: float(np.mean([r[k] for r in rows if r[k] is not None]))  # noqa: E731
    pairs = [("Perfect pick (ceiling)", "perfect"), ("Your picker", "picker"), ("GMM + BIC", "gmm")] + extra_board + \
        [("TabClustPFN (2026)", "tab"), ("ClustRecNet (2025)", "crn")]
    board = [{"label": lab, "key": k, "real": mean(real, k), "shapes": mean(syn, k)} for lab, k in pairs if all(r.get(k) is not None for r in real)]
    for o in opts[1:]:
        board.append({"label": LABEL[o] + " alone", "key": "opt." + o, "real": float(np.mean([r["opt"][o] for r in real])),
                      "shapes": float(np.mean([r["opt"][o] for r in syn]))})
    return {"real": real, "shapes": syn, "tests": tests, "board": board, "opts": opts,
            "boot": {"hist": hist.tolist(), "lo": float(edges[0]), "hi": float(edges[-1]), "mean": float(d.mean()), "pos": float((boot > 0).mean()),
                     "wins": int((d > 0.005).sum()), "losses": int((d < -0.005).sum()), "ties": int((abs(d) <= 0.005).sum())}}


T8 = build("final8", "raw8.json", "PICKER", ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH"], [])
T9 = build("final9", "raw9.json", "PICKER v4", ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH", "KMEANS", "WARD", "SPECTRAL", "LEIDEN",
                                                "UMAP-HDBSCAN", "UMAP-GMM"], [("Picker v2 (test 8's)", "v2")])
T10 = build("final10", "raw10.json", "PICKER v5", ["GMM", "SPHERE", "HDBSCAN", "SHAPES", "GRAPH", "KMEANS", "WARD", "SPECTRAL", "LEIDEN",
                                                  "UMAP-HDBSCAN", "UMAP-GMM"],
            [("Picker v4 (test 9's)", "v4"), ("Pick by agreement", "agree"), ("Pick by stability", "stab"),
             ("Pick by Calinski-Harabasz", "ch"), ("Pick by silhouette", "sil"), ("Pick by Davies-Bouldin", "db")])
open(os.path.join(HERE, "compare_data.js"), "w").write("".join(f"window.{n} = " + json.dumps(T, separators=(",", ":")) + ";\n"
                                                               for n, T in (("T8", T8), ("T9", T9), ("T10", T10))))
for n, T in (("test 8", T8), ("test 9", T9), ("test 10", T10)):
    print(n, len(T["real"]), "real,", len(T["shapes"]), "shapes; board:", [(b["label"], round(b["real"], 3)) for b in T["board"]],
          "W/L", T["boot"]["wins"], T["boot"]["losses"], "pos", T["boot"]["pos"])

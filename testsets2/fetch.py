"""Download and convert the second frozen test set (testsets2/). NO model is run, nothing is scored.

    cd testsets2
    nice -n 15 ../.venv/bin/python fetch.py --keep-all   # download raw files, write every candidate .npz
    OMP_NUM_THREADS=2 nice -n 15 ../.venv/bin/python overlap_check.py   # writes overlap.json (keep / drop)
    nice -n 15 ../.venv/bin/python fetch.py              # deletes the dropped candidates, writes manifest.json

Raw downloads are cached in raw/ (git-ignored). Output: <group>/<source>__<name>.npz with
X float32 (raw values, no scaling), y int64 (0..K-1, -1 = noise / outlier), name, source (URL), group,
feature_names, and for some real sets y_alt + alt_label (a second, coarser or finer, reference labelling).
Needs numpy, pandas, pyreadr, rdata (uv pip install --python ../.venv/bin/python pyreadr rdata).
"""

import io
import json
import os
import re
import sys
import urllib.request
import zipfile

import numpy as np

from arff import read_arff

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")

BARTON_COMMIT = "fc7aba73c873b0e017dd3a6d7113b1cb2ede118a"  # deric/clustering-benchmark master on 2026-12-18
BARTON = f"https://raw.githubusercontent.com/deric/clustering-benchmark/{BARTON_COMMIT}/src/main/resources/datasets"
BARTON_ART = """2d-10c 2d-20c-no0 2d-3c-no123 2d-4c-no4 2d-4c-no9 2d-4c 2dnormals 2sp2glob 3-spiral 3MC D31 DS-577 DS-850
R15 aggregation aml28 atom banana birch-rg1 birch-rg2 birch-rg3 blobs cassini chainlink circle cluto-t4-8k cluto-t5-8k
cluto-t7-10k cluto-t8-8k complex8 complex9 compound cuboids cure-t0-2000n-2D cure-t1-2000n-2D cure-t2-4k curves1 curves2
dartboard1 dartboard2 dense-disk-3000 dense-disk-5000 diamond9 disk-1000n disk-3000n disk-4000n disk-4500n disk-4600n
disk-5000n disk-6000n donut1 donut2 donut3 donutcurves dpb dpc ds2c2sc13 ds3c3sc6 ds4c2sc8 elliptical_10_2 elly-2d10c13s
engytime flame fourty gaussians1 golfball hepta hypercube impossible insect jain long1 long2 long3 longsquare lsun
mopsi-finland mopsi-joensuu pathbased pmf rings s-set1 s-set2 s-set3 s-set4 shapes simplex sizes1 sizes2 sizes3 sizes4
sizes5 smile1 smile2 smile3 spherical_4_3 spherical_5_2 spherical_6_2 spiral spiralsquare square1 square2 square3 square4
square5 st900 target tetra threenorm triangle1 triangle2 twenty twodiamonds wingnut xclara xor zelnik1 zelnik2 zelnik3
zelnik4 zelnik5 zelnik6""".split()
# no class attribute (unlabelled) or a single class: not usable as a labelled clustering test
BARTON_SKIP = {"birch-rg1": "no labels", "birch-rg2": "no labels", "birch-rg3": "no labels",
               "mopsi-finland": "no labels", "mopsi-joensuu": "no labels", "s-set3": "no labels",
               "s-set4": "no labels", "golfball": "one class only (K = 1)"}
# real-world folder: every file is either a copy of an excluded set or a classification table whose classes
# are not clusters; none is converted (decision recorded in overlap.json)
BARTON_REAL_SKIP = {
    "arrhythmia": "d = 262 > 64; diagnosis classes, not clusters",
    "balance-scale": "rule-generated classes on a 5^4 integer grid, not clusters",
    "cpu": "no class attribute (regression target)",
    "dermatology": "used: testsets/tabclustpfn/dermatology",
    "ecoli": "used: dev hd_uci__ecoli", "german": "credit-risk classes, not clusters; German credit in pool",
    "glass": "used: dev hd_uci__glass", "haberman": "used: testsets/tabclustpfn/haberman",
    "heart-statlog": "used: testsets/tabclustpfn/openml-53", "iono": "used: dev hd_uci__ionosphere",
    "iris": "used: testsets iris", "letter": "in training pool (OpenML 6 letter)",
    "segment": "used: dev hd_uci__statlog", "sonar": "used: dev hd_uci__sonar",
    "tae": "teaching-assistant ratings, classes not clusters",
    "thy": "used: testsets/tabclustpfn/thyroid (new-thyroid)", "vehicle": "used: testsets vehicle + pool",
    "vowel": "in training pool (OpenML vowel)", "water-treatment": "no class attribute",
    "wdbc": "used: dev hd_uci__wdbc", "wine": "used: dev hd_uci__wine", "wisc": "used: testsets wisc",
    "yeast": "used: dev hd_uci__yeast", "zoo": "used: testsets zoo"}

SIPU = "https://cs.uef.fi/sipu/datasets"
SIPU_SETS = ["dim032", "dim064", "unbalance2", "asymmetric", "overlap", "skewed"]

ELKI_SNN = "http://elki.dbs.ifi.lmu.de/datasets/snn"
ELKI_SNN_FAMILIES = ["all-relevant", "10-relevant", "cyc-relevant", "half-relevant", "all-dependent", "10-dependent"]
ELKI_SNN_DIMS = ["10d", "40d"]  # 20d is the first 20 columns of the 40d file: left out to limit near-duplicates
ELKI_GH = "https://raw.githubusercontent.com/elki-project/elki/main/data/synthetic"

UCI = "https://archive.ics.uci.edu/static/public"
RDS = "https://vincentarelbundock.github.io/Rdatasets/csv"
CRAN = "https://raw.githubusercontent.com/cran"


def get(url, dest):
    """Download url to raw/dest once (cached)."""
    path = os.path.join(RAW, dest)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (testsets2 fetch)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def codes(labels, noise=()):
    """String/number labels -> 0..K-1 (sorted unique), noise labels -> -1."""
    labels = np.asarray([str(v).strip() for v in labels])
    keep = sorted({v for v in labels if v not in noise}, key=lambda s: (len(s), s) if s.isdigit() else (0, s))
    m = {v: i for i, v in enumerate(keep)}
    return np.array([m.get(v, -1) for v in labels], np.int64)


OUT = []  # (group, fname, dict)


def emit(group, src, name, X, y, url, feature_names=None, **extra):
    X = np.asarray(X, np.float64)
    assert X.ndim == 2 and len(X) == len(y) and np.isfinite(X).all(), name
    d = dict(X=X.astype(np.float32), y=np.asarray(y, np.int64), name=f"{src}__{name}", source=url, group=group,
             feature_names=np.array(feature_names if feature_names is not None else [f"x{j}" for j in range(X.shape[1])]))
    d.update(extra)
    OUT.append((group, f"{src}__{name}", d))


def barton():
    for nm in BARTON_ART:
        url = f"{BARTON}/artificial/{nm}.arff"
        p = get(url, f"barton/artificial/{nm}.arff")
        if nm in BARTON_SKIP:
            continue
        attrs, rows = read_arff(p)
        cls = len(attrs) - 1
        assert attrs[cls][1].startswith("{"), nm
        X = np.array([[float(v) for v in r[:cls]] for r in rows])
        y = codes([r[cls] for r in rows], noise={"noise"})
        emit("barton", "barton", nm, X, y, url, [a[0] for a in attrs[:cls]])


def read_pa(path):
    lines = open(path).read().split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith("---"))
    return np.array([int(s) for s in lines[i + 1:] if s.strip()])


def sipu():
    for nm in SIPU_SETS:
        X = np.loadtxt(get(f"{SIPU}/{nm}.txt", f"sipu/{nm}.txt"), ndmin=2)
        lab = read_pa(get(f"{SIPU}/{nm}.pa", f"sipu/{nm}.pa"))
        emit("sipu", "sipu", nm, X, codes(lab), f"{SIPU}/{nm}.txt (labels {nm}.pa)")


def elki():
    import gzip
    for fam in ELKI_SNN_FAMILIES:
        for dim in ELKI_SNN_DIMS:
            url = f"{ELKI_SNN}/{fam}/{dim}.csv.gz"
            rows = [s.split() for s in gzip.open(get(url, f"elki/snn_{fam}_{dim}.csv.gz"), "rt") if s.strip()]
            X = np.array([[float(v) for v in r[:-1]] for r in rows])
            emit("elki", "elki", f"snn_{fam}_{dim}", X, codes([r[-1] for r in rows]), url)
    for sub, nm in [("Vorlesung", "mouse"), ("ABC-publication", "pov")]:
        url = f"{ELKI_GH}/{sub}/{nm}.csv"
        rows = [s.split() for s in open(get(url, f"elki/{nm}.csv")) if s.strip() and not s.startswith("#")]
        X = np.array([[float(v) for v in r[:2]] for r in rows])
        emit("elki", "elki", nm, X, codes([" ".join(r[2:]) for r in rows], noise={"Noise"}), url)


def real():
    import pandas as pd
    import pyreadr
    import rdata

    # UCI
    url = f"{UCI}/422/wireless+indoor+localization.zip"
    z = zipfile.ZipFile(get(url, "uci/wireless+indoor+localization.zip"))
    a = np.loadtxt(io.StringIO(z.read("wifi_localization.txt").decode()))
    emit("real", "uci", "wifi_localization", a[:, :7], codes(a[:, 7].astype(int)), url,
         [f"wifi{j + 1}" for j in range(7)])
    url = f"{UCI}/406/anuran+calls+mfccs.zip"
    df = pd.read_csv(zipfile.ZipFile(get(url, "uci/anuran+calls+mfccs.zip")).open("Frogs_MFCCs.csv"))
    fc = [c for c in df.columns if c.startswith("MFCCs_")]
    emit("real", "uci", "anuran_calls", df[fc].values, codes(df["Species"]), url, fc,
         y_alt=codes(df["Family"]), alt_label="Family (4); y = Species (10); Genus (8) not stored")
    url = f"{UCI}/602/dry+bean+dataset.zip"
    z = zipfile.ZipFile(get(url, "uci/dry+bean+dataset.zip"))
    p = os.path.join(RAW, "uci", "Dry_Bean_Dataset.arff")
    if not os.path.exists(p):
        open(p, "wb").write(z.read("DryBeanDataset/Dry_Bean_Dataset.arff"))
    attrs, rows = read_arff(p)
    emit("real", "uci", "dry_bean", [[float(v) for v in r[:-1]] for r in rows], codes([r[-1] for r in rows]),
         url, [x[0] for x in attrs[:-1]])

    # Rdatasets (CSV mirrors of R packages)
    url = f"{RDS}/MASS/crabs.csv"
    df = pd.read_csv(get(url, "rdatasets/MASS_crabs.csv"))
    fc = ["FL", "RW", "CL", "CW", "BD"]
    emit("real", "rdatasets", "crabs", df[fc].values, codes(df["sp"] + df["sex"]), url, fc,
         y_alt=codes(df["sp"]), alt_label="species only (2); y = species x sex (4)")
    url = f"{RDS}/heplots/Diabetes.csv"
    df = pd.read_csv(get(url, "rdatasets/heplots_Diabetes.csv"))
    fc = ["relwt", "glufast", "glutest", "instest", "sspg"]
    emit("real", "rdatasets", "diabetes_reaven_miller", df[fc].values, codes(df["group"]), url, fc)
    url = f"{RDS}/dslabs/olive.csv"
    df = pd.read_csv(get(url, "rdatasets/dslabs_olive.csv"))
    fc = ["palmitic", "palmitoleic", "stearic", "oleic", "linoleic", "linolenic", "arachidic", "eicosenoic"]
    emit("real", "rdatasets", "olive", df[fc].values, codes(df["region"]), url, fc,
         y_alt=codes(df["area"]), alt_label="area (9); y = region (3)")
    url = f"{RDS}/Stat2Data/Hawks.csv"
    df = pd.read_csv(get(url, "rdatasets/Stat2Data_Hawks.csv"))
    fc = ["Wing", "Weight", "Culmen", "Hallux", "Tail"]
    df = df.dropna(subset=fc)
    emit("real", "rdatasets", "hawks", df[fc].values, codes(df["Species"]), url, fc,
         note="rows with a missing value in the 5 features dropped (908 -> n)")

    # CRAN package data (GitHub mirror github.com/cran)
    url = f"{CRAN}/mclust/master/data/banknote.txt"
    df = pd.read_csv(get(url, "cran/mclust_banknote.txt"), sep=r"\s+")
    fc = ["Length", "Left", "Right", "Bottom", "Top", "Diagonal"]
    emit("real", "cran", "swiss_banknote", df[fc].values, codes(df["Status"]), url, fc)
    url = f"{CRAN}/mclust/master/data/cross.R"
    txt = open(get(url, "cran/mclust_cross.R")).read()
    vec = {k: np.array([float(v) for v in re.split(r"[,\s]+", body.strip()) if v])
           for k, body in re.findall(r"(\w+) = c\(([^)]*)\)", txt) if k in ("group", "X1", "X2")}
    emit("synthetic", "cran", "mclust_cross", np.c_[vec["X1"], vec["X2"]], codes(vec["group"].astype(int)), url,
         ["X1", "X2"], note="simulated (mclust), two crossing elongated Gaussian groups")
    url = f"{CRAN}/tourr/master/data/flea.rda"
    df = pyreadr.read_r(get(url, "cran/tourr_flea.rda"))["flea"]
    fc = ["tars1", "tars2", "head", "aede1", "aede2", "aede3"]
    emit("real", "cran", "flea", df[fc].values, codes(df["species"]), url, fc)
    url = f"{CRAN}/pgmm/master/data/coffee.rda"
    df = pyreadr.read_r(get(url, "cran/pgmm_coffee.rda"))["coffee"]
    fc = [c for c in df.columns if c not in ("Variety", "Country")]
    emit("real", "cran", "coffee", df[fc].values, codes(df["Variety"].astype(int)), url, fc)
    url = f"{CRAN}/FCPS/master/data/Lsun3D.rda"
    r = rdata.read_rda(get(url, "cran/FCPS_Lsun3D.rda"))["Lsun3D"]
    cls = np.asarray(r["Cls"]).astype(int)
    emit("synthetic", "cran", "fcps_lsun3d", np.asarray(r["Data"]), np.where(cls == 4, -1, cls - 1), url,
         ["X1", "X2", "X3"], note="FCPS class 4 = the 4 outliers -> -1")


def main():
    keep_all = "--keep-all" in sys.argv
    barton()
    sipu()
    elki()
    real()
    drop = set()
    ov = os.path.join(HERE, "overlap.json")
    if not keep_all:
        drop = {r["name"] for r in json.load(open(ov))["candidates"] if r["verdict"] == "drop"}
    manifest = []
    for group, fname, d in OUT:
        os.makedirs(os.path.join(HERE, group), exist_ok=True)
        path = os.path.join(HERE, group, fname + ".npz")
        if fname in drop:
            if os.path.exists(path):
                os.remove(path)
            continue
        np.savez_compressed(path, **d)
        y = d["y"]
        manifest.append(dict(name=fname, group=group, file=f"{group}/{fname}.npz", source=d["source"],
                             n=int(len(y)), d=int(d["X"].shape[1]), K=int(len(np.unique(y[y >= 0]))),
                             noise=int((y < 0).sum()),
                             **({"K_alt": int(len(np.unique(d["y_alt"]))), "alt_label": d["alt_label"]}
                                if "y_alt" in d else {}),
                             **({"note": d["note"]} if "note" in d else {})))
    if not keep_all:
        json.dump(manifest, open(os.path.join(HERE, "manifest.json"), "w"), indent=1)
    print(f"{len(OUT)} candidates, {len(drop)} dropped, {len(manifest)} written")


if __name__ == "__main__":
    main()

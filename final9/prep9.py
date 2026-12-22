"""Test 9 data (picker4/SPLIT.md, frozen before any download; rules in final9/PREREGISTRATION.md): every test-9 set
built by test 8's rules (exact duplicates removed, 20,000 cap, PCA to 16, z-score), images CLIP ViT-L/14, text
all-mpnet-base-v2, tables as is with the FIXED leak check (realpool/leak_check.check_table). New in test 9: a near-copy
check of every image / text set against the v4 practice sets (picker4/PLAN.md 6). A set that fails (unobtainable,
leak, near copy) is replaced by the next reserve of the same kind, in the frozen order. Runs on the rented GPU.

    python prep9.py
"""

import io
import json
import os
import sys
import traceback
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "picker4"))
sys.path.insert(0, os.path.join(ROOT, "realpool"))
import prep4 as Q  # noqa: E402  (v4's builders: the same filters, decoding and embedders)

P = Q.P
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
NEAR_COS, NEAR_FRAC = 0.99, 0.01
NEED = {"image": 14, "text": 12, "table": 6}
FAILED = []


def log(*a):
    print(*a, flush=True)


def near_copy(name, emb, X):
    """share of this set's points whose nearest v4 practice point (2,000-point raw samples, same embedding) has
    cosine > 0.99; more than 1% -> the set is dropped"""
    import torch

    d = os.path.join(ROOT, "picker4", "practice", emb, "raw")
    files = sorted(f for f in os.listdir(d) if f.endswith(".npy")) if os.path.isdir(d) else []
    if not files:
        raise RuntimeError(f"near-copy check impossible: no practice samples in {d}")
    A = torch.tensor(np.asarray(X, np.float32)).cuda()
    A = A / A.norm(dim=1, keepdim=True)
    best = torch.full((len(A),), -1.0, device="cuda")
    worst = ("", 0.0)
    for f in files:
        B = torch.tensor(np.load(os.path.join(d, f)).astype(np.float32)).cuda()
        B = B / B.norm(dim=1, keepdim=True)
        m = torch.cat([(A[k:k + 4096] @ B.T).max(1).values for k in range(0, len(A), 4096)])
        share = float((m > NEAR_COS).float().mean())
        worst = max(worst, (f, share), key=lambda t: t[1])
        best = torch.maximum(best, m)
    frac = float((best > NEAR_COS).float().mean())
    log(f"  near-copy check {name}: {frac:.2%} of points at cosine > {NEAR_COS} (most: {worst[0]} {worst[1]:.2%})")
    if frac > NEAR_FRAC:
        raise RuntimeError(f"{name}: near copy of practice data ({frac:.2%})")


def write9(emb, X, y, kind):
    near_copy(Q.CUR["name"], emb, X)
    P.OUT = OUT
    return P.finish(Q.CUR["name"], X, y, kind) | {"family": Q.CUR["family"]}


Q._write = write9


# ------------------------------------------------------------------ tables (loaders written before any download)
def _df_table(name, df, label, drop=()):
    return P.table(name, df, label, drop)


def _cut(df, n=200000):
    """time-step tables: at most 200,000 rows at random (seed 6) before the common rules (memory, leak-check time)"""
    return df.sample(n, random_state=6) if len(df) > n else df


def _aeon(name, slug, min_count=0):
    import pandas as pd

    z = zipfile.ZipFile(P.fetch(f"https://www.timeseriesclassification.com/aeon-toolkit/{slug}.zip", f"{slug}.zip"))
    rows, labs = [], []
    for part in ("TRAIN", "TEST"):
        member = next(n for n in z.namelist() if n.endswith(f"{slug}_{part}.ts"))
        data = False
        for line in io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                data = True
                continue
            if not data or line.startswith("@"):
                continue
            vals, lab = line.rsplit(":", 1)
            rows.append([float(v) if v not in ("?", "NaN") else np.nan for v in vals.split(",")])
            labs.append(lab.strip())
    L = max(len(r) for r in rows)
    df = pd.DataFrame([r + [np.nan] * (L - len(r)) for r in rows])
    df["label"] = labs
    if min_count:
        cnt = df["label"].value_counts()
        df = df[df["label"].map(cnt) >= min_count]
    return _df_table(name, df, "label")


def ucr_uwave_gestures():
    return _aeon("ucr_uwave_gestures", "UWaveGestureLibraryAll")


def ucr_ecg5000():
    return _aeon("ucr_ecg5000", "ECG5000", min_count=100)


def htru2_pulsars():
    import pandas as pd

    z = P.uci_zip(372, "htru2")
    df = pd.read_csv(P.zread(z, lambda n: n.lower().endswith(".csv")), header=None)
    df.columns = [f"f{i}" for i in range(df.shape[1] - 1)] + ["class"]
    return _df_table("htru2_pulsars", df, "class")


def uji_indoor_building():
    import pandas as pd

    z = P.uci_zip(310, "ujiindoorloc")
    parts = [pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist() if n.lower().endswith(("trainingdata.csv", "validationdata.csv"))]
    df = pd.concat(parts)
    waps = [c for c in df.columns if c.startswith("WAP")]
    return _df_table("uji_indoor_building", df[waps + ["BUILDINGID"]], "BUILDINGID")


def person_localization():
    """x, y, z of the tag only (the tag id and times are not measurements); activities with >= 1,000 rows"""
    import pandas as pd

    z = P.uci_zip(196, "localization+data+for+person+activity")
    df = pd.read_csv(P.zread(z, lambda n: n.lower().endswith(".txt")), header=None,
                     names=["seq", "tag", "stamp", "date", "x", "y", "z", "activity"])
    cnt = df["activity"].value_counts()
    df = df[df["activity"].map(cnt) >= 1000]
    return _df_table("person_localization", _cut(df[["x", "y", "z", "activity"]]), "activity")


def pamap2_activity():
    """Protocol recordings only; columns: time, activity, heart rate, 3 IMUs x 17; the 12 protocol activities"""
    import pandas as pd

    z = P.uci_zip(231, "pamap2+physical+activity+monitoring")
    inner = [n for n in z.namelist() if n.lower().endswith(".zip")]
    if inner:   # the UCI zip wraps the original PAMAP2_Dataset.zip
        z = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    parts = [pd.read_csv(io.BytesIO(z.read(n)), sep=r"\s+", header=None)
             for n in sorted(z.namelist()) if "Protocol" in n and n.endswith(".dat")]
    df = pd.concat(parts)
    df = df[df[1].isin([1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24])]
    df = df.drop(columns=[0]).rename(columns={1: "activity"})
    df.columns = [str(c) for c in df.columns]
    return _df_table("pamap2_activity", _cut(df), "activity")


def gas_home_activity():
    import pandas as pd

    z = P.uci_zip(362, "gas+sensors+for+home+activity+monitoring")
    dat = next(n for n in z.namelist() if n.endswith("HT_Sensor_dataset.dat"))
    meta = next(n for n in z.namelist() if n.endswith("HT_Sensor_metadata.dat"))
    df = pd.read_csv(io.BytesIO(z.read(dat)), sep=r"\s+")
    md = pd.read_csv(io.BytesIO(z.read(meta)), sep=r"\s+")
    lab = dict(zip(md.iloc[:, 0], md.iloc[:, 2]))
    df["stimulus"] = df.iloc[:, 0].map(lab)
    df = df.drop(columns=[df.columns[0], df.columns[1]])
    return _df_table("gas_home_activity", _cut(df), "stimulus")


def arem_activity():
    import pandas as pd

    z = P.uci_zip(366, "activity+recognition+system+based+on+multisensor+data+fusion+arem")
    parts = []
    for n in z.namelist():
        if n.endswith(".csv") and "/" in n:
            df = pd.read_csv(io.BytesIO(z.read(n)), comment="#", header=None, on_bad_lines="skip")
            df = df.iloc[:, 1:7]
            df["activity"] = n.split("/")[-2]
            parts.append(df)
    return _df_table("arem_activity", pd.concat(parts), "activity")


def mocap_hand_postures():
    import pandas as pd

    z = P.uci_zip(405, "motion+capture+hand+postures")
    df = pd.read_csv(P.zread(z, lambda n: n.lower().endswith(".csv")), na_values="?")
    df = df[df["Class"] != 0]   # the first row is all zeros
    return _df_table("mocap_hand_postures", df.drop(columns=["User"]), "Class")


def mhealth_activity():
    import pandas as pd

    z = P.uci_zip(319, "mhealth+dataset")
    parts = [pd.read_csv(io.BytesIO(z.read(n)), sep=r"\s+", header=None) for n in sorted(z.namelist()) if n.endswith(".log")]
    df = pd.concat(parts)
    df = df[df[23] != 0].rename(columns={23: "activity"})
    df.columns = [str(c) for c in df.columns]
    return _df_table("mhealth_activity", _cut(df), "activity")


def table_leak(name, X):
    import leak_check as lc

    hits = lc.check_table(X, os.path.join(ROOT, "realpool", "cache"))
    log(f"  leak check {name}: {len(hits)} hits" + "".join("\n    " + h for h in hits))
    if hits:
        raise RuntimeError(f"leak check: {name} matches the training pool: {hits}")


P.leak_check = table_leak


# ------------------------------------------------------------------ main: frozen order, reserves by kind
def build(c):
    if c["kind"] == "table":
        P.OUT = OUT
        return globals()[c["name"]]() | {"family": c["family"]}
    return Q.build(c, ["clipL"] if c["kind"] == "image" else ["mpnet"])[0]


def main(only_kind=None):
    split = json.load(open(os.path.join(ROOT, "picker4", "split.json")))
    cands = {c["name"]: c for c in json.load(open(os.path.join(ROOT, "picker4", "candidates.json")))}
    man_f = os.path.join(OUT, "manifest.json")
    man = json.load(open(man_f)) if os.path.exists(man_f) else []
    for kind in ("table", "text", "image"):
        if only_kind and kind != only_kind:
            continue
        queue = [n for n in split["test9"] if cands[n]["kind"] == kind] + [n for n in split["reserves"] if cands[n]["kind"] == kind]
        got = [m for m in man if m["kind"].startswith(kind)]
        tried = {m["name"] for m in man} | {f.split(":")[0] for f in FAILED}
        for name in queue:
            if len(got) >= NEED[kind]:
                break
            if name in tried:
                continue
            c = cands[name]
            Q.CUR.update(name=name, family=c["family"])
            log(f"== {name} ({kind}, family {c['family']})")
            try:
                m = build(c)
                if not 2 <= m["K"] <= 20:   # scope fixed in PREREGISTRATION.md: 2-20 groups after the filters
                    os.remove(os.path.join(OUT, name + ".npz"))
                    raise RuntimeError(f"{name}: {m['K']} groups, outside 2-20")
                man.append(m), got.append(m)
                json.dump(man, open(man_f, "w"), indent=1)
            except Exception as e:  # noqa: BLE001
                log(f"FAILED {name}: {e!r}")
                traceback.print_exc()
                FAILED.append(f"{name}: {e!r}")
                open(os.path.join(OUT, "failed.txt"), "a").write(f"{name}: {e!r}\n")
            Q.clear_caches()
        log(f"{kind}: {len(got)} of {NEED[kind]} built")
    log("DONE", len(man), "sets")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

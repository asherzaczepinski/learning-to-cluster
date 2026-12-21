"""Test 7 data (routes in DATASETS.md; helpers copied from final6/prep6.py): build every dataset into data/<name>.npz
(X float32, y int) by the frozen rules, run the training-pool leak check on every table, then write manifest.json and
FROZEN_SHA256.txt. Runs on the rented GPU box. A dataset that cannot be obtained, or that the leak check flags, is
skipped and listed in data/failed.txt (to go into DEVIATIONS.md before any model runs).

    python prep7.py [name ...]
"""

import bz2
import glob
import gzip
import hashlib
import io
import json
import os
import pickle
import re
import sys
import tarfile
import traceback
import urllib.request
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, OUT, DL = os.path.join(HERE, "raw"), os.path.join(HERE, "data"), os.path.join(HERE, "downloads")
for d in (OUT, DL):
    os.makedirs(d, exist_ok=True)
FAILED = []
MAXN = 20000


def log(*a):
    print(*a, flush=True)


def fetch(url, name=None):
    f = os.path.join(DL, name or url.split("/")[-1].split("?")[0])
    if not os.path.exists(f):
        log("  downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(f + ".part", "wb") as w:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                w.write(b)
        os.rename(f + ".part", f)
    return f


def finish(name, X, y, kind):
    """Frozen common rules: subsample to 20,000 (rng 4), PCA to 16 if more features, z-score per feature."""
    from sklearn.decomposition import PCA

    X = np.asarray(X, np.float64)
    y = np.asarray(y)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if len(X) > MAXN:
        i = np.random.default_rng(6).permutation(len(X))[:MAXN]
        X, y = X[i], y[i]
    if X.shape[1] > 16:
        X = PCA(16, random_state=0).fit_transform(X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    classes = sorted(set(y.tolist()), key=str)
    yi = np.array([classes.index(v) for v in y.tolist()], np.int64)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), X=X.astype(np.float32), y=yi)
    log(f"OK {name}: {len(X)} points, {X.shape[1]} features, {len(classes)} groups ({kind})")
    return {"name": name, "kind": kind, "n": int(len(X)), "d": int(X.shape[1]), "K": len(classes)}


def safe(name, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log(f"FAILED {name}: {e!r}")
        traceback.print_exc()
        FAILED.append(f"{name}: {e!r}")
        return None


# ------------------------------------------------------------------ kind 3: images (CLIP ViT-L/14, openai)
_CLIP = None


def clip_embed(images):
    """list of PIL images -> L2-normalised CLIP ViT-L/14 image features."""
    global _CLIP
    import open_clip
    import torch
    from PIL import Image

    if _CLIP is None:
        m, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        _CLIP = (m.cuda().eval().half(), pre)
    m, pre = _CLIP
    out = []
    with torch.no_grad():
        for k in range(0, len(images), 256):   # paths are opened one batch at a time (too many open files otherwise)
            batch = [Image.open(im).convert("RGB") if isinstance(im, str) else im.convert("RGB") for im in images[k:k + 256]]
            b = torch.stack([pre(im) for im in batch]).cuda().half()
            f = m.encode_image(b).float()
            out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(out)


def folder_dataset(name, url, fname, label_of):
    from PIL import Image

    root = os.path.join(DL, name)
    if not os.path.isdir(root) and url:
        f = fetch(url, fname)
        (zipfile.ZipFile(f) if f.endswith(".zip") else tarfile.open(f)).extractall(root)
    paths = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".ppm")))
    labs = [label_of(p) for p in paths]
    keep = [i for i, l in enumerate(labs) if l is not None]
    if len(keep) > MAXN:  # embed only what the 20,000 subset keeps (same rng, same order as finish)
        keep = [keep[i] for i in sorted(np.random.default_rng(6).permutation(len(keep))[:MAXN])]
    return finish(name, clip_embed([paths[i] for i in keep]), np.array([labs[i] for i in keep]), "image (CLIP)")



# ------------------------------------------------------------------ text (all-mpnet-base-v2)
_ST = None


def text_embed(texts):
    global _ST
    from sentence_transformers import SentenceTransformer

    if _ST is None:
        _ST = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    return _ST.encode(list(texts), batch_size=256, normalize_embeddings=True, show_progress_bar=False)




# ------------------------------------------------------------------ images (CLIP)
def kmnist():
    from PIL import Image

    X = np.load(fetch("http://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-test-imgs.npz"))["arr_0"]
    y = np.load(fetch("http://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-test-labels.npz"))["arr_0"]
    return finish("kmnist", clip_embed([Image.fromarray(a) for a in X]), y, "image (CLIP)")


def zips_by_folder(name, urls):
    """Several zip/tgz archives; label = the image's parent folder name."""
    root = os.path.join(DL, name)
    if not os.path.isdir(root):
        for u in urls:
            f = fetch(u)
            (zipfile.ZipFile(f) if f.endswith(".zip") else tarfile.open(f)).extractall(root)
    paths = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg", ".png")) and "__MACOSX" not in p)
    labs = [p.split(os.sep)[-2].lower() for p in paths]
    return paths, labs


def tf_flowers():
    paths, labs = zips_by_folder("tf_flowers", ["https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"])
    return finish("tf_flowers", clip_embed(paths), np.array(labs), "image (CLIP)")


def rock_paper_scissors():
    paths, labs = zips_by_folder("rock_paper_scissors", ["https://storage.googleapis.com/download.tensorflow.org/data/rps.zip",
                                                         "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"])
    return finish("rock_paper_scissors", clip_embed(paths), np.array(labs), "image (CLIP)")


def horses_humans():
    paths, labs = zips_by_folder("horses_humans", ["https://storage.googleapis.com/download.tensorflow.org/data/horse-or-human.zip",
                                                   "https://storage.googleapis.com/download.tensorflow.org/data/validation-horse-or-human.zip"])
    labs = [{"horses": "horse", "humans": "human"}.get(l, l) for l in labs]
    return finish("horses_humans", clip_embed(paths), np.array(labs), "image (CLIP)")


def hf_load(repo, config=None, split=None):
    """The repository as is; if its loading script is unsupported, the same repository's Parquet conversion."""
    from datasets import concatenate_datasets, load_dataset

    for rev in (None, "refs/convert/parquet"):
        try:
            d = load_dataset(repo, config, split=split, revision=rev) if config else load_dataset(repo, split=split, revision=rev)
            if split is None:
                d = concatenate_datasets([d[k] for k in d])
            log(f"  {repo}: {len(d)} rows, columns {d.column_names}" + (f" (revision {rev})" if rev else ""))
            return d
        except Exception as e:  # noqa: BLE001
            log(f"  {repo} revision {rev}: {e!r}")
    raise RuntimeError(f"{repo}: not loadable")


def sub20k(d):
    return d.select(np.sort(np.random.default_rng(6).permutation(len(d))[:MAXN])) if len(d) > MAXN else d


def beans():
    d = hf_load("AI-Lab-Makerere/beans")
    icol = [c for c in d.column_names if "image" in c.lower() and "path" not in c.lower()][0]
    return finish("beans", clip_embed(list(d[icol])), np.array(d["labels"]), "image (CLIP)")


# ------------------------------------------------------------------ text (mpnet)
def hf_text(name, repo, textcol, labcol, config=None, split=None):
    d = sub20k(hf_load(repo, config, split))
    return finish(name, text_embed(d[textcol]), np.array(d[labcol]), "text (mpnet)")


def emotion():
    return hf_text("emotion", "dair-ai/emotion", "text", "label", config="split")


def imdb():
    from datasets import concatenate_datasets

    d = concatenate_datasets([hf_load("stanfordnlp/imdb", split=s) for s in ("train", "test")])
    d = sub20k(d)
    return finish("imdb", text_embed(d["text"]), np.array(d["label"]), "text (mpnet)")


def pubmed_rct():
    d = sub20k(hf_load("armanc/pubmed-rct20k", split="test"))
    return finish("pubmed_rct", text_embed(d["text"]), np.array(d["label"]), "text (mpnet)")


def arxiv11():
    return hf_text("arxiv11", "ccdv/arxiv-classification", "text", "label", split="test")


def tweet_topic():
    d = sub20k(hf_load("cardiffnlp/tweet_topic_single"))
    return finish("tweet_topic", text_embed(d["text"]), np.array(d["label"]), "text (mpnet)")


# ------------------------------------------------------------------ tables (UCI via ucimlrepo) + leak check
RAWT = os.path.join(HERE, "raw_tables")


def leak_check(name, X):
    """realpool/leak_check.py's two tests (identical rows; matching precise columns) of this raw table against the
    training pool (realpool/cache). Any hit -> the table is dropped."""
    sys.path.insert(0, os.path.join(HERE, "..", "realpool"))
    import leak_check as lc

    b = X[:, X.std(0) > 0]
    rows = set(map(tuple, np.round(np.sort(b, axis=1), 2)))
    cols = [lc.precise(b[:, j]) for j in range(b.shape[1])]
    hits = []
    pool = os.path.join(HERE, "..", "realpool", "cache")
    for f in sorted(os.listdir(pool)):
        if not f.endswith(".npz"):
            continue
        d = np.load(os.path.join(pool, f), allow_pickle=True)
        P = d["X"].astype(float)
        pc = [c for c in (lc.precise(P[:, j]) for j in range(P.shape[1])) if len(c) >= 20]
        why = None
        if P.shape[1] == b.shape[1] and np.mean([tuple(r) in rows for r in np.round(np.sort(P[:300], axis=1), 2)]) > 0.2:
            why = "identical rows"
        elif pc:
            m = sum(any(len(c & bc) >= 0.9 * len(c) for bc in cols) for c in pc)
            if m >= 1 and m >= 0.5 * len(pc):
                why = f"{m}/{len(pc)} matching columns"
        if why:
            hits.append(f"{f} ({d['name']}): {why}")
    log(f"  leak check {name}: {len(hits)} hits" + ("".join("\n    " + h for h in hits)))
    if hits:
        raise RuntimeError(f"leak check: {name} matches the training pool: {hits}")


def uci_table(name, uid, label=None, drop=(), df=None):
    import pandas as pd

    if df is None:
        from ucimlrepo import fetch_ucirepo

        r = fetch_ucirepo(id=uid)
        df = pd.concat([r.data.features, r.data.targets], axis=1) if r.data.targets is not None else r.data.features.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lab = label or df.columns[-1]
    y = df[lab].astype(str).str.strip().values
    feats = df.drop(columns=[lab, *drop], errors="ignore").apply(pd.to_numeric, errors="coerce")
    feats = feats.loc[:, feats.notna().mean() > 0.5]
    feats = feats.fillna(feats.median())
    ok = pd.Series(y).str.len().gt(0).values & (y != "nan")
    X = feats.values.astype(np.float64)[ok]
    y = y[ok]
    log(f"  {name}: {X.shape}, label column {lab!r}, groups {sorted(set(y.tolist()))[:20]}")
    leak_check(name, X)
    os.makedirs(RAWT, exist_ok=True)
    np.savez_compressed(os.path.join(RAWT, name + ".npz"), X=X, y=y)
    return finish(name, X, y, "table")


def land_mines():
    return uci_table("land_mines", 763)


def room_occupancy():
    return uci_table("room_occupancy", 864, label="Room_Occupancy_Count", drop=("Date", "Time"))


def turkish_music():
    """ucimlrepo refuses id 862 ("not available for import"): the same UCI record's static zip."""
    import pandas as pd

    z = zipfile.ZipFile(fetch("https://archive.ics.uci.edu/static/public/862/turkish+music+emotion.zip", "turkish_music.zip"))
    df = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if n.lower().endswith(".csv")][0])))
    return uci_table("turkish_music", 862, label="Class", df=df)


def forest_fires_dz():
    return uci_table("forest_fires_dz", 547, label="Classes", drop=("day", "month", "year", "region"))


def rt_iot():
    return uci_table("rt_iot", 942, label="Attack_type")


def synthetic():
    sys.path.insert(0, os.path.join(HERE, "..", "proto"))
    from convention import sample

    out = []
    for seed in range(7000, 7040):
        r = np.random.default_rng(seed)
        D = int(r.choice([2, 2, 2, 3, 4, 8]))
        x, y = sample(2000, r, D, 1)
        out.append(finish(f"synth{seed}", x[:, :D], y, "synthetic shapes"))
    return out


def main():
    jobs = [("kmnist", kmnist), ("tf_flowers", tf_flowers), ("rock_paper_scissors", rock_paper_scissors),
            ("horses_humans", horses_humans), ("beans", beans), ("emotion", emotion), ("imdb", imdb),
            ("pubmed_rct", pubmed_rct), ("arxiv11", arxiv11), ("tweet_topic", tweet_topic), ("land_mines", land_mines),
            ("room_occupancy", room_occupancy), ("turkish_music", turkish_music), ("forest_fires_dz", forest_fires_dz),
            ("rt_iot", rt_iot), ("synthetic", synthetic)]
    only = sys.argv[1:]
    manifest = []
    for name, fn in jobs:
        if only and name not in only:
            continue
        m = safe(name, fn)
        if isinstance(m, list):
            manifest.extend(m)
        elif m:
            manifest.append(m)
    mpath = os.path.join(OUT, "manifest.json")
    if only and os.path.exists(mpath):
        manifest = [m for m in json.load(open(mpath)) if m["name"] not in {x["name"] for x in manifest}] + manifest
    json.dump(manifest, open(mpath, "w"), indent=1)
    open(os.path.join(OUT, "failed.txt" if not only else "failed_rerun.txt"), "w").write("\n".join(FAILED) + "\n")
    with open(os.path.join(HERE, "FROZEN_SHA256.txt"), "w") as w:
        for f in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
            w.write(f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()}  data/{os.path.basename(f)}\n")
    log(f"\n{len(manifest)} datasets built, {len(FAILED)} failed:\n" + "\n".join(FAILED))


if __name__ == "__main__":
    main()

"""Test 5 data (copied from final4/prep.py, routes changed): build every dataset of final5/DATASETS.md into data/<name>.npz (X float32, y int) by the frozen
rules, then write manifest.json and FROZEN_SHA256.txt. Runs on the rented GPU box after prep_r.R.
A dataset that cannot be obtained or processed is skipped and listed in data/failed.txt (to go into DEVIATIONS.md
before any model runs).

    python prep.py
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
        i = np.random.default_rng(5).permutation(len(X))[:MAXN]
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


# ------------------------------------------------------------------ kind 1 + 2 (from prep_r.R)
def cyto(name):
    import pandas as pd

    df = pd.read_csv(os.path.join(RAW, name + ".csv.gz"))
    lab = df.pop("label").astype(str)
    gated = (lab != "unassigned").values
    secondary = finish(name + "_allcells", df.values, lab.values, "cytometry (secondary: unassigned kept)")
    m = finish(name, df.values[gated], lab.values[gated], "cytometry")
    m["secondary"] = secondary
    return m


def scrna(name):
    import pandas as pd
    import scipy.io
    from sklearn.decomposition import PCA

    C = scipy.io.mmread(os.path.join(RAW, name + "_counts.mtx")).tocsc().astype(np.float64)   # genes x cells
    lab = pd.read_csv(os.path.join(RAW, name + "_labels.csv"))["label"].astype(str).values
    tot = np.asarray(C.sum(0)).ravel()
    keep = tot > 0
    C, lab, tot = C[:, keep], lab[keep], tot[keep]
    L = C.multiply(1e4 / tot[None, :]).tocsr()
    L.data = np.log1p(L.data)
    mean = np.asarray(L.mean(1)).ravel()
    sq = np.asarray(L.multiply(L).mean(1)).ravel()
    hv = np.argsort(-(sq - mean ** 2))[:2000]
    X = L[hv].T.toarray()
    X = PCA(16, random_state=0).fit_transform(X - X.mean(0))
    return finish(name, X, lab, "scRNA-seq")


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


def from_folders(root, exts=(".jpg", ".jpeg", ".png", ".tif", ".JPEG")):
    from PIL import Image

    paths = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if p.endswith(exts))
    return paths, Image


def cifar10():
    from PIL import Image

    tf = tarfile.open(fetch("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"))
    d = pickle.load(tf.extractfile("cifar-10-batches-py/test_batch"), encoding="bytes")
    imgs = [Image.fromarray(a.reshape(3, 32, 32).transpose(1, 2, 0)) for a in d[b"data"]]
    return finish("cifar10", clip_embed(imgs), np.array(d[b"labels"]), "image (CLIP)")


def stl10():
    from PIL import Image

    tf = tarfile.open(fetch("http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"))
    xs, ys = [], []
    for part in ("train", "test"):
        X = np.frombuffer(tf.extractfile(f"stl10_binary/{part}_X.bin").read(), np.uint8).reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)
        Y = np.frombuffer(tf.extractfile(f"stl10_binary/{part}_y.bin").read(), np.uint8)
        xs += [Image.fromarray(a) for a in X]
        ys.append(Y)
    return finish("stl10", clip_embed(xs), np.concatenate(ys), "image (CLIP)")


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
        keep = [keep[i] for i in sorted(np.random.default_rng(5).permutation(len(keep))[:MAXN])]
    return finish(name, clip_embed([paths[i] for i in keep]), np.array([labs[i] for i in keep]), "image (CLIP)")


def imagenette():
    return folder_dataset("imagenette", "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz", "imagenette2.tgz",
                          lambda p: p.split(os.sep)[-2] if re.match(r"n\d{8}", p.split(os.sep)[-2]) else None)


def eurosat():
    """Frozen route: zenodo record 7711810. If zenodo refuses (403 on Dec 20), the same EuroSAT RGB images from a
    Hugging Face mirror (recorded in DEVIATIONS.md before any model run)."""
    for url in ("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1", "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
                "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content"):
        try:
            return folder_dataset("eurosat", url, "EuroSAT_RGB.zip", lambda p: p.split(os.sep)[-2])
        except Exception as e:  # noqa: BLE001
            log(f"  eurosat via {url}: {e!r}")
    from datasets import concatenate_datasets, load_dataset

    d = load_dataset("blanchon/EuroSAT_RGB")
    d = concatenate_datasets([d[k] for k in d])
    icol = [c for c in d.column_names if "image" in c.lower()][0]
    lcol = [c for c in d.column_names if "label" in c.lower()][0]
    keep = sorted(np.random.default_rng(5).permutation(len(d))[:MAXN]) if len(d) > MAXN else list(range(len(d)))
    sub = d.select(keep)
    log(f"  eurosat from the Hugging Face mirror blanchon/EuroSAT_RGB: {len(d)} images, columns {d.column_names}")
    return finish("eurosat", clip_embed(list(sub[icol])), np.array(sub[lcol]), "image (CLIP, HF mirror)")


def pets():
    return folder_dataset("pets", "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz", "pets_images.tar.gz",
                          lambda p: re.sub(r"_\d+$", "", os.path.splitext(os.path.basename(p))[0]).lower())


def coil20():
    return folder_dataset("coil20", "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip",
                          "coil-20-proc.zip", lambda p: re.match(r"obj(\d+)__", os.path.basename(p)).group(1)
                          if re.match(r"obj(\d+)__", os.path.basename(p)) else None)


# ------------------------------------------------------------------ kind 4: text (all-mpnet-base-v2)
_ST = None


def text_embed(texts):
    global _ST
    from sentence_transformers import SentenceTransformer

    if _ST is None:
        _ST = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    return _ST.encode(list(texts), batch_size=256, normalize_embeddings=True, show_progress_bar=False)


def hf_text(name, repo, split, textcol, labcol, subsample=False):
    from datasets import load_dataset

    d = load_dataset(repo, split=split)
    t, y = np.array(d[textcol], dtype=object), np.array(d[labcol])
    if subsample and len(t) > MAXN:
        i = np.random.default_rng(5).permutation(len(t))[:MAXN]
        t, y = t[i], y[i]
    return finish(name, text_embed(t), y, "text (mpnet)")


def short_text(name, folder):
    """SCCL short-text sets (rashadulrakib/short-text-clustering-enhancement/data/<folder>/<folder>_true_text):
    one 'label<TAB>text' line per item."""
    url = f"https://raw.githubusercontent.com/rashadulrakib/short-text-clustering-enhancement/master/data/{folder}/{folder}_true_text"
    raw = open(fetch(url, name + "_true_text"), "rb").read().decode("utf-8", "replace")
    rows = [r.split("\t") for r in raw.splitlines() if r.strip()]
    rows = [r for r in rows if len(r) >= 2 and re.fullmatch(r"-?\d+", r[0].strip())]
    y = [r[0].strip() for r in rows]
    t = [" ".join(x for x in r[1:] if x.strip()) for r in rows]
    log(f"  {name}: {len(t)} texts, {len(set(y))} labels")
    return finish(name, text_embed(t), np.array(y), "text (mpnet)")


def bbc():
    root = os.path.join(DL, "bbc")
    if not os.path.isdir(root):
        zipfile.ZipFile(fetch("http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip")).extractall(root)
    paths = sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True))
    t = [open(p, encoding="latin-1").read() for p in paths]
    return finish("bbcnews", text_embed(t), np.array([p.split(os.sep)[-2] for p in paths]), "text (mpnet)")


# ------------------------------------------------------------------ kind 5: tables
def uci_digits(name, url, stem):
    z = zipfile.ZipFile(fetch(url, name + ".zip"))
    rows = []
    for part in ("tra", "tes"):
        f = [n for n in z.namelist() if n.endswith(f"{stem}.{part}")][0]
        rows.append(np.loadtxt(io.TextIOWrapper(z.open(f)), delimiter=","))
    a = np.concatenate(rows)
    return finish(name, a[:, :-1], a[:, -1].astype(int), "table")


def usps():
    from sklearn.datasets import load_svmlight_file

    xs, ys = [], []
    for f in ("usps.bz2", "usps.t.bz2"):
        X, y = load_svmlight_file(io.BytesIO(bz2.decompress(open(fetch(f"https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/{f}"), "rb").read())), n_features=256)
        xs.append(X.toarray()), ys.append(y)
    return finish("usps", np.concatenate(xs), np.concatenate(ys).astype(int), "table")


def coil100():
    return folder_dataset("coil100", "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip", "coil-100.zip",
                          lambda p: re.match(r"obj(\d+)__", os.path.basename(p)).group(1) if re.match(r"obj(\d+)__", os.path.basename(p)) else None)


def gtsrb():
    return folder_dataset("gtsrb", "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip",
                          "GTSRB_Final_Training_Images.zip", lambda p: p.split(os.sep)[-2] if re.fullmatch(r"\d{5}", p.split(os.sep)[-2]) else None)


def caltech101():
    root = os.path.join(DL, "caltech101")
    if not os.path.isdir(root):
        z = fetch("https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1", "caltech-101.zip")
        zipfile.ZipFile(z).extractall(root)
        for t in glob.glob(os.path.join(root, "**", "101_ObjectCategories.tar.gz"), recursive=True):
            tarfile.open(t).extractall(root)
    lab = lambda p: None if "BACKGROUND_Google" in p or "101_ObjectCategories" not in p else p.split(os.sep)[-2]  # noqa: E731
    return folder_dataset("caltech101", None, None, lab)


def food101():
    return folder_dataset("food101", "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz", "food-101.tar.gz",
                          lambda p: p.split(os.sep)[-2] if (os.sep + "images" + os.sep) in p else None)


def flowers102():
    import scipy.io

    root = os.path.join(DL, "flowers102")
    if not os.path.isdir(root):
        tarfile.open(fetch("https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz")).extractall(root)
    labels = scipy.io.loadmat(fetch("https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"))["labels"].ravel()
    return folder_dataset("flowers102", None, None, lambda p: str(labels[int(re.search(r"image_(\d+)", p).group(1)) - 1]))


def newsgroups():
    from sklearn.datasets import fetch_20newsgroups

    d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=DL)
    return finish("newsgroups20", text_embed(d.data), np.array(d.target), "text (mpnet)")


def mteb_first(name, repo):
    from datasets import load_dataset

    row = load_dataset(repo, split="test")[0]
    log(f"  {name}: first subset, {len(row['sentences'])} texts, {len(set(row['labels']))} labels")
    return finish(name, text_embed(row["sentences"]), np.array(row["labels"]), "text (mpnet)")


def isolet():
    z = zipfile.ZipFile(fetch("https://archive.ics.uci.edu/static/public/54/isolet.zip", "isolet.zip"))
    rows = []
    for n in z.namelist():
        if n.endswith(".data.Z") or n.endswith(".data"):
            raw = z.read(n)
            if n.endswith(".Z"):
                import subprocess

                raw = subprocess.run(["uncompress", "-c"], input=raw, capture_output=True).stdout
            rows.append(np.loadtxt(io.StringIO(raw.decode()), delimiter=","))
    a = np.concatenate(rows)
    return finish("isolet", a[:, :-1], a[:, -1].astype(int), "table")


def rice():
    from scipy.io import arff

    z = zipfile.ZipFile(fetch("https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip", "rice.zip"))
    f = [n for n in z.namelist() if n.lower().endswith(".arff")][0]
    data, meta = arff.loadarff(io.StringIO(z.read(f).decode()))
    cols = meta.names()
    X = np.array([[row[c] for c in cols[:-1]] for row in data], float)
    y = np.array([row[cols[-1]].decode() if isinstance(row[cols[-1]], bytes) else row[cols[-1]] for row in data])
    return finish("rice", X, y, "table")


def synthetic():
    sys.path.insert(0, os.path.join(HERE, "..", "proto"))
    from convention import sample

    out = []
    for seed in range(5000, 5040):
        r = np.random.default_rng(seed)
        D = int(r.choice([2, 2, 2, 3, 4, 8]))
        x, y = sample(2000, r, D, 1)
        out.append(finish(f"synth{seed}", x[:, :D], y, "synthetic shapes"))
    return out


def main():
    jobs = [("coil100", coil100), ("gtsrb", gtsrb), ("caltech101", caltech101), ("food101", food101), ("flowers102", flowers102),
            ("newsgroups20", newsgroups), ("reddit", lambda: mteb_first("reddit", "mteb/reddit-clustering")),
            ("stackexchange", lambda: mteb_first("stackexchange", "mteb/stackexchange-clustering")),
            ("kumar2014", lambda: scrna("kumar2014")), ("isolet", isolet), ("rice", rice), ("synthetic", synthetic)]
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
    r_failed = os.path.join(RAW, "r_failed.txt")
    if os.path.exists(r_failed):
        FAILED.extend(f"(R) {l}" for l in open(r_failed).read().splitlines() if l.strip())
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

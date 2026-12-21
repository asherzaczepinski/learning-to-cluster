"""Test 8 data (routes and rules in DATASETS.md; helpers copied from final7/prep7.py): build every dataset into
data/<name>.npz (X float32, y int) by the frozen rules: exact duplicates removed, leak check on every table, a failed
dataset replaced by the next reserve of the same kind; then manifest.json and FROZEN_SHA256.txt. Runs on the rented GPU.

    python prep8.py
"""

import glob
import hashlib
import io
import json
import os
import sys
import tarfile
import traceback
import urllib.request
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, DL = os.path.join(HERE, "data"), os.path.join(HERE, "downloads")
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
        import ssl

        import certifi   # Dec 21: the box's own CA store could not verify zenodo / simula (infrastructure, not data)

        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(req, timeout=600, context=ctx) as r, open(f + ".part", "wb") as w:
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


_ST = None


def text_embed(texts):
    global _ST
    from sentence_transformers import SentenceTransformer

    if _ST is None:
        _ST = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    return _ST.encode(list(texts), batch_size=256, normalize_embeddings=True, show_progress_bar=False)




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




# ------------------------------------------------------------------ duplicates (new rule in test 8)
def dedup_keys(keys):
    """indices of the first copy of every distinct key"""
    seen, keep = set(), []
    for i, k in enumerate(keys):
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return keep


def subset_idx(n):
    return np.sort(np.random.default_rng(6).permutation(n)[:MAXN]) if n > MAXN else np.arange(n)


def col_of(d, want, fallbacks):
    """the named column, else the first usual name present (logged, so a guess is visible before any run)"""
    if want in d.column_names:
        return want
    for c in fallbacks:
        if c in d.column_names:
            log(f"  column {want!r} not found; using {c!r} (columns: {d.column_names})")
            return c
    raise KeyError(f"no column {want!r} in {d.column_names}")


LABELS = ("label", "labels", "category", "Category", "class", "species", "target")
TEXTS = ("text", "sentence", "content", "instruction", "abstract")


def label_names(d, col):
    f = d.features[col]
    return (lambda v: f.names[v]) if hasattr(f, "names") else (lambda v: v)


# ------------------------------------------------------------------ images (CLIP ViT-L/14)
def embed_images(name, blobs, labs):
    """blobs: list of bytes (or PIL images); exact byte duplicates removed, 20,000 subset, CLIP."""
    from PIL import Image

    keys = [hashlib.sha1(b if isinstance(b, (bytes, bytearray)) else b.tobytes()).hexdigest() for b in blobs]
    keep = dedup_keys(keys)
    log(f"  {name}: {len(blobs)} images, {len(blobs) - len(keep)} exact duplicates removed")
    blobs, labs = [blobs[i] for i in keep], [labs[i] for i in keep]
    idx = subset_idx(len(blobs))
    # Dec 21: decode one batch at a time and let it go (keeping every decoded full-size photo ran out of memory)
    import torch

    clip_embed([Image.new("RGB", (8, 8))])   # load the model
    m, pre = _CLIP
    feats = []
    with torch.no_grad():
        for k in range(0, len(idx), 128):
            batch = []
            for i in idx[k:k + 128]:
                im = Image.open(io.BytesIO(blobs[i])) if isinstance(blobs[i], (bytes, bytearray)) else blobs[i]
                batch.append(pre(im.convert("RGB")))
                im.close() if hasattr(im, "close") and isinstance(blobs[i], (bytes, bytearray)) else None
            f = m.encode_image(torch.stack(batch).cuda().half()).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return finish(name, np.concatenate(feats), np.array([labs[i] for i in idx]), "image (CLIP)")


def hf_images(name, repo, label="label", config=None, split=None, keep_label=None, min_count=0):
    from collections import Counter

    from datasets import Image as HFImage

    d = hf_load(repo, config, split)
    icols = [c for c, f in d.features.items() if isinstance(f, HFImage)]
    if not icols:   # images stored as a plain {bytes, path} struct (Dec 21: rsscn7)
        icols = [c for c in d.column_names if c.lower() in ("image", "img", "images")]
        log(f"  {name}: no Image-typed column; using {icols[:1]} (features: {d.features})")
    icol = icols[0]
    if isinstance(d.features[icol], HFImage):
        d = d.cast_column(icol, HFImage(decode=False))
    label = col_of(d, label, LABELS)
    nm = label_names(d, label)
    labs = [str(nm(v)) for v in d[label]]
    cnt = Counter(labs)
    ok = [i for i, l in enumerate(labs) if (keep_label is None or keep_label(l)) and cnt[l] >= min_count]
    col = d[icol]
    blobs = [col[i]["bytes"] if col[i]["bytes"] is not None else open(col[i]["path"], "rb").read() for i in ok]
    return embed_images(name, blobs, [labs[i] for i in ok])


def folder_images(name, url, fname=None):
    root = os.path.join(DL, name)
    if not os.path.isdir(root):
        f = fetch(url, fname)
        (zipfile.ZipFile(f) if f.endswith(".zip") else tarfile.open(f)).extractall(root)
    paths = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm")) and "__MACOSX" not in p)
    labs = [p.split(os.sep)[-2].lower() for p in paths]
    return embed_images(name, [open(p, "rb").read() for p in paths], labs)


def medmnist(name, key):
    from PIL import Image

    f = None
    for size in ("_128", "_64", ""):
        try:
            f = fetch(f"https://zenodo.org/records/10519652/files/{key}{size}.npz")
            break
        except Exception as e:  # noqa: BLE001
            log(f"  {key}{size}: {e!r}")
    if f is None:
        raise RuntimeError(f"{key}: no MedMNIST file could be downloaded")
    z = np.load(f)
    X = np.concatenate([z[f"{s}_images"] for s in ("train", "val", "test")])
    y = np.concatenate([z[f"{s}_labels"] for s in ("train", "val", "test")]).ravel()
    return embed_images(name, [Image.fromarray(a) for a in X], list(y))


def trashnet(): return hf_images("trashnet", "garythung/trashnet")
def fmd_materials(): return hf_images("fmd_materials", "mcimpoi/fmd_materials")
def kth_tips(): return folder_images("kth_tips", "https://www.csc.kth.se/cvap/databases/kth-tips/kth_tips_col_200x200.tar")
def scene15(): return hf_images("scene15", "Sean-DL/15-Scene-Recognition-With-Small-Training-Set")
def intel_scenes(): return hf_images("intel_scenes", "sfarrukhm/intel-image-classification")
def whu_rs19(): return hf_images("whu_rs19", "jonathan-roberts1/WHU-RS19")
def galaxy10_decals(): return hf_images("galaxy10_decals", "matthieulel/galaxy10_decals")
def kvasir_v2(): return folder_images("kvasir_v2", "https://datasets.simula.no/downloads/kvasir/kvasir-dataset-v2.zip")
def dermamnist(): return medmnist("dermamnist", "dermamnist")
def organamnist(): return medmnist("organamnist", "organamnist")
def kather2016(): return hf_images("kather2016", "1aurent/Kather-texture-2016")
def brain_tumor_mri(): return hf_images("brain_tumor_mri", "BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset")
def deepweeds(): return hf_images("deepweeds", "Project-AgML/DeepWeeds_classification", label="species", keep_label=lambda l: l.lower() != "negative")
def fashion_master(): return hf_images("fashion_master", "ashraq/fashion-product-images-small", label="masterCategory", min_count=200)
# reserves (image)
def rsscn7(): return hf_images("rsscn7", "jonathan-roberts1/RSSCN7")
def siri_whu(): return hf_images("siri_whu", "jonathan-roberts1/SIRI-WHU")
def pacs_art_cartoon():
    from datasets import Image as HFImage

    d = hf_load("flwrlabs/pacs")
    dn = label_names(d, "domain")
    d = d.filter(lambda r: str(dn(r["domain"])) in ("art_painting", "cartoon"))
    icol = [c for c, f in d.features.items() if isinstance(f, HFImage)][0]
    d = d.cast_column(icol, HFImage(decode=False))
    nm = label_names(d, "label")
    return embed_images("pacs_art_cartoon", [r["bytes"] for r in d[icol]], [str(nm(v)) for v in d["label"]])
def afhq(): return hf_images("afhq", "huggan/AFHQ")
def animals10(): return hf_images("animals10", "dgrnd4/animals-10")
def chest_xray(): return hf_images("chest_xray", "hf-vision/chest-xray-pneumonia")
def pathmnist(): return medmnist("pathmnist", "pathmnist")
def lc25000(): return hf_images("lc25000", "1aurent/LC25000")


# ------------------------------------------------------------------ text (all-mpnet-base-v2)
def hf_texts(name, repo, textcol="text", labcol="label", config=None, split=None, text_of=None):
    d = hf_load(repo, config, split)
    labcol = col_of(d, labcol, LABELS)
    if not text_of:
        textcol = col_of(d, textcol, TEXTS)
    nm = label_names(d, labcol)
    texts = [text_of(r) for r in d] if text_of else [str(t) for t in d[textcol]]
    labs = [str(nm(v)) for v in d[labcol]]
    keep = dedup_keys([t.strip() for t in texts])
    log(f"  {name}: {len(texts)} texts, {len(texts) - len(keep)} exact duplicates removed")
    texts, labs = [texts[i] for i in keep], [labs[i] for i in keep]
    idx = subset_idx(len(texts))
    return finish(name, text_embed([texts[i] for i in idx]), np.array([labs[i] for i in idx]), "text (mpnet)")


def massive_scenario(): return hf_texts("massive_scenario", "mteb/amazon_massive_scenario", config="en")
def mtop_domain(): return hf_texts("mtop_domain", "mteb/MTOPDomainClassification", config="en")
def medical_abstracts(): return hf_texts("medical_abstracts", "TimSchopf/medical_abstracts", "medical_abstract", "condition_label")
def reuters_r8(): return hf_texts("reuters_r8", "yangwang825/reuters-21578")
def patent_cpc(): return hf_texts("patent_cpc", "ccdv/patent-classification", config="abstract")
def scotus_issue(): return hf_texts("scotus_issue", "coastalcph/lex_glue", config="scotus")
def bitext_support(): return hf_texts("bitext_support", "bitext/Bitext-customer-support-llm-chatbot-training-dataset", "instruction", "category")
def code_language(): return hf_texts("code_language", "code-search-net/code_search_net", "func_code_string", "language", config="all", split="test")
def language_id(): return hf_texts("language_id", "papluca/language-identification", "text", "labels", split="test")
def nigeria_news(): return hf_texts("nigeria_news", "okite97/news-data", labcol="Category",
                                    text_of=lambda r: f"{r.get('Title') or ''}. {r.get('Excerpt') or ''}")
def snips(): return hf_texts("snips", "benayas/snips", "text", "category")


# ------------------------------------------------------------------ tables (leak check on the raw table)
def table(name, df, label, drop=()):
    import pandas as pd

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    y = df[label].astype(str).str.strip().values
    feats = df.drop(columns=[label, *drop], errors="ignore").apply(pd.to_numeric, errors="coerce")
    feats = feats.loc[:, feats.notna().mean() > 0.5]
    feats = feats.fillna(feats.median())
    ok = (pd.Series(y).str.len().gt(0).values) & (y != "nan")
    X, y = feats.values.astype(np.float64)[ok], y[ok]
    keep = dedup_keys([r.tobytes() + str(l).encode() for r, l in zip(X, y)])
    log(f"  {name}: {X.shape}, label {label!r}, {len(X) - len(keep)} exact duplicate rows removed, groups {sorted(set(y.tolist()))[:20]}")
    X, y = X[keep], y[keep]
    leak_check(name, X)
    return finish(name, X, y, "table")


def uci_zip(uid, slug):
    return zipfile.ZipFile(fetch(f"https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip", f"uci{uid}.zip"))


def zread(z, pick):
    """the LARGEST matching member (a zip may also hold a readme .txt)"""
    best = max((i for i in z.infolist() if pick(i.filename) and "__MACOSX" not in i.filename), key=lambda i: i.file_size)
    log(f"  reading {best.filename} ({best.file_size:,} bytes)")
    return io.BytesIO(z.read(best.filename))


def dry_bean():
    from ucimlrepo import fetch_ucirepo
    import pandas as pd

    r = fetch_ucirepo(id=602)
    return table("dry_bean", pd.concat([r.data.features, r.data.targets], axis=1), "Class")


def sensorless_drive():
    import pandas as pd

    z = uci_zip(325, "dataset+for+sensorless+drive+diagnosis")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith(".txt")), sep=r"\s+", header=None)
    df.columns = [f"f{i}" for i in range(df.shape[1] - 1)] + ["label"]
    return table("sensorless_drive", df, "label")


def codon_usage():
    import pandas as pd

    z = uci_zip(577, "codon+usage")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith(".csv")), low_memory=False)
    return table("codon_usage", df, "Kingdom", drop=("SpeciesID", "SpeciesName"))


def anuran_species():
    import pandas as pd

    z = uci_zip(406, "anuran+calls+mfccs")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith(".csv")))
    return table("anuran_species", df, "Species", drop=("RecordID", "Family", "Genus"))


def crop_mapping():
    import pandas as pd

    z = uci_zip(525, "crop+mapping+using+fused+optical+radar+data+set")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith((".csv", ".txt"))))
    return table("crop_mapping", df, "label")


def daily_sports():
    """Per 5-second segment and each of the 45 sensor channels: mean, std, min, max (frozen rule, 180 features)."""
    import pandas as pd

    z = uci_zip(256, "daily+and+sports+activities")
    rows, labs = [], []
    for n in sorted(z.namelist()):
        if not n.endswith(".txt"):
            continue
        parts = n.split("/")
        act = next((p for p in parts if len(p) == 3 and p.startswith("a") and p[1:].isdigit()), None)
        if act is None:
            continue
        a = np.loadtxt(io.BytesIO(z.read(n)), delimiter=",")
        rows.append(np.concatenate([a.mean(0), a.std(0), a.min(0), a.max(0)]))
        labs.append(act)
    df = pd.DataFrame(np.array(rows))
    df["activity"] = labs
    return table("daily_sports", df, "activity")


def pavia_university():
    import pandas as pd
    from scipy.io import loadmat

    X = loadmat(fetch("https://huggingface.co/datasets/danaroth/pavia/resolve/main/PaviaU.mat"))
    G = loadmat(fetch("https://huggingface.co/datasets/danaroth/pavia/resolve/main/PaviaU_gt.mat"))
    X = [v for k, v in X.items() if not k.startswith("__")][0]
    G = [v for k, v in G.items() if not k.startswith("__")][0]
    m = G > 0
    df = pd.DataFrame(X[m].astype(float))
    df["material"] = G[m]
    return table("pavia_university", df, "material")


def urban_land_cover():
    import pandas as pd

    z = uci_zip(295, "urban+land+cover")
    parts = [pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist()
             if n.lower().endswith(".csv") and "__MACOSX" not in n and not os.path.basename(n).startswith("._")]   # Dec 21 fix
    return table("urban_land_cover", pd.concat(parts, ignore_index=True), "class")


# reserves (table)
def wireless_indoor():
    import pandas as pd

    z = uci_zip(422, "wireless+indoor+localization")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith(".txt")), sep=r"\s+", header=None)
    df.columns = [f"wifi{i}" for i in range(df.shape[1] - 1)] + ["room"]
    return table("wireless_indoor", df, "room")


def hcv():
    from ucimlrepo import fetch_ucirepo
    import pandas as pd

    r = fetch_ucirepo(id=571)
    return table("hcv", pd.concat([r.data.features, r.data.targets], axis=1), "Category", drop=("ID", "Unnamed: 0"))


def libras():
    import pandas as pd

    z = uci_zip(181, "libras+movement")
    df = pd.read_csv(zread(z, lambda n: n.lower().endswith(".data")), header=None)
    df.columns = [f"f{i}" for i in range(df.shape[1] - 1)] + ["movement"]
    return table("libras", df, "movement")


def wisdm():
    raise RuntimeError("wisdm: ARFF route not implemented (last reserve)")


MAIN = {
    "image": [trashnet, fmd_materials, kth_tips, scene15, intel_scenes, whu_rs19, galaxy10_decals, kvasir_v2, dermamnist,
              organamnist, kather2016, brain_tumor_mri, deepweeds, fashion_master],
    "text": [massive_scenario, mtop_domain, medical_abstracts, reuters_r8, patent_cpc, scotus_issue, bitext_support,
             code_language, language_id, nigeria_news],
    "table": [dry_bean, sensorless_drive, codon_usage, anuran_species, crop_mapping, daily_sports, pavia_university,
              urban_land_cover],
}
RESERVES = {
    "image": [rsscn7, siri_whu, pacs_art_cartoon, afhq, animals10, chest_xray, pathmnist, lc25000],
    "text": [snips],
    "table": [wireless_indoor, hcv, libras, wisdm],
}


def main():
    manifest, swaps = [], []
    for kind in ("table", "text", "image"):
        res = list(RESERVES[kind])
        for fn in MAIN[kind]:
            m = safe(fn.__name__, fn)
            while m is None and res:
                r = res.pop(0)
                if r is pathmnist and fn is not kather2016:
                    continue
                log(f"  -> {fn.__name__} failed: trying reserve {r.__name__}")
                m = safe(r.__name__, r)
                if m:
                    swaps.append(f"{fn.__name__} -> {r.__name__}")
            if m:
                manifest.append(m)
    json.dump(manifest, open(os.path.join(OUT, "manifest_real.json"), "w"), indent=1)
    open(os.path.join(OUT, "failed.txt"), "w").write("\n".join(FAILED) + "\n\nreplacements:\n" + "\n".join(swaps) + "\n")
    log(f"\n{len(manifest)} real datasets built; {len(FAILED)} failures; replacements: {swaps}")


def clear_caches():
    import shutil

    for p in (os.path.expanduser("~/.cache/huggingface/datasets"), os.path.expanduser("~/.cache/huggingface/hub"), DL):
        if os.path.isdir(p):
            for q in os.listdir(p):
                if "open_clip" in q or "CLIP" in q or "mpnet" in q:   # keep the embedding models
                    continue
                shutil.rmtree(os.path.join(p, q), ignore_errors=True) if os.path.isdir(os.path.join(p, q)) else os.remove(os.path.join(p, q))


def kind_only(kind):
    """Dec 21: rerun one kind from the start of its list with its reserves (the first image pass failed because the
    box disk was full); caches cleared after every dataset -> manifest_<kind>.json, failed_<kind>.txt"""
    manifest, swaps = [], []
    res = list(RESERVES[kind])
    for fn in MAIN[kind]:
        m = safe(fn.__name__, fn)
        clear_caches()
        while m is None and res:
            r = res.pop(0)
            if r is pathmnist and fn is not kather2016:
                continue
            log(f"  -> {fn.__name__} failed: trying reserve {r.__name__}")
            m = safe(r.__name__, r)
            clear_caches()
            if m:
                swaps.append(f"{fn.__name__} -> {r.__name__}")
        if m:
            manifest.append(m)
    json.dump(manifest, open(os.path.join(OUT, f"manifest_{kind}.json"), "w"), indent=1)
    open(os.path.join(OUT, f"failed_{kind}.txt"), "w").write("\n".join(FAILED) + "\n\nreplacements:\n" + "\n".join(swaps) + "\n")
    log(f"\n{len(manifest)} {kind} datasets built; replacements: {swaps}")


def only(names):
    """Rebuild named datasets after a code fix (no reserves; leak check still applies) -> manifest_extra.json"""
    fns = {f.__name__: f for k in MAIN for f in MAIN[k] + RESERVES[k]}
    man = [m for m in (safe(n, fns[n]) for n in names) if m]
    json.dump(man, open(os.path.join(OUT, "manifest_extra.json"), "w"), indent=1)
    open(os.path.join(OUT, "failed_extra.txt"), "w").write("\n".join(FAILED) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["only"]:
        only(sys.argv[2:])
    elif sys.argv[1:2] == ["kind"]:
        kind_only(sys.argv[2])
    else:
        main()

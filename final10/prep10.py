"""Test 10 data (final10/PREREGISTRATION.md; frozen order final10/order.json, candidates final10/candidates_all.json,
per-row notes final10/CANDIDATES.md). Every set is built by test 9's rules (final9/prep9.py, rescue9.py): exact
duplicates removed, 20,000 cap, PCA to 16, z-score; images CLIP ViT-L/14, text all-mpnet-base-v2, both with the
near-copy check against v4's practice samples; tables as is with the fixed leak check. Rows with an empty text or a
missing / undecodable image are dropped (now standard for every image set). A set that fails (unobtainable, a check,
fewer than 2 or more than 20 groups) is logged to data/failed.txt and replaced by the next reserve of its kind.
Runs on the rented GPU; writes final10/data/<name>.npz + data/manifest.json (never final9/data).

    python prep10.py [image|text|table]   # on the box (cloud/test10.sh)
    python prep10.py hf_files             # on the Mac: list the exact HF files -> final10/hf_files.json (no data read)

Routes
- hf_image: rescue9.hf_images_clean (missing / undecodable images dropped, 30,000-row cap) on the parquet files in
  hf_files.json. Two kinds of set go through hf_images_stream instead, which applies the same rules in the same row
  order: (a) images stored as hf:// paths, not bytes (domars16k_landforms, malaysian_fish: the parquet conversion of an
  image folder), whose files are downloaded one by one; (b) more than 6 GB of parquet (nffa_sem 16.7 GB, mic21_domain
  70 GB, geode_objects 68 GB, cottonweed15 10 GB), read one file at a time so the box keeps neither all files on disk
  nor all images in memory. It keeps, per image, the sha1 of the original bytes (the duplicate key) and the image after
  CLIP's own Resize + CenterCrop saved as lossless PNG; CLIP's preprocessing of that PNG is bit-identical to its
  preprocessing of the original (checked at run time, else the original bytes are kept on disk).
- zip_image (realwaste, defungi, jute_pest, damage_social): the class is a folder name, at the level read from the
  UCI file listing (below); non-image files and __MACOSX / ._ entries skipped; same drop rule and builder.
- hf_text: prep4.hf_texts_c on the listed parquet files (only the text and label columns are read).
- uci_text (pricerunner_category): the CSV in the zip; header names have leading spaces (stripped).
- table: one loader per candidate below; numeric features only; label filters from candidates_all.json
  (prep4.labels_kept semantics); time-step / big tables cut to 200,000 random rows (seed 6) after the label filter;
  +-inf -> NaN before P.table (P.table keeps a column only if more than half of it is a number, then fills NaN with the
  column median; finish drops rows that are still not finite).

Extra packages on the box (beyond test 9's): pyarrow, tifffile (hyrank_dioni; a numpy fallback reads this
uncompressed TIFF too), scipy (botswana .mat), and for the emg_physical_action reserve (a RAR inside the UCI zip)
`pip install rarfile` plus one of the system tools unrar / unar / 7z / bsdtar (apt: unrar or libarchive-tools).
Set HF_TOKEN to raise the Hugging Face rate limit (sent to huggingface.co only, never to the CDN it redirects to).
"""

import hashlib
import io
import json
import os
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final9"))
_cwd = os.getcwd()
import prep9  # noqa: E402  (test 9: write9 + near-copy check, table rules, leak check; imports prep4 = Q, prep8 = P)
import rescue9  # noqa: E402  (hf_images_clean; it chdirs to final9 at import, undone on the next line)

os.chdir(_cwd)
Q, P = prep9.Q, prep9.P

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
prep9.OUT = OUT   # write9 reads prep9.OUT at call time -> final10/data (never final9/data)
P.OUT = OUT
NEED = {"image": 16, "text": 16, "table": 8}
FAILED = []
BIG = 6e9          # bytes of parquet above which an image set is streamed file by file
HF_FILES_PATH = os.path.join(HERE, "hf_files.json")
HF10 = json.load(open(HF_FILES_PATH)) if os.path.exists(HF_FILES_PATH) else {}
prep9.HF_FILES = HF10
CANDS = {c["name"]: c for c in json.load(open(os.path.join(HERE, "candidates_all.json")))}
log = prep9.log


# ------------------------------------------------------------------ downloads (429-aware)
def _ssl():
    import ssl

    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _req(url):
    r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and urllib.parse.urlparse(url).netloc == "huggingface.co":
        r.add_unredirected_header("Authorization", f"Bearer {tok}")   # not forwarded to the CDN on redirect
    return r


def _open(url, timeout=600, tries=40):
    """urlopen with waits on HTTP 429 / 5xx (Retry-After, else 60 s) and on network errors"""
    for k in range(tries):
        try:
            return urllib.request.urlopen(_req(url), timeout=timeout, context=_ssl())
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            wait = min(int(e.headers.get("Retry-After") or 60), 600)
            log(f"  HTTP {e.code} on {url[:120]}; waiting {wait} s ({k + 1}/{tries})")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if k >= 8:
                raise
            log(f"  {e!r} on {url[:120]}; retry in {10 * (k + 1)} s")
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"gave up on {url}")


def fetch10(url, rel):
    """download url to P.DL/rel once (P.DL is emptied between sets by Q.clear_caches)"""
    dst = os.path.join(P.DL, rel)
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for k in range(5):
        try:
            log("  downloading", url)
            with _open(url) as r, open(dst + ".part", "wb") as w:
                shutil.copyfileobj(r, w, 1 << 22)
            os.replace(dst + ".part", dst)
            return dst
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:   # broken stream mid-file
            if isinstance(e, urllib.error.HTTPError) and e.code != 429 and e.code < 500:
                raise
            if k == 4:
                raise
            log(f"  download broke ({e!r}); again in 30 s")
            time.sleep(30)
    return dst


def get_bytes(url):
    for k in range(5):
        try:
            with _open(url, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code != 429 and e.code < 500:
                raise
            if k == 4:
                raise
            time.sleep(10 * (k + 1))


def hf_url(repo, rev, path):
    return (f"https://huggingface.co/datasets/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/"
            f"{urllib.parse.quote(path, safe='/')}")


def hf_local(name, f):
    """one listed file of candidate `name`, downloaded at the pinned revision"""
    hit = HF10[name]
    rel = os.path.join("hf", hit["repo"].replace("/", "__"), f.replace("/", "__"))
    try:
        return fetch10(hf_url(hit["repo"], hit["rev"], f), rel)
    except urllib.error.HTTPError as e:
        # the parquet conversion branch is rewritten when Hugging Face re-converts a repo, and an old commit can vanish:
        # then the branch head (same file names); the row count is compared with the listing by the caller
        if e.code != 404 or hit.get("route") != "convert":
            raise
        log(f"  WARNING {name}: {f} gone at {hit['rev'][:12]}; using the current refs/convert/parquet")
        return fetch10(hf_url(hit["repo"], "refs/convert/parquet", f), rel)


def _rows_check(name, n):
    want = HF10[name].get("rows")
    if want is not None and n != want:
        log(f"  WARNING {name}: {n} rows read, the Dec 22 listing had {want} (record in DEVIATIONS.md)")


# ------------------------------------------------------------------ Hugging Face parquet (exact files of hf_files.json)
def _cand_by_repo(repo):
    return next((c for c in CANDS.values() if c.get("repo") == repo), None)


def hf_load10(repo, config=None, split=None):
    """prep9.hf_load_direct with the file list of final10/hf_files.json and only the columns the builder reads
    (text: text + label; image: label + image), so e.g. shopify's 9.5 GB of product images are never decoded."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    c = _cand_by_repo(repo)
    if c is None or c["name"] not in HF10:
        raise RuntimeError(f"{repo}: not in final10/hf_files.json (run `python prep10.py hf_files` on the Mac)")
    hit = HF10[c["name"]]
    local = [hf_local(c["name"], f) for f in hit["files"]]
    cols = None
    if c["kind"] == "text":
        cols = [c["text"], c["label"]]
    elif c["kind"] == "image":
        cols = [c["label"], c.get("image") or hit["image_cols"][0]]
    try:
        d = load_dataset("parquet", data_files={"train": local}, split="train", columns=cols)
    except (TypeError, ValueError) as e:   # older datasets without `columns`
        log(f"  column selection failed ({e!r}); reading all columns")
        d = load_dataset("parquet", data_files={"train": local}, split="train")
    for col, ft in d.features.items():   # image columns stored as plain {bytes, path} structs
        if isinstance(ft, dict) and set(ft) >= {"bytes", "path"}:
            d = d.cast_column(col, HFImage(decode=False))
    log(f"  {repo}: {len(d)} rows from {len(local)} parquet files ({hit['rev'][:12]}), columns {d.column_names}")
    _rows_check(c["name"], len(d))
    return d


P.hf_load = hf_load10


def _label_fn(schema, col):
    """the label names datasets would use: the ClassLabel names in the parquet's huggingface metadata, else the value"""
    try:
        feats = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
    except Exception:  # noqa: BLE001
        feats = {}
    f = feats.get(col) or {}
    names = f.get("names") if f.get("_type") == "ClassLabel" else None
    return (lambda v: names[v]) if names else (lambda v: v)


def _passes(c):
    """the label-only part of prep4.labels_kept (merge_prefix, None/nan/empty, drop, keep): rows failing it can never be
    kept, so the stream builder does not need their images"""
    def f(l):
        for pre in c.get("merge_prefix", []):
            l = pre if str(l).startswith(pre) else l
        return l not in ("None", "nan", "") and l not in c.get("drop", []) and (not c.get("keep") or l in c["keep"])
    return f


# ------------------------------------------------------------------ images
class LazyImg:
    """an image kept on disk: tobytes() -> sha1 of the ORIGINAL bytes (prep4.images_out's duplicate key hashes it
    again: equal originals <-> equal keys), convert() -> the stored image (prep4.image_feats calls blob.convert('RGB'))"""
    __slots__ = ("path", "digest")

    def __init__(self, path, digest):
        self.path, self.digest = path, digest

    def tobytes(self):
        return self.digest

    def convert(self, mode):
        from PIL import Image

        with Image.open(self.path) as im:
            return im.convert(mode)


_CROP = {}


def clip_crop():
    """CLIP ViT-L/14's Resize + CenterCrop, if its preprocessing starts with exactly those and preprocessing the
    lossless crop gives the same tensor as preprocessing the original (checked on synthetic images); else None"""
    if "t" in _CROP:
        return _CROP["t"]
    import torch
    from PIL import Image
    from torchvision.transforms import Compose

    pre = Q._image_model("clipL")[1]
    t = list(getattr(pre, "transforms", []))
    ok = len(t) >= 2 and type(t[0]).__name__ == "Resize" and type(t[1]).__name__ == "CenterCrop"
    crop = Compose(t[:2]) if ok else None
    if crop is not None:
        rng = np.random.default_rng(0)
        for w, h in ((640, 480), (333, 1001), (100, 80), (224, 224), (2000, 1500)):
            im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            b = io.BytesIO()
            crop(im).save(b, format="PNG")
            again = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
            if not torch.equal(pre(im), pre(again)):
                crop = None
                break
    log(f"  stream builder stores {'CLIP-cropped lossless PNGs' if crop else 'original image bytes'}")
    _CROP["t"] = crop
    return crop


def _hf_path_bytes(p):
    """bytes of an image stored as a path: hf://datasets/<repo>@<rev>/<file> (parquet conversion of an image folder)"""
    if p.startswith("hf://datasets/"):
        owner, rest = p[len("hf://datasets/"):].split("/", 1)   # <owner>/<name>@<rev>/<file in the repo>
        name_rev, f = rest.split("/", 1)
        name, rev = name_rev.split("@", 1) if "@" in name_rev else (name_rev, "main")
        return get_bytes(hf_url(f"{owner}/{name}", urllib.parse.unquote(rev), f))
    return open(p, "rb").read()


def _spill(job, spill, crop):
    from PIL import Image

    g, r = job
    if r is None or (r.get("bytes") is None and not r.get("path")):
        return g, None
    b = r.get("bytes")
    if b is None:
        try:
            b = _hf_path_bytes(r["path"])
        except Exception as e:  # noqa: BLE001  (a dangling path = a missing image)
            log(f"  image {r['path'][:120]} not obtainable: {e!r}")
            return g, None
    digest = hashlib.sha1(b).digest()
    try:
        rgb = Image.open(io.BytesIO(b)).convert("RGB")   # rescue9.decodable's test
        rgb.load()
        f = os.path.join(spill, f"{g}.png" if crop else f"{g}.bin")
        if crop:
            crop(rgb).save(f, format="PNG", compress_level=1)
        else:
            open(f, "wb").write(b)
    except Exception:  # noqa: BLE001
        return g, False
    return g, LazyImg(f, digest)


def hf_images_stream(c, embs=("clipL",)):
    """rescue9.hf_images_clean, same rules and row order, one parquet file at a time (see the module docstring)"""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    hit = HF10[c["name"]]
    icol, lab = c.get("image") or hit["image_cols"][0], c["label"]
    crop = clip_crop()
    spill = os.path.join(P.DL, "spill_" + c["name"])
    os.makedirs(spill, exist_ok=True)
    keep_row = _passes(c)
    labs_all, store, g = [], {}, 0
    with ThreadPoolExecutor(16) as ex:
        for f in hit["files"]:
            local = hf_local(c["name"], f)
            pf = pq.ParquetFile(local)
            nm = _label_fn(pf.schema_arrow, lab)
            for batch in pf.iter_batches(batch_size=64, columns=[lab, icol]):
                L = [str(nm(v)) if v is not None else "None" for v in batch.column(lab).to_pylist()]
                jobs = [(g + k, r) for k, r in enumerate(batch.column(icol).to_pylist()) if keep_row(L[k])]
                for gi, res in ex.map(lambda j: _spill(j, spill, crop), jobs):
                    store[gi] = res
                labs_all += L
                g += len(L)
            del pf
            os.remove(local)
            log(f"  {f}: {g} rows so far, {sum(1 for v in store.values() if v)} images kept on disk")
    _rows_check(c["name"], g)
    ok, labs = Q.labels_kept(labs_all, c)
    if len(ok) > 30000:
        ok = sorted(np.random.default_rng(6).permutation(ok)[:30000].tolist())
    miss = sum(1 for j in ok if store.get(j) is None)
    bad = sum(1 for j in ok if store.get(j) is False)
    log(f"  {c['name']}: {len(ok)} rows, {miss} without an image, {bad} undecodable -> dropped")
    blobs = [store[j] for j in ok if store.get(j)]
    return Q.images_out(c["name"], blobs, [labs[j] for j in ok if store.get(j)], list(embs))


def hf_images10(c):
    hit = HF10.get(c["name"])
    if hit is None:
        raise RuntimeError(f"{c['name']}: not in final10/hf_files.json")
    if hit.get("image_storage") == "paths" or hit.get("bytes", 0) > BIG:
        return hf_images_stream(c)[0]
    return rescue9.hf_images_clean(c, ["clipL"])[0]


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp")
# class = which path component (UCI file listings read on Dec 22; nothing downloaded):
#   realwaste      realwaste-main/RealWaste/<class>/<img>.jpg          (9 folders, 4,752 jpg + README.md)
#   defungi        <H1|H2|H3|H5|H6>/<img>.jpg                          (5 folders, 9,114 jpg)
#   jute_pest      Jute_Pest_Dataset.zip inside the UCI zip; inside it Jute_Pest_Dataset/<train|val|test>/<class>/<img>.jpg
#                  (the first 3 MB of the inner zip, read as a stream: test/Beet Armyworm, test/Jute Aphid, ...)
#   damage_social  multimodal/<class>/images/<img>.jpg next to multimodal/<class>/text/<id>.txt; the 6 class folders
#                  (damaged_infrastructure 1,418 / damaged_nature 515 / fires 349 / flood 385 / human_damage 241 /
#                  non_damage 2,972 images = 5,880) are the damage types the row names; text/ and a .lnk are skipped
ZIP_LAYOUT = {
    "realwaste": {"level": -2},
    "defungi": {"level": -2},
    "jute_pest": {"level": -2, "inner": "Jute_Pest_Dataset.zip"},
    "damage_social": {"level": -3, "under": "images"},
}


def zip_images(c):
    lay = ZIP_LAYOUT[c["name"]]
    z = zipfile.ZipFile(fetch10(c["url"], c["name"] + ".zip"))
    if lay.get("inner"):
        inner = next(n for n in z.namelist() if n.split("/")[-1] == lay["inner"] and "__MACOSX" not in n)
        dst = os.path.join(P.DL, c["name"] + "_inner.zip")
        with z.open(inner) as r, open(dst, "wb") as w:
            shutil.copyfileobj(r, w, 1 << 22)
        z = zipfile.ZipFile(dst)
    names = sorted(n for n in z.namelist()
                   if not n.endswith("/") and "__MACOSX" not in n and not n.split("/")[-1].startswith(".")
                   and n.lower().endswith(IMG_EXT) and (not lay.get("under") or n.split("/")[-2] == lay["under"]))
    labs = [n.split("/")[lay["level"]] for n in names]
    log(f"  {c['name']}: {len(names)} image files in the zip")
    ok, labs = Q.labels_kept(labs, c)
    if len(ok) > 30000:
        ok = sorted(np.random.default_rng(6).permutation(ok)[:30000].tolist())
    blobs = [z.read(names[i]) for i in ok]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(16) as ex:
        good = list(ex.map(rescue9.decodable, blobs))
    log(f"  {c['name']}: {len(blobs)} images, {good.count(False)} undecodable -> dropped")
    return Q.images_out(c["name"], [b for b, k in zip(blobs, good) if k], [labs[i] for i, k in zip(ok, good) if k],
                        ["clipL"])[0]


# ------------------------------------------------------------------ text
def pricerunner_category(c):
    """UCI 837: pricerunner_aggregate.csv (35,311 offers; header 'Product ID,Product Title, Merchant ID, Cluster ID,
    Cluster Label, Category ID, Category Label', read from the zip, 0.6 MB, Dec 22); 10 categories, 2,212-5,501 each"""
    import pandas as pd

    z = zipfile.ZipFile(fetch10(c["url"], "uci837.zip"))
    df = pd.read_csv(P.zread(z, lambda n: n.lower().endswith(".csv")))
    df.columns = [str(k).strip() for k in df.columns]
    texts = df[c["text"]].tolist()
    ok, labs = Q.labels_kept(df[c["label"]].astype(str).str.strip().tolist(), c)
    ok = [i for i in ok if isinstance(texts[i], str) and texts[i].strip()]   # empty texts dropped
    return Q.texts_out(c["name"], [texts[i] for i in ok], [labs[i] for i in ok], ["mpnet"])[0]


# ------------------------------------------------------------------ tables (loaders written before any download)
def _df_table10(name, df, label, drop=()):
    """prep9._df_table with +-inf -> NaN first (P.table would keep inf: pd.to_numeric passes it, the median fill
    skips it, finish then drops the row); NaN then follows P.table (median fill, columns under half numbers dropped)"""
    import pandas as pd

    df = df.copy()
    for k in df.columns:
        if k != label and k not in drop:
            df[k] = pd.to_numeric(df[k], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return P.table(name, df, label, drop)


def _labelled(c, df, label, cut=True):
    """candidates_all.json filters on the label (prep4.labels_kept), then the 200,000-row cut, then the common rules"""
    labs = df[label].astype(str).str.strip().tolist()
    ok, labs = Q.labels_kept(labs, c)
    df = df.iloc[ok].copy()
    df[label] = [labs[i] for i in ok]
    return _df_table10(c["name"], prep9._cut(df) if cut else df, label)


def _hf_frame(c, columns=None):
    """the listed parquet files of an HF table, only `columns`, as one DataFrame (files deleted after reading)"""
    import pandas as pd
    import pyarrow.parquet as pq

    parts = []
    for f in HF10[c["name"]]["files"]:
        loc = hf_local(c["name"], f)
        parts.append(pq.read_table(loc, columns=columns).to_pandas())
        os.remove(loc)
    df = pd.concat(parts, ignore_index=True)
    log(f"  {c['name']}: {df.shape} from {len(parts)} parquet files")
    _rows_check(c["name"], len(df))
    return df


def hipparcos_spectral_class(c):
    """features v_magnitude, parallax_mas, parallax_error_mas, proper_motion_ra/dec_mas_yr, color_bv, distance_pc.
    Dropped: hip_id (catalogue number), ra_deg / dec_deg (where the star is on the sky, not what it is). Rows with a
    missing feature dropped (CANDIDATES E15). Label = first letter of spectral_type; min_count 1,000."""
    F = ["v_magnitude", "parallax_mas", "parallax_error_mas", "proper_motion_ra_mas_yr", "proper_motion_dec_mas_yr",
         "color_bv", "distance_pc"]
    df = _hf_frame(c, F + ["spectral_type"]).dropna(subset=F)
    df["cls"] = [s.strip()[:1] if isinstance(s, str) and s.strip() else "None" for s in df.pop("spectral_type")]
    return _labelled(c, df, "cls")


def fermi_4fgl_class(c):
    """features significance, flux_1000_mev, energy_flux_100_mev, variability_index, pivot_energy_mev,
    power_law_index, log_parabola_index, log_parabola_beta, |glat_deg| (CANDIDATES E14). Dropped: source_name,
    association (names), ra/dec/glon (position), spectrum_type / flags / is_variable (catalogue bookkeeping).
    Label = source_class lower-cased (upper = identified, lower = associated: same class); '', unk, spp dropped;
    min_count 100."""
    F = ["significance", "flux_1000_mev", "energy_flux_100_mev", "variability_index", "pivot_energy_mev",
         "power_law_index", "log_parabola_index", "log_parabola_beta"]
    df = _hf_frame(c, F + ["glat_deg", "source_class"])
    df["abs_glat_deg"] = df.pop("glat_deg").abs()
    lab = [str(s).strip().lower() if s is not None else "" for s in df.pop("source_class")]
    df["cls"] = ["None" if s in ("", "unk", "spp", "nan", "none") else s for s in lab]
    return _labelled(c, df, "cls", cut=False)


def jpl_sbdb_orbit_class(c):
    """1.6 M bodies; only the label + 8 orbit / size columns are read: eccentricity, semi_major_axis_au,
    inclination_deg, perihelion_au, aphelion_au, period_yr, mean_motion_deg_day, absolute_magnitude. Dropped: spkid,
    full_name (ids), the angles (node, perihelion argument, mean anomaly) and epochs / dates, diameter and albedo
    (mostly missing), fit-quality columns. Label orbit_class; min_count 3,000; then the 200,000-row cut."""
    F = ["eccentricity", "semi_major_axis_au", "inclination_deg", "perihelion_au", "aphelion_au", "period_yr",
         "mean_motion_deg_day", "absolute_magnitude"]
    return _labelled(c, _hf_frame(c, F + ["orbit_class"]), "orbit_class")


def fndds_food_group(c):
    """35 nutrient columns Data.* (one parquet, 7,083 foods). Dropped: Category, Description (text) and the Nutrient
    Data Bank Number (its first digit IS the label). Label = first digit of that number; min_count 150."""
    df = _hf_frame(c)
    F = [k for k in df.columns if k.startswith("Data.")]
    assert len(F) == 35, F
    df = df[F].assign(group=df["Nutrient Data Bank Number"].astype("int64").astype(str).str[0])
    return _labelled(c, df, "group", cut=False)


def unsw_nb15_attack(c):
    """official training + testing sets (257,673 flows); 39 numeric features. Dropped: id (row number), proto /
    service / state (categorical strings), label (0/1 attack flag: derived from attack_cat). Label attack_cat
    (stripped); min_count 2,000; then the 200,000-row cut."""
    df = _hf_frame(c).drop(columns=["id", "proto", "service", "state", "label"])
    return _labelled(c, df, "attack_cat")


def cic_ids2017_attack(c):
    """8 parquet files (2,830,743 flows x 78 numeric features + Label). Rows with +-inf / NaN in a feature dropped
    (CANDIDATES E13: Flow Bytes/s, Flow Packets/s). Label stripped; min_count 5,000; the 200,000-row cut. Memory:
    pass 1 keeps only the label and a finite-row mask per file; pass 2 re-reads each file and keeps only the sampled
    rows (the same rows prep9._cut would pick from the full table: df.sample depends only on the row count)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = [hf_local(c["name"], f) for f in HF10[c["name"]]["files"]]
    labs, masks = [], []
    for loc in files:
        t = pq.read_table(loc)
        feats = [k for k in t.column_names if k != "Label"]
        m = np.ones(t.num_rows, bool)
        for k in feats:
            a = t.column(k).to_numpy(zero_copy_only=False).astype(np.float64)
            m &= np.isfinite(a)
        masks.append(m)
        labs += [str(v).strip() for v in t.column("Label").to_pylist()]
        del t
    mask = np.concatenate(masks)
    log(f"  cic_ids2017_attack: {len(mask)} flows, {int((~mask).sum())} with inf / NaN dropped")
    _rows_check(c["name"], len(mask))
    pos = np.flatnonzero(mask)
    ok, labs2 = Q.labels_kept([labs[i] for i in pos], c)
    keep = pos[ok]
    sel = prep9._cut(pd.DataFrame({"g": keep}))["g"].to_numpy()   # the rows _cut would take, in its order
    want = {int(g): j for j, g in enumerate(sel)}
    parts, start = [], 0
    for loc, m in zip(files, masks):
        n = len(m)
        mine = [g for g in sel if start <= g < start + n]
        if mine:
            t = pq.read_table(loc).take(pa.array(np.array(mine) - start))
            parts.append(t.to_pandas().assign(_g=mine))
        start += n
    df = pd.concat(parts, ignore_index=True)
    df = df.iloc[np.argsort([want[g] for g in df["_g"]])].drop(columns=["_g"])
    df["Label"] = df["Label"].astype(str).str.strip()
    return _df_table10(c["name"], df, "Label")


def harth_activity():
    """UCI 779: 22 CSVs harth/S0xx.csv, header 'timestamp,back_x,back_y,back_z,thigh_x,thigh_y,thigh_z,label' (first
    200 KB of the zip read, Dec 22). Features: the 6 accelerometer axes. Dropped: timestamp (time); an index column
    some files carry is not read. Label codes as is (12 activities). candidates_all.json has no min_count for this row
    (CANDIDATES.md says 10,000 rows; the json is the frozen filter, the counts are logged). Rows as is, then the cut."""
    import pandas as pd

    c = CANDS["harth_activity"]
    z = zipfile.ZipFile(fetch10(c["url"], "uci779.zip"))
    F = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]
    parts = [pd.read_csv(io.BytesIO(z.read(n)), usecols=F + ["label"], dtype={k: np.float32 for k in F})
             for n in sorted(z.namelist()) if n.lower().endswith(".csv") and "__MACOSX" not in n]
    df = pd.concat(parts, ignore_index=True)
    log(f"  harth: {len(df)} rows; label counts {df['label'].value_counts().to_dict()}")
    return _labelled(c, df, "label")


def selfback_activity():
    """UCI 521: folder selfBACK/wt/ = 297 files '<person>_<activity>' (no extension, no header, 6 columns: wrist x, y,
    z, thigh x, y, z; first 5 MB of the zip read, Dec 22); the w/ and t/ folders are the same recordings per sensor
    (not read), ._* / .DS_Store skipped. Label = the activity in the file name (9). No id or time column. Rows as is,
    then the cut."""
    import pandas as pd

    c = CANDS["selfback_activity"]
    z = zipfile.ZipFile(fetch10(c["url"], "uci521.zip"))
    parts = []
    for n in sorted(z.namelist()):
        p = n.split("/")
        if len(p) < 2 or p[-2] != "wt" or "__MACOSX" in n or p[-1].startswith(".") or "_" not in p[-1]:
            continue
        df = pd.read_csv(io.BytesIO(z.read(n)), header=None)
        if df.shape[1] != 6:
            raise RuntimeError(f"{n}: {df.shape[1]} columns, expected 6")
        df.columns = ["wrist_x", "wrist_y", "wrist_z", "thigh_x", "thigh_y", "thigh_z"]
        df["activity"] = p[-1].split("_", 1)[1]
        parts.append(df)
    log(f"  selfback: {len(parts)} files")
    return _labelled(c, pd.concat(parts, ignore_index=True), "activity")


def pucrio_postures():
    """UCI 250. The UCI zip (4 KB) holds only example-data.dat: 36 sample rows under a note that the full data are at
    groupware.les.inf.puc-rio.br (offline). Full data: ';'-separated, decimal commas, features x1,y1,z1 ... x4,y4,z4;
    dropped user, gender, age, how_tall_in_meters, weight, body_mass_index (who the person is, not the movement);
    label class. With only the example file the set is unobtainable from its frozen route -> failed (next reserve)."""
    import pandas as pd

    c = CANDS["pucrio_postures"]
    z = zipfile.ZipFile(fetch10(c["url"], "uci250.zip"))
    data = [n for n in z.namelist() if n.lower().endswith((".csv", ".dat", ".txt")) and "example" not in n.lower()
            and "__MACOSX" not in n]
    if not data:
        raise RuntimeError(f"pucrio_postures: unobtainable: the UCI zip holds only {z.namelist()} (example rows)")
    raw = z.read(max(data, key=lambda n: z.getinfo(n).file_size)).decode("latin1")
    head = next(i for i, line in enumerate(raw.splitlines()) if line.startswith("user;"))
    df = pd.read_csv(io.StringIO(raw), sep=";", decimal=",", skiprows=head, low_memory=False)
    F = [f"{a}{i}" for i in range(1, 5) for a in "xyz"]
    for k in F:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    df = df.dropna(subset=F)[F + ["class"]]   # cells that are not numbers: row dropped (CANDIDATES #3)
    return _labelled(c, df, "class")


def emg_physical_action():
    """UCI 213: the zip holds 'EMG Physical Action Data Set.rar' (RAR 4, 18.6 MB). Inside (first 4.9 MB listed with
    bsdtar, Dec 22): sub<k>/<Normal|Aggressive>/txt/<Action>.txt (tab-separated, 8 EMG channels, no header, about
    10,000 rows) and the same recordings as binary .log files (not read). Label = the action (file stem, lower-cased:
    sub1 has both 'FrontKicking.log' and 'Frontkicking.txt'); 20 actions. No id or time column. Rows as is, the cut."""
    import glob
    import subprocess

    import pandas as pd

    c = CANDS["emg_physical_action"]
    z = zipfile.ZipFile(fetch10(c["url"], "uci213.zip"))
    rar = os.path.join(P.DL, "emg.rar")
    with z.open(next(n for n in z.namelist() if n.lower().endswith(".rar"))) as r, open(rar, "wb") as w:
        shutil.copyfileobj(r, w)
    dst = os.path.join(P.DL, "emg")
    os.makedirs(dst, exist_ok=True)
    done = False
    try:
        import rarfile

        rarfile.RarFile(rar).extractall(dst)
        done = True
    except Exception as e:  # noqa: BLE001
        log(f"  rarfile: {e!r}")
    for cmd in (["bsdtar", "-xf", rar, "-C", dst], ["unar", "-q", "-f", "-o", dst, rar], ["7z", "x", "-y", f"-o{dst}", rar],
                ["unrar", "x", "-o+", rar, dst + "/"]):
        if done:
            break
        if shutil.which(cmd[0]):
            done = subprocess.run(cmd, capture_output=True).returncode == 0
    files = sorted(f for f in glob.glob(os.path.join(dst, "**", "*.txt"), recursive=True)
                   if os.path.basename(os.path.dirname(f)).lower() == "txt")
    if not done or not files:
        raise RuntimeError("emg_physical_action: RAR not extracted (needs rarfile + unrar/unar/7z or bsdtar)")
    parts = []
    for f in files:
        df = pd.read_csv(f, sep=r"\s+", header=None)
        if df.shape[1] != 8:
            raise RuntimeError(f"{f}: {df.shape[1]} columns, expected 8")
        df.columns = [f"ch{i}" for i in range(1, 9)]
        df["action"] = os.path.splitext(os.path.basename(f))[0].lower()
        parts.append(df)
    log(f"  emg: {len(files)} txt files")
    return _labelled(c, pd.concat(parts, ignore_index=True), "action")


def tiselac_landcover():
    """MONSTER Tiselac (raw HF files, not the script): Tiselac_X.npy int64 (99,687, 10, 23) -> 230 values per pixel
    (10 bands / indices x 23 dates), Tiselac_y.npy int32 0-8 (Tiselac_classmap.txt: urban ... water; counts 1,754-20,000,
    read Dec 22). No id or coordinate column is used (Tiselac_coordinates.csv not read). PCA to 16 in finish."""
    import pandas as pd

    c = CANDS["tiselac_landcover"]
    hit = HF10[c["name"]]
    X = np.load(hf_local(c["name"], hit["files"][0]))
    y = np.load(hf_local(c["name"], hit["files"][1]))
    assert X.shape == (99687, 10, 23) and y.shape == (99687,), (X.shape, y.shape)
    df = pd.DataFrame(X.reshape(len(X), -1).astype(np.float64))
    df["landcover"] = y
    return _labelled(c, df, "landcover", cut=False)


def usc_had_activity():
    """MONSTER USCActivity (raw HF files): USCActivity_X.npy float32 (56,228, 6, 100) -> 600 values per 1-s window,
    USCActivity_y.npy int64 0-11 (2,140-7,631 each, read Dec 22). Subject ids (USCActivity_subject_id.csv) not read."""
    import pandas as pd

    c = CANDS["usc_had_activity"]
    hit = HF10[c["name"]]
    X = np.load(hf_local(c["name"], hit["files"][0]))
    y = np.load(hf_local(c["name"], hit["files"][1]))
    assert X.shape == (56228, 6, 100) and y.shape == (56228,), (X.shape, y.shape)
    df = pd.DataFrame(X.reshape(len(X), -1).astype(np.float64))
    df["activity"] = y
    return _labelled(c, df, "activity", cut=False)


def botswana_hyperspectral():
    """danaroth/botswana: Botswana.mat (MAT 5; 1476 x 256 x 145 bands) + Botswana_gt.mat (variable 'Botswana_gt',
    1476 x 256 uint8, read Dec 22: 0 unlabelled, classes 1-14 with 95-314 pixels, 3,248 labelled). Labelled pixels
    only; no coordinates kept (as pavia_university, test 8)."""
    import pandas as pd
    from scipy.io import loadmat

    c = CANDS["botswana_hyperspectral"]
    hit = HF10[c["name"]]
    X = loadmat(hf_local(c["name"], hit["files"][0]))
    G = loadmat(hf_local(c["name"], hit["files"][1]))
    X = [v for k, v in X.items() if not k.startswith("__")][0]
    G = [v for k, v in G.items() if not k.startswith("__")][0]
    assert X.shape[:2] == G.shape, (X.shape, G.shape)
    m = G > 0
    df = pd.DataFrame(X[m].astype(np.float64))
    df["landcover"] = G[m]
    return _labelled(c, df, "landcover", cut=False)


def _tif(path):
    try:
        import tifffile

        return tifffile.imread(path)
    except ImportError:
        pass
    from PIL import Image

    try:
        return np.array(Image.open(path))
    except Exception:  # noqa: BLE001  (Dioni.tif: 176 int16 samples per pixel, uncompressed, one strip at byte 8)
        b = open(path, "rb").read()
        assert b[:4] == b"II*\x00"
        w, h, bands = 1376, 250, 176
        return np.frombuffer(b[8:8 + w * h * bands * 2], dtype="<i2").reshape(h, w, bands)


def hyrank_dioni():
    """HyRANK Dioni (danaroth/hyrank TrainingSet): Dioni.tif = 1376 x 250 px, 176 int16 bands, uncompressed, pixel-
    interleaved, one strip (TIFF tags read with a range request, Dec 22); Dioni_GT.tif = 8-bit 1376 x 250 (read: 0
    unlabelled, 12 classes present: 1,2,3,4,5,7,9,10,11,12,13,14 with 150-6,374 pixels, 20,024 labelled). Labelled
    pixels only, no coordinates."""
    import pandas as pd

    c = CANDS["hyrank_dioni"]
    hit = HF10[c["name"]]
    X = _tif(hf_local(c["name"], hit["files"][0]))
    G = _tif(hf_local(c["name"], hit["files"][1]))
    if X.ndim == 3 and X.shape[0] == 176:   # band-first reading
        X = np.moveaxis(X, 0, -1)
    assert X.shape[:2] == G.shape == (250, 1376), (X.shape, G.shape)
    m = G > 0
    df = pd.DataFrame(X[m].astype(np.float64))
    df["landcover"] = G[m]
    return _labelled(c, df, "landcover", cut=False)


def mhealth_activity():
    """test-9 reserve, test 9's loader unchanged (prep9.mhealth_activity: 10 subject logs, 23 columns, null class 0
    dropped, the cut)."""
    return prep9.mhealth_activity()


TABLES = {
    "hipparcos_spectral_class": lambda: hipparcos_spectral_class(CANDS["hipparcos_spectral_class"]),
    "mhealth_activity": mhealth_activity,
    "harth_activity": harth_activity,
    "pucrio_postures": pucrio_postures,
    "tiselac_landcover": tiselac_landcover,
    "selfback_activity": selfback_activity,
    "botswana_hyperspectral": botswana_hyperspectral,
    "cic_ids2017_attack": lambda: cic_ids2017_attack(CANDS["cic_ids2017_attack"]),
    "fermi_4fgl_class": lambda: fermi_4fgl_class(CANDS["fermi_4fgl_class"]),
    "hyrank_dioni": hyrank_dioni,
    "unsw_nb15_attack": lambda: unsw_nb15_attack(CANDS["unsw_nb15_attack"]),
    "emg_physical_action": emg_physical_action,
    "usc_had_activity": usc_had_activity,
    "jpl_sbdb_orbit_class": lambda: jpl_sbdb_orbit_class(CANDS["jpl_sbdb_orbit_class"]),
    "fndds_food_group": lambda: fndds_food_group(CANDS["fndds_food_group"]),
}


# ------------------------------------------------------------------ main: frozen order, reserves by kind
def build(c):
    P.OUT = prep9.OUT = OUT
    if c["kind"] == "table":
        m = TABLES[c["name"]]()
    elif c["route"] == "hf_image":
        m = hf_images10(c)
    elif c["route"] == "zip_image":
        m = zip_images(c)
    elif c["route"] == "hf_text":
        m = Q.hf_texts_c(c, ["mpnet"])[0]
    elif c["route"] == "uci_text":
        m = pricerunner_category(c)
    else:
        raise ValueError(c["route"])
    return m | {"family": c["family"]}


MAX_BYTES = 20e9   # PREREGISTRATION.md Amendment 2: a set whose frozen-split files exceed 20 GB is unobtainable here
try:
    HF_SIZE = {n: v.get("bytes", 0) for n, v in json.load(open(os.path.join(HERE, "hf_files.json"))).items()}
except Exception:  # noqa: BLE001
    HF_SIZE = {}


def main(only_kind=None):
    order = json.load(open(os.path.join(HERE, "order.json")))
    man_f = os.path.join(OUT, "manifest.json")
    man = json.load(open(man_f)) if os.path.exists(man_f) else []
    fail_f = os.path.join(OUT, "failed.txt")
    for kind in ("table", "text", "image"):
        if only_kind and kind != only_kind:
            continue
        queue = [n for n in order["test10"] if CANDS[n]["kind"] == kind] + [n for n in order["reserves"] if CANDS[n]["kind"] == kind]
        got = [m for m in man if m["kind"].startswith(kind)]
        prior = open(fail_f).read().split("\n") if os.path.exists(fail_f) else []
        tried = {m["name"] for m in man} | {f.split(":")[0] for f in FAILED + prior if f}   # a restart never retries a failed set
        for name in queue:
            if len(got) >= NEED[kind]:
                break
            if name in tried:
                continue
            c = CANDS[name]
            hb = HF_SIZE.get(name, 0)
            if hb > MAX_BYTES:   # PREREGISTRATION.md Amendment 2: decided from the file listing, before any download
                log(f"FAILED {name}: unobtainable for this test ({hb / 1e9:.1f} GB of files, over the {MAX_BYTES / 1e9:.0f} GB limit)")
                FAILED.append(f"{name}: over the download limit ({hb / 1e9:.1f} GB)")
                open(fail_f, "a").write(f"{name}: over the download limit ({hb / 1e9:.1f} GB; Amendment 2)\n")
                continue
            Q.CUR.update(name=name, family=c["family"])
            log(f"== {name} ({kind}, family {c['family']}, route {c['route']})")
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
                open(fail_f, "a").write(f"{name}: {e!r}\n")
            Q.clear_caches()
        log(f"{kind}: {len(got)} of {NEED[kind]} built")
    log("DONE", len(man), "sets")


# ------------------------------------------------------------------ Mac only: exact Hugging Face file lists
def _api(url):
    with _open(url, timeout=60) as r:
        return json.load(r), r.headers.get("Link")


def _footer(url):
    """parquet footer by two range requests -> pyarrow FileMetaData (no data read)"""
    import struct

    import pyarrow.parquet as pq

    def rng(spec):
        r = _req(url)
        r.add_header("Range", spec)
        with urllib.request.urlopen(r, timeout=60, context=_ssl()) as h:
            return h.read(), h.headers.get("Content-Range")

    tail, cr = rng("bytes=-131072")
    total = int(cr.split("/")[-1]) if cr else len(tail)   # a file smaller than the range comes back whole
    assert tail[-4:] == b"PAR1", url
    n = struct.unpack("<I", tail[-8:-4])[0]
    if n + 8 > len(tail):
        tail, _ = rng(f"bytes={total - n - 8}-{total - 1}")
    return pq.read_metadata(io.BytesIO(b"PAR1" + tail[-8 - n:])), total


RAW = {   # table rows that are raw files in an HF repo (no parquet): data file, label file
    "tiselac_landcover": ["Tiselac_X.npy", "Tiselac_y.npy"],
    "usc_had_activity": ["USCActivity_X.npy", "USCActivity_y.npy"],
    "botswana_hyperspectral": ["Botswana.mat", "Botswana_gt.mat"],
    "hyrank_dioni": ["TrainingSet/Dioni.tif", "TrainingSet/Dioni_GT.tif"],
}


def hf_files():
    """For every HF candidate (test 10 and reserves): the repo's current commit, the exact parquet files of the named
    config / split (all splits, in the dataset's split order, if none is named), checked against the datasets-server
    row counts by reading each file's footer; the repo's own parquet when it matches, else the parquet conversion
    (refs/convert/parquet, pinned to its commit). Notes per set: image storage (embedded bytes or paths), size."""
    import fnmatch
    import re

    kw = {"train": ["train", "training"], "validation": ["validation", "valid", "val", "dev"], "test": ["test", "testing", "eval"]}
    out = {}
    for n, c in CANDS.items():
        if n in RAW:
            repo = c["url"].split("/datasets/")[1].split("/resolve/")[0]
            sha = _api(f"https://huggingface.co/api/datasets/{repo}")[0]["sha"]
            out[n] = {"repo": repo, "rev": sha, "files": RAW[n], "route": "raw",
                      "bytes": sum(_footer_size(hf_url(repo, sha, f)) for f in RAW[n])}
            log(n, "raw", out[n]["bytes"])
            continue
        if not c.get("repo"):
            continue
        repo = c["repo"]
        q = urllib.parse.quote(repo, safe="")
        info, _ = _api(f"https://huggingface.co/api/datasets/{repo}")
        sha = info["sha"]
        conv, _ = _api(f"https://datasets-server.huggingface.co/parquet?dataset={q}")
        cfgs = sorted({f["config"] for f in conv.get("parquet_files", [])})
        cfg = c.get("config") or ("default" if "default" in cfgs else cfgs[0])
        dsi, _ = _api(f"https://datasets-server.huggingface.co/info?dataset={q}&config={urllib.parse.quote(cfg, safe='')}")
        order = list(dsi["dataset_info"]["splits"])
        splits = [c["split"]] if c.get("split") else order
        want = {s: dsi["dataset_info"]["splits"][s]["num_examples"] for s in splits}
        files, url = [], f"https://huggingface.co/api/datasets/{repo}/tree/{sha}?recursive=true"
        while url:
            j, link = _api(url)
            files += [t["path"] for t in j if t.get("type") == "file" and t["path"].endswith(".parquet")]
            m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
            url = m.group(1) if m else None
        card = next((x for x in (info.get("cardData") or {}).get("configs") or [] if x["config_name"] == cfg), None)
        per = {}
        for s in splits:
            if card:
                dfs = card["data_files"]   # a pattern, a list of patterns, a list of {split, path} or {split: path}
                if isinstance(dfs, str) or (isinstance(dfs, list) and dfs and isinstance(dfs[0], str)):
                    dfs = [{"split": "train", "path": dfs}]
                elif isinstance(dfs, dict):
                    dfs = [{"split": k, "path": v} for k, v in dfs.items()]
                pats = [p for df in dfs if df["split"] == s for p in (df["path"] if isinstance(df["path"], list) else [df["path"]])]
                per[s] = sorted(f for f in files if any(fnmatch.fnmatch(f, p) for p in pats))
            elif len(order) == 1:
                per[s] = sorted(files)
            else:
                per[s] = sorted(f for f in files if any(re.search(rf"(^|[-._ 0-9/]){re.escape(k)}([-._ 0-9/]|$)", f) for k in kw.get(s, [s])))
        rev, route = sha, "native"
        try:
            rows = {s: sum(_footer(hf_url(repo, sha, f))[0].num_rows for f in per[s]) for s in splits}
        except Exception as e:  # noqa: BLE001
            rows = {"error": repr(e)}
        if rows != want or not all(per.values()):
            refs, _ = _api(f"https://huggingface.co/api/datasets/{repo}/refs")
            rev = next(r["targetCommit"] for r in refs["converts"] if r["ref"] == "refs/convert/parquet")
            route = "convert"
            per = {s: sorted(urllib.parse.unquote(f["url"].split("refs%2Fconvert%2Fparquet/")[-1])
                             for f in conv["parquet_files"] if f["config"] == cfg and f["split"] == s) for s in splits}
            rows = {s: sum(_footer(hf_url(repo, rev, f))[0].num_rows for f in per[s]) for s in splits}
        assert rows == want, (n, rows, want)
        flist = [f for s in splits for f in per[s]]
        size, img, cols = 0, {}, None
        for f in flist:
            meta, sz = _footer(hf_url(repo, rev, f))
            size += sz
            cols = cols or [x.name for x in meta.schema.to_arrow_schema()]
            for g in range(meta.num_row_groups):
                rg = meta.row_group(g)
                for k in range(rg.num_columns):
                    cc = rg.column(k)
                    if cc.path_in_schema.endswith(".bytes"):
                        st = cc.statistics
                        a = img.setdefault(cc.path_in_schema[:-6], [0, 0])
                        a[0] += cc.num_values
                        a[1] += st.null_count if st is not None and st.has_null_count else 0
        e = {"repo": repo, "rev": rev, "files": flist, "config": cfg, "splits": splits, "rows": sum(rows.values()),
             "route": route, "bytes": size, "columns": cols}
        if img:
            e["image_cols"] = list(img)
            e["image_storage"] = "paths" if all(v[1] >= v[0] for v in img.values()) else "embedded"
        out[n] = e
        log(n, route, len(flist), "files", e["rows"], "rows", f"{size / 1e9:.2f} GB", e.get("image_storage", ""))
    json.dump(out, open(HF_FILES_PATH, "w"), indent=1)
    log(f"wrote {HF_FILES_PATH}: {len(out)} sets")


def _footer_size(url):
    r = _req(url)
    r.add_header("Range", "bytes=0-0")
    with urllib.request.urlopen(r, timeout=60, context=_ssl()) as h:
        return int(h.headers["Content-Range"].split("/")[-1])


if __name__ == "__main__":
    if sys.argv[1:2] == ["hf_files"]:
        hf_files()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)

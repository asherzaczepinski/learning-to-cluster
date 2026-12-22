"""Picker v4 practice data (PLAN.md 2): every set in the PRACTICE half of SPLIT.md, built by test 8's rules
(final8/prep8.py: exact duplicates removed, 20,000 cap, PCA to 16, z-score), embedded three ways:
images CLIP ViT-L/14 (clipL, the test embedding), CLIP ViT-B/32 (clipB), DINOv2-base (dino);
text all-mpnet-base-v2 (mpnet, the test embedding), all-MiniLM-L6-v2 (minilm), e5-base-v2 (e5); tables as is.
Output: practice/<emb>/data/<name>.npz + practice/manifest.json. Runs on the rented GPU. Never touches test-9 sets.

    python prep4.py
"""

import json
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "final8"))
sys.path.insert(0, os.path.join(ROOT, "realpool"))
import prep8 as P  # noqa: E402  (test 8's helpers; its DL folder is reused for downloads)

PR = os.path.join(HERE, "practice")
MAN = os.path.join(PR, "manifest.json")
IMG = ["clipL", "clipB", "dino"]
TXT = ["mpnet", "minilm", "e5"]
_M = {}


def log(*a):
    print(*a, flush=True)


def out_dir(emb):
    d = os.path.join(PR, emb, "data")
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ embedders
def _image_model(emb):
    import torch

    if emb not in _M:
        _M.clear()   # one model on the GPU at a time
        torch.cuda.empty_cache()
        if emb in ("clipL", "clipB"):
            import open_clip

            m, _, pre = open_clip.create_model_and_transforms("ViT-L-14" if emb == "clipL" else "ViT-B-32", pretrained="openai")
            m = m.cuda().eval().half()
            _M[emb] = (lambda b: m.encode_image(b.cuda().half()).float(), pre)
        else:
            from transformers import AutoImageProcessor, AutoModel

            proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            m = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval().half()
            _M[emb] = (lambda b: m(pixel_values=b.cuda().half()).pooler_output.float(),
                       lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0])
    return _M[emb]


def image_feats(emb, blobs, idx):
    import io

    import torch
    from PIL import Image

    from concurrent.futures import ThreadPoolExecutor

    enc, pre = _image_model(emb)

    def one(i):
        im = Image.open(io.BytesIO(blobs[i])) if isinstance(blobs[i], (bytes, bytearray)) else blobs[i]
        return pre(im.convert("RGB"))

    feats = []
    # Dec 21: decoding on one core took ~4 min per 20,000 images per model -> 16 threads (same results, same order)
    with torch.no_grad(), ThreadPoolExecutor(16) as ex:
        for k in range(0, len(idx), 128):   # decode one batch at a time (test 8: all at once ran out of memory)
            batch = list(ex.map(one, idx[k:k + 128]))
            f = enc(torch.stack(batch))
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(feats)


def text_feats(emb, texts):
    from sentence_transformers import SentenceTransformer

    name = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
            "e5": "intfloat/e5-base-v2"}[emb]
    if emb not in _M:
        _M.clear()
        _M[emb] = SentenceTransformer(name, device="cuda")
    if emb == "e5":
        texts = ["query: " + t for t in texts]   # e5's instruction for symmetric tasks
    return _M[emb].encode(list(texts), batch_size=256, normalize_embeddings=True, show_progress_bar=False)


# ------------------------------------------------------------------ test 8's builders, writing every embedding
CUR = {}   # the candidate being built: name, family


def _write(emb, X, y, kind):
    if emb in ("clipL", "mpnet"):   # raw sample (before PCA) for test 9's near-copy check (PLAN.md 6)
        os.makedirs(os.path.join(PR, emb, "raw"), exist_ok=True)
        i = np.random.default_rng(0).permutation(len(X))[:2000]
        np.save(os.path.join(PR, emb, "raw", CUR["name"] + ".npy"), np.asarray(X)[i].astype(np.float16))
    P.OUT = out_dir(emb)
    m = P.finish(CUR["name"], X, y, kind)
    return m | {"emb": emb, "family": CUR["family"]}


def labels_kept(labs, c):
    """candidates.json filters, fixed before the split (PLAN.md candidate decisions): merge_prefix, drop, keep,
    min_count, top_k. -> (indices kept, labels)"""
    from collections import Counter

    labs = list(labs)
    for pre in c.get("merge_prefix", []):
        labs = [pre if str(l).startswith(pre) else l for l in labs]
    ok = [i for i, l in enumerate(labs) if l not in ("None", "nan", "") and l not in c.get("drop", [])]
    if c.get("keep"):
        ok = [i for i in ok if labs[i] in c["keep"]]
    cnt = Counter(labs[i] for i in ok)
    if c.get("min_count"):
        ok = [i for i in ok if cnt[labs[i]] >= c["min_count"]]
    if c.get("top_k"):
        top = {l for l, _ in cnt.most_common(c["top_k"])}
        ok = [i for i in ok if labs[i] in top]
    log(f"  labels kept: {len(ok)} of {len(labs)} rows, {len({labs[i] for i in ok})} groups "
        f"{sorted(Counter(labs[i] for i in ok).items(), key=lambda t: -t[1])[:20]}")
    return ok, labs


def hf_texts_c(c, embs):
    d = P.hf_load(c["repo"], c.get("config"), c.get("split"))
    nm = P.label_names(d, c["label"])
    texts = d[c["text"]]
    ok, labs = labels_kept([str(nm(v)) if v is not None else "None" for v in d[c["label"]]], c)
    ok = [i for i in ok if texts[i] is not None and str(texts[i]).strip()]   # empty texts dropped (decision 3)
    return texts_out(c["name"], [str(texts[i]) for i in ok], [labs[i] for i in ok], embs)


def texts_out(name, texts, labs, embs):
    keep = P.dedup_keys([t.strip() for t in texts])
    log(f"  {name}: {len(texts)} texts, {len(texts) - len(keep)} exact duplicates removed")
    texts, labs = [texts[i] for i in keep], [labs[i] for i in keep]
    idx = P.subset_idx(len(texts))
    y = np.array([labs[i] for i in idx])
    return [_write(e, text_feats(e, [texts[i] for i in idx]), y, f"text ({e})") for e in embs]


def uci_news(c, embs):
    """UCI 359 newsCorpora.csv: tab-separated, no header; ID, TITLE, URL, PUBLISHER, CATEGORY (b/t/e/m), ..."""
    import io
    import zipfile

    import pandas as pd

    z = zipfile.ZipFile(P.fetch(c["url"], "uci359.zip"))
    df = pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith("newsCorpora.csv")))), sep="\t",
                     header=None, quoting=3, usecols=[1, 4], names=["title", "cat"])
    ok, labs = labels_kept(df["cat"].astype(str).tolist(), c)
    return texts_out(c["name"], [str(df["title"].iloc[i]) for i in ok], [labs[i] for i in ok], embs)


def hf_images_c(c, embs):
    """test 8's hf_images with: a named image column, the label filters, and the 30,000-row memory rule (decision 4)."""
    from datasets import Image as HFImage

    d = P.hf_load(c["repo"], c.get("config"), c.get("split"))
    icol = c.get("image") or [k for k, f in d.features.items() if isinstance(f, HFImage)][0]
    nm = P.label_names(d, c["label"])
    ok, labs = labels_kept([str(nm(v)) if v is not None else "None" for v in d[c["label"]]], c)
    if len(ok) > 30000:
        ok = sorted(np.random.default_rng(6).permutation(ok)[:30000].tolist())
    d = d.select(ok).cast_column(icol, HFImage(decode=False))
    col = d[icol]
    blobs = [r["bytes"] if r["bytes"] is not None else open(r["path"], "rb").read() for r in col]
    return images_out(c["name"], blobs, [labs[i] for i in ok], embs)


def images_out(name, blobs, labs, embs):
    import hashlib

    keep = P.dedup_keys([hashlib.sha1(b if isinstance(b, (bytes, bytearray)) else b.tobytes()).hexdigest() for b in blobs])
    log(f"  {name}: {len(blobs)} images, {len(blobs) - len(keep)} exact duplicates removed")
    blobs, labs = [blobs[i] for i in keep], [labs[i] for i in keep]
    idx = P.subset_idx(len(blobs))
    y = np.array([labs[i] for i in idx])
    return [_write(e, image_feats(e, blobs, idx), y, f"image ({e})") for e in embs]


def table_check(name, X):
    """Practice tables: the FIXED leak check (check_table) against the pool; a copy of a pool table adds nothing."""
    import leak_check as lc

    hits = lc.check_table(X, os.path.join(ROOT, "realpool", "cache"))
    log(f"  leak check {name}: {len(hits)} hits {hits[:3]}")
    if hits:
        raise RuntimeError(f"{name}: copy of a pool table")


P.leak_check = table_check


def clear_caches():
    """Free disk between sets (test 8 filled 30 GB): downloaded data go, embedding models stay."""
    import shutil

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    for p in [os.path.expanduser("~/.cache/huggingface/datasets"), P.DL] + [os.path.join(hub, q) for q in
                                                                             (os.listdir(hub) if os.path.isdir(hub) else []) if q.startswith("datasets--")]:
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
    os.makedirs(P.DL, exist_ok=True)


def main():
    split = json.load(open(os.path.join(HERE, "split.json")))
    cands = {c["name"]: c for c in json.load(open(os.path.join(HERE, "candidates.json")))}
    test9 = set(split["test9"]) | set(split["reserves"])
    man = json.load(open(MAN)) if os.path.exists(MAN) else []
    done = {m["name"] for m in man}
    for name in split["practice"]:
        assert name not in test9, name
        if name in done:
            continue
        c = cands[name]
        if c["kind"] == "table":   # decision 5: practice tables are not built
            continue
        CUR.update(name=name, family=c["family"])
        log(f"== {name} ({c['kind']}, family {c['family']})")
        try:
            man += build(c)
            json.dump(man, open(MAN, "w"), indent=1)
        except Exception as e:  # noqa: BLE001
            log(f"FAILED {name}: {e!r}")
            traceback.print_exc()
        clear_caches()
    log(f"DONE: {len({m['name'] for m in man})} practice sets, {len(man)} embeddings")


def build(c, embs=None):
    """A candidate's route (candidates.json). embs: the embeddings to write (default: all three of its kind)."""
    if c["route"] == "hf_image":
        return hf_images_c(c, embs or IMG)
    if c["route"] == "hf_text":
        return hf_texts_c(c, embs or TXT)
    if c["route"] == "uci_news":
        return uci_news(c, embs or TXT)
    raise ValueError(c["route"])


if __name__ == "__main__":
    main()

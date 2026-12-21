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

    enc, pre = _image_model(emb)
    feats = []
    with torch.no_grad():
        for k in range(0, len(idx), 128):   # decode one batch at a time (test 8: all at once ran out of memory)
            batch = []
            for i in idx[k:k + 128]:
                im = Image.open(io.BytesIO(blobs[i])) if isinstance(blobs[i], (bytes, bytearray)) else blobs[i]
                batch.append(pre(im.convert("RGB")))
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
    P.OUT = out_dir(emb)
    m = P.finish(CUR["name"], X, y, kind)
    return m | {"emb": emb, "family": CUR["family"]}


def embed_images(name, blobs, labs):
    import hashlib

    keep = P.dedup_keys([hashlib.sha1(b if isinstance(b, (bytes, bytearray)) else b.tobytes()).hexdigest() for b in blobs])
    log(f"  {name}: {len(blobs)} images, {len(blobs) - len(keep)} exact duplicates removed")
    blobs, labs = [blobs[i] for i in keep], [labs[i] for i in keep]
    idx = P.subset_idx(len(blobs))
    y = np.array([labs[i] for i in idx])
    return [_write(e, image_feats(e, blobs, idx), y, f"image ({e})") for e in IMG]


def hf_texts(name, repo, textcol="text", labcol="label", config=None, split=None, text_of=None):
    d = P.hf_load(repo, config, split)
    labcol = P.col_of(d, labcol, P.LABELS)
    if not text_of:
        textcol = P.col_of(d, textcol, P.TEXTS)
    nm = P.label_names(d, labcol)
    texts = [text_of(r) for r in d] if text_of else [str(t) for t in d[textcol]]
    labs = [str(nm(v)) for v in d[labcol]]
    keep = P.dedup_keys([t.strip() for t in texts])
    log(f"  {name}: {len(texts)} texts, {len(texts) - len(keep)} exact duplicates removed")
    texts, labs = [texts[i] for i in keep], [labs[i] for i in keep]
    idx = P.subset_idx(len(texts))
    y = np.array([labs[i] for i in idx])
    return [_write(e, text_feats(e, [texts[i] for i in idx]), y, f"text ({e})") for e in TXT]


def table_check(name, X):
    """Practice tables: the FIXED leak check (check_table) against the pool; a copy of a pool table adds nothing."""
    import leak_check as lc

    hits = lc.check_table(X, os.path.join(ROOT, "realpool", "cache"))
    log(f"  leak check {name}: {len(hits)} hits {hits[:3]}")
    if hits:
        raise RuntimeError(f"{name}: copy of a pool table")


P.embed_images = embed_images
P.hf_texts = hf_texts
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
        CUR.update(name=name, family=c["family"])
        log(f"== {name} ({c['kind']}, family {c['family']})")
        try:
            got = build(c)
            if isinstance(got, dict):   # tables: one embedding
                got = [got | {"emb": "table", "family": c["family"]}]
            man += got
            json.dump(man, open(MAN, "w"), indent=1)
        except Exception as e:  # noqa: BLE001
            log(f"FAILED {name}: {e!r}")
            traceback.print_exc()
        clear_caches()
    log(f"DONE: {len({m['name'] for m in man})} practice sets, {len(man)} embeddings")


def build(c):
    """A candidate's route (candidates.json): hf_image / hf_text / a table loader in prep4_tables.py."""
    if c["route"] == "hf_image":
        return P.hf_images(c["name"], c["repo"], label=c.get("label", "label"), config=c.get("config"), split=c.get("split"),
                           min_count=c.get("min_count", 0))
    if c["route"] == "hf_text":
        return hf_texts(c["name"], c["repo"], c.get("text", "text"), c.get("label", "label"), config=c.get("config"),
                        split=c.get("split"))
    if c["route"] == "folder_image":
        return P.folder_images(c["name"], c["url"])
    if c["route"] == "table":
        import prep4_tables

        P.OUT = out_dir("table")
        return getattr(prep4_tables, c["name"])(P)
    raise ValueError(c["route"])


if __name__ == "__main__":
    main()

"""Test 9, after data preparation and BEFORE any model run (DEVIATIONS.md 2-3): rebuild the sets that failed on OUR
side, then keep, per kind, the first sets of the frozen order (test 9 list, then reserves) that built.

- gas_home_activity: the loader missed that the readings sit in a zip inside the UCI zip (fixed in prep9.py).
- Images: rows whose image is missing (None) or cannot be decoded are dropped, the same rule as empty texts
  (picker4/PLAN.md candidate decision 3). This rescues cretan_pollen (rows without an image) and ccmt_crop_pest (a
  corrupt file), and rvl_cdip (split-only parquet load did not mark the image column; fixed in prep9.py). Decided before any model ran on test-9 data; nothing here looks at labels or scores.
Sets that end up outside the first NEED of their kind are moved to unused/ (never test data).

    python rescue9.py
"""

import io
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import prep9  # noqa: E402

Q, P = prep9.Q, prep9.P


def decodable(b):
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(b)) if isinstance(b, (bytes, bytearray)) else b
        im.convert("RGB").load()
        return True
    except Exception:  # noqa: BLE001
        return False


def hf_images_clean(c, embs):
    """prep4.hf_images_c with missing / undecodable images dropped (logged)."""
    from datasets import Image as HFImage

    d = P.hf_load(c["repo"], c.get("config"), c.get("split"))
    icol = c.get("image") or [k for k, f in d.features.items() if isinstance(f, HFImage)][0]
    nm = P.label_names(d, c["label"])
    ok, labs = Q.labels_kept([str(nm(v)) if v is not None else "None" for v in d[c["label"]]], c)
    if len(ok) > 30000:
        ok = sorted(np.random.default_rng(6).permutation(ok)[:30000].tolist())
    d = d.select(ok).cast_column(icol, HFImage(decode=False))
    rows = list(d[icol])
    blobs, keep = [], []
    for j, r in enumerate(rows):
        if r is None or (r.get("bytes") is None and not r.get("path")):
            continue
        blobs.append(r["bytes"] if r["bytes"] is not None else open(r["path"], "rb").read())
        keep.append(j)
    with ThreadPoolExecutor(16) as ex:
        good = list(ex.map(decodable, blobs))
    print(f"  {c['name']}: {len(rows)} rows, {len(rows) - len(keep)} without an image, {good.count(False)} undecodable -> dropped", flush=True)
    blobs = [b for b, g in zip(blobs, good) if g]
    labs2 = [labs[ok[j]] for j, g in zip(keep, good) if g]
    return Q.images_out(c["name"], blobs, labs2, embs)


def main():
    split = json.load(open("../picker4/split.json"))
    cands = {c["name"]: c for c in json.load(open("../picker4/candidates.json"))}
    man_f = "data/manifest.json"
    man = {m["name"]: m for m in json.load(open(man_f))}
    redo = ["gas_home_activity", "ccmt_crop_pest", "cretan_pollen", "rvl_cdip", "cnmc_leukemia"]
    for name in redo:
        c = cands[name]
        Q.CUR.update(name=name, family=c["family"])
        print(f"== rebuild {name}", flush=True)
        try:
            if c["kind"] == "table":
                P.OUT = prep9.OUT
                m = getattr(prep9, name)() | {"family": c["family"]}
            else:
                m = hf_images_clean(c, ["clipL"])[0]
            if not 2 <= m["K"] <= 20:
                raise RuntimeError(f"{m['K']} groups, outside 2-20")
            man[name] = m
            print(f"REBUILT {name}: {m}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"STILL FAILED {name}: {e!r} (stays replaced by its reserve)", flush=True)
        Q.clear_caches()
    final, unused = [], []
    for kind in ("table", "text", "image"):
        queue = [n for n in split["test9"] if cands[n]["kind"] == kind] + [n for n in split["reserves"] if cands[n]["kind"] == kind]
        built = [n for n in queue if n in man and os.path.exists(f"data/{n}.npz")]
        final += built[:prep9.NEED[kind]]
        unused += built[prep9.NEED[kind]:]
    os.makedirs("unused", exist_ok=True)
    for n in unused:
        shutil.move(f"data/{n}.npz", f"unused/{n}.npz")
    json.dump([man[n] for n in final], open(man_f, "w"), indent=1)
    print("FINAL", len(final), "sets:", final, "| moved to unused/:", unused, flush=True)
    print("RESCUE DONE", flush=True)


if __name__ == "__main__":
    main()

"""Extract pre/post building crops and footprint masks from xBD into memory-mapped .npy arrays.

Each building is stored once with a wide window (STORE_CONTEXT x its longest bbox side, at least STORE_FLOOR px),
resized to STORE_SIZE. Tighter crops are derived at load time by centre-cropping (see data.py), so the crop
setting can be swept without re-extracting. Pre and post polygons are identical (audit), so both images use
the post polygon's window. Fold assignment comes from configs/pair_splits.csv, made before any crop exists.

Outputs in data/xbd_crops/: pre.npy, post.npy (N,S,S,3 uint8 RGB), mask.npy (N,S,S uint8 0/1), index.parquet
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
XBD = ROOT / "data" / "xbd"
OUT = ROOT / "data" / "xbd_crops"
STORE_SIZE = 128
STORE_CONTEXT = 3.0
STORE_FLOOR = 96
LABELS = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3, "un-classified": -1}
IMG = 1024


def polygons(g):
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon))]


def read_features(split, pair_id):
    d = json.loads((XBD / split / "labels" / f"{pair_id}_post_disaster.json").read_text())
    out = []
    for ft in d["features"]["xy"]:
        g = wkt.loads(ft["wkt"])
        invalid = not g.is_valid
        if invalid:
            g = make_valid(g)
        polys = [p for q in polygons(g) for p in polygons(q)]
        out.append((ft["properties"]["uid"], ft["properties"].get("subtype"), polys, invalid))
    return out


def window(polys):
    x0 = min(p.bounds[0] for p in polys); y0 = min(p.bounds[1] for p in polys)
    x1 = max(p.bounds[2] for p in polys); y1 = max(p.bounds[3] for p in polys)
    side = max(x1 - x0, y1 - y0, 1.0)
    w = int(round(max(STORE_CONTEXT * side, STORE_FLOOR)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(round(cx - w / 2)), int(round(cy - w / 2)), w, side


def crop(img, x, y, w):
    """Window [x, x+w) x [y, y+w), zero-padded outside the image, resized to STORE_SIZE."""
    patch = np.zeros((w, w, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x, 0), max(y, 0), min(x + w, IMG), min(y + w, IMG)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = img[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if w > STORE_SIZE else cv2.INTER_LINEAR
    return cv2.resize(patch, (STORE_SIZE, STORE_SIZE), interpolation=interp)


def mask(polys, x, y, w):
    m = np.zeros((STORE_SIZE, STORE_SIZE), np.uint8)
    s = STORE_SIZE / w
    pts = [np.round((np.asarray(p.exterior.coords) - (x, y)) * s * 16).astype(np.int32) for p in polys]
    cv2.fillPoly(m, pts, 1, lineType=cv2.LINE_8, shift=4)
    return m


def index_pair(args):
    split, pair_id = args
    rows = []
    for uid, sub, polys, invalid in read_features(split, pair_id):
        if not polys:
            rows.append((pair_id, uid, sub, 0, 0, 0, 0.0, 0.0, invalid, True))
            continue
        x, y, w, side = window(polys)
        oob = x < 0 or y < 0 or x + w > IMG or y + w > IMG
        rows.append((pair_id, uid, sub, x, y, w, side, sum(p.area for p in polys), invalid, oob))
    return rows


def extract_pair(args):
    split, pair_id, start = args
    pre = cv2.cvtColor(cv2.imread(str(XBD / split / "images" / f"{pair_id}_pre_disaster.png")), cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(cv2.imread(str(XBD / split / "images" / f"{pair_id}_post_disaster.png")), cv2.COLOR_BGR2RGB)
    a_pre = np.load(OUT / "pre.npy", mmap_mode="r+")
    a_post = np.load(OUT / "post.npy", mmap_mode="r+")
    a_mask = np.load(OUT / "mask.npy", mmap_mode="r+")
    for i, (uid, sub, polys, invalid) in enumerate(read_features(split, pair_id)):
        if not polys:
            continue
        x, y, w, _ = window(polys)
        a_pre[start + i] = crop(pre, x, y, w)
        a_post[start + i] = crop(post, x, y, w)
        a_mask[start + i] = mask(polys, x, y, w)
    a_pre.flush(); a_post.flush(); a_mask.flush()
    return pair_id


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(ROOT / "configs" / "pair_splits.csv")
    jobs = list(zip(splits.official_split, splits.pair_id))
    with Pool(4) as pool:
        per_pair = pool.map(index_pair, jobs, chunksize=32)
    cols = ["pair_id", "uid", "subtype", "win_x", "win_y", "win_px", "side_px", "area_px", "invalid_poly", "oob"]
    idx = pd.DataFrame([r for rows in per_pair for r in rows], columns=cols)
    idx = idx.merge(splits, on="pair_id", how="left")
    idx["label"] = idx.subtype.map(LABELS).fillna(-1).astype(np.int8)
    idx["empty_poly"] = idx.win_px == 0
    idx.insert(0, "row", np.arange(len(idx)))
    n = len(idx)
    print(f"{n} buildings indexed in {time.time() - t0:.0f}s")

    for name, shape in [("pre", (n, STORE_SIZE, STORE_SIZE, 3)), ("post", (n, STORE_SIZE, STORE_SIZE, 3)),
                        ("mask", (n, STORE_SIZE, STORE_SIZE))]:
        np.lib.format.open_memmap(OUT / f"{name}.npy", mode="w+", dtype=np.uint8, shape=shape).flush()

    starts = idx.groupby("pair_id", sort=False).row.min()
    work = [(s, p, int(starts[p])) for s, p in jobs if p in starts.index]
    done = 0
    with Pool(4) as pool:
        for _ in pool.imap_unordered(extract_pair, work, chunksize=8):
            done += 1
            if done % 1000 == 0:
                print(f"{done}/{len(work)} pairs, {time.time() - t0:.0f}s", flush=True)
    meta = dict(store_size=STORE_SIZE, store_context=STORE_CONTEXT, store_floor=STORE_FLOOR, n=n)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    idx.to_parquet(OUT / "index.parquet")
    print(f"done: {n} buildings, {idx.invalid_poly.sum()} repaired polygons, {idx.empty_poly.sum()} empty, "
          f"{idx.oob.sum()} windows padded at the border, labels {idx.label.value_counts().sort_index().to_dict()}, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

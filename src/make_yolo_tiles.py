"""Cut xBD post images into 512x512 tiles for YOLO-seg (same folds as models A and B).

Full 1024 tiles hold up to ~2,300 buildings, and YOLO's label assignment memory grows with that count; 512 tiles
at native resolution cut it roughly 16x without shrinking small buildings. Polygons are clipped to each tile;
a clipped piece is kept if it retains >= 30% of the building's area or >= 64 px^2.

  data/yolo512/building/  1 class (all buildings, including un-classified)
  data/yolo512/damage/    4 damage classes (un-classified omitted)
Empty training tiles are subsampled (10% kept); validation and test keep every tile.
"""
import json
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
XBD = ROOT / "data" / "xbd"
OUT = ROOT / "data" / "yolo512"
TILE = 512
DAMAGE = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}
NAMES = {"building": ["building"], "damage": list(DAMAGE)}
KEEP_EMPTY_TRAIN = 0.10
TEST_FOLD, VAL_FOLD = 3, 4


def polys_of(g):
    if isinstance(g, Polygon):
        return [g] if not g.is_empty else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if not p.is_empty]
    return [q for p in getattr(g, "geoms", []) for q in polys_of(p)]


def line(cls, poly, x0, y0):
    pts = list(poly.exterior.coords)[:-1]
    if len(pts) < 3:
        return None
    return f"{cls} " + " ".join(f"{(x - x0) / TILE:.6f} {(y - y0) / TILE:.6f}" for x, y in pts)


def process(args):
    split, pair_id, part = args
    name = f"{pair_id}_post_disaster"
    feats = json.loads((XBD / split / "labels" / f"{name}.json").read_text())["features"]["xy"]
    blds = []
    for ft in feats:
        g = wkt.loads(ft["wkt"])
        if not g.is_valid:
            g = make_valid(g)
        blds.append((g, ft["properties"].get("subtype")))
    img = cv2.imread(str(XBD / split / "images" / f"{name}.png"))
    rng = np.random.default_rng(zlib.crc32(pair_id.encode()))
    written = 0
    for ty in (0, TILE):
        for tx in (0, TILE):
            cell = box(tx, ty, tx + TILE, ty + TILE)
            lines = {"building": [], "damage": []}
            for g, sub in blds:
                if not g.intersects(cell):
                    continue
                for piece in polys_of(g.intersection(cell)):
                    if piece.area < 64 and piece.area < 0.3 * g.area:
                        continue
                    l_b = line(0, piece, tx, ty)
                    if l_b:
                        lines["building"].append(l_b)
                        if sub in DAMAGE:
                            lines["damage"].append(line(DAMAGE[sub], piece, tx, ty))
            if not lines["building"] and part == "train" and rng.random() > KEEP_EMPTY_TRAIN:
                continue
            stem = f"{name}_{tx // TILE}{ty // TILE}"
            tile = img[ty:ty + TILE, tx:tx + TILE]
            for task in NAMES:
                cv2.imwrite(str(OUT / task / "images" / part / f"{stem}.png"), tile)
                (OUT / task / "labels" / part / f"{stem}.txt").write_text(
                    "\n".join(lines[task]) + ("\n" if lines[task] else ""))
            written += 1
    return part, written


def main():
    pairs = pd.read_csv(ROOT / "configs" / "pair_splits.csv")
    part = lambda f: "test" if f == TEST_FOLD else "val" if f == VAL_FOLD else "train"
    for task in NAMES:
        for s in ("train", "val", "test"):
            (OUT / task / "images" / s).mkdir(parents=True, exist_ok=True)
            (OUT / task / "labels" / s).mkdir(parents=True, exist_ok=True)
    jobs = [(r.official_split, r.pair_id, part(r.fold)) for r in pairs.itertuples()]
    totals = {}
    with Pool(4) as pool:
        for p, n in pool.imap_unordered(process, jobs, chunksize=16):
            totals[p] = totals.get(p, 0) + n
    for task, names in NAMES.items():
        (OUT / f"{task}.yaml").write_text(
            f"path: {OUT / task}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    print("tiles written:", totals)


if __name__ == "__main__":
    main()

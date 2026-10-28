"""Rasterise xBD label polygons into xView2-format target masks.

Convention of the official targets/ PNGs (verified against train): pre mask 1 = building (all buildings);
post mask 1-4 = no/minor/major/destroyed, 0 = background and un-classified buildings.
tier3 ships without targets, so this script writes data/xbd/tier3/targets/. Run with --check to compare its
rasterisation against the official train targets first.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
XBD = ROOT / "data" / "xbd"
DAMAGE = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}


def polygons(g):
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [q for p in getattr(g, "geoms", []) for q in polygons(p)]


def rasterise(label_path: Path) -> np.ndarray:
    d = json.loads(label_path.read_text())
    post = "_post_disaster" in label_path.name
    m = np.zeros((1024, 1024), np.uint8)
    for ft in d["features"]["xy"]:
        value = DAMAGE.get(ft["properties"].get("subtype"), 0) if post else 1
        if value == 0:
            continue
        g = wkt.loads(ft["wkt"])
        if not g.is_valid:
            g = make_valid(g)
        for p in polygons(g):
            pts = np.round(np.asarray(p.exterior.coords) * 16).astype(np.int32)
            cv2.fillPoly(m, [pts], int(value), lineType=cv2.LINE_8, shift=4)
    return m


def write(label_path: Path):
    out = label_path.parent.parent / "targets" / f"{label_path.stem}_target.png"
    cv2.imwrite(str(out), rasterise(label_path))


def check(n=200):
    labels = sorted((XBD / "train" / "labels").glob("*.json"))[::max(1, 5598 // n)][:n]
    agree, building_iou = [], []
    for lp in labels:
        ours = rasterise(lp)
        official = cv2.imread(str(XBD / "train" / "targets" / f"{lp.stem}_target.png"), cv2.IMREAD_UNCHANGED)
        agree.append((ours == official).mean())
        a, b = ours > 0, official > 0
        if (a | b).any():
            building_iou.append((a & b).sum() / (a | b).sum())
    print(f"{len(labels)} train masks: pixel agreement mean {np.mean(agree):.4f} min {np.min(agree):.4f}; "
          f"building IoU mean {np.mean(building_iou):.3f} min {np.min(building_iou):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check()
        return
    (XBD / "tier3" / "targets").mkdir(exist_ok=True)
    labels = sorted((XBD / "tier3" / "labels").glob("*.json"))
    with Pool(4) as pool:
        pool.map(write, labels, chunksize=32)
    print(f"wrote {len(labels)} tier3 target masks")


if __name__ == "__main__":
    main()

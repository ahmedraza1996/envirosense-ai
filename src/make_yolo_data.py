"""Convert xBD post-event labels to Ultralytics YOLO-seg datasets, using the same folds as models A and B.

  data/yolo/building/  1 class (every annotated building, including un-classified)  -> building finder
  data/yolo/damage/    4 classes (no/minor/major/destroyed); un-classified polygons are omitted -> direct damage model
Images are symlinks to the xBD post PNGs (no copies). Fold 3 = test, fold 4 = val, others = train by default.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
XBD = ROOT / "data" / "xbd"
OUT = ROOT / "data" / "yolo"
DAMAGE = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}
NAMES = {"building": ["building"], "damage": list(DAMAGE)}
IMG = 1024.0


def main_polygon(text):
    g = wkt.loads(text)
    if not g.is_valid:
        g = make_valid(g)
    if isinstance(g, Polygon):
        return g
    polys = [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon))]
    polys = [q for p in polys for q in (p.geoms if isinstance(p, MultiPolygon) else [p])]
    return max(polys, key=lambda p: p.area) if polys else None


def line(cls, poly):
    pts = [f"{min(max(x / IMG, 0), 1):.6f} {min(max(y / IMG, 0), 1):.6f}" for x, y in list(poly.exterior.coords)[:-1]]
    return f"{cls} " + " ".join(pts) if len(pts) >= 3 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-fold", type=int, default=3)
    p.add_argument("--val-fold", type=int, default=4)
    a = p.parse_args()
    pairs = pd.read_csv(ROOT / "configs" / "pair_splits.csv")
    part = lambda f: "test" if f == a.test_fold else "val" if f == a.val_fold else "train"
    counts = {}
    for task in NAMES:
        for s in ("train", "val", "test"):
            (OUT / task / "images" / s).mkdir(parents=True, exist_ok=True)
            (OUT / task / "labels" / s).mkdir(parents=True, exist_ok=True)
    for r in pairs.itertuples():
        s = part(r.fold)
        name = f"{r.pair_id}_post_disaster"
        feats = json.loads((XBD / r.official_split / "labels" / f"{name}.json").read_text())["features"]["xy"]
        lines = {"building": [], "damage": []}
        for ft in feats:
            poly = main_polygon(ft["wkt"])
            if poly is None:
                continue
            lines["building"].append(line(0, poly))
            sub = ft["properties"].get("subtype")
            if sub in DAMAGE:
                lines["damage"].append(line(DAMAGE[sub], poly))
        for task, ls in lines.items():
            img_link = OUT / task / "images" / s / f"{name}.png"
            if not img_link.exists():
                img_link.symlink_to(XBD / r.official_split / "images" / f"{name}.png")
            (OUT / task / "labels" / s / f"{name}.txt").write_text("\n".join(l for l in ls if l) + ("\n" if ls else ""))
            counts[(task, s)] = counts.get((task, s), 0) + 1
    for task, names in NAMES.items():
        (OUT / f"{task}.yaml").write_text(
            f"path: {OUT / task}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    print({f"{t}/{s}": n for (t, s), n in sorted(counts.items())})


if __name__ == "__main__":
    main()

"""Audit the extracted xBD release (Phase 1): inventory, label distribution, pre/post matching, polygon sanity.

Reads data/xbd/{train,tier3,test,hold}/{images,labels}. Writes:
  data/xbd/_meta/buildings.parquet, images.parquet   full per-building / per-image tables (not in git)
  reports/audit/*.csv                                 small summary tables (in git)
Only PNG headers are read, never pixel data.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image
from shapely import wkt

ROOT = Path(__file__).resolve().parents[1]
XBD = ROOT / "data" / "xbd"
META = XBD / "_meta"
OUT = ROOT / "reports" / "audit"
SPLITS = ["train", "tier3", "test", "hold"]
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed", "un-classified"]
TINY_PX = 16  # polygon area (px^2) below which a building is effectively invisible


def parse_label(args):
    split, path = args
    d = json.loads(path.read_text())
    m = d["metadata"]
    name = path.stem
    phase = "post" if name.endswith("_post_disaster") else "pre"
    img_path = XBD / split / "images" / f"{name}.png"
    img_w = img_h = None
    if img_path.exists():
        with Image.open(img_path) as im:
            img_w, img_h = im.size
    w, h = m["width"], m["height"]
    img = dict(
        split=split, name=name, event_id=name.rsplit("_", 2)[0], phase=phase,
        disaster=m.get("disaster"), disaster_type=m.get("disaster_type"),
        capture_date=m.get("capture_date"), sensor=m.get("sensor"), gsd=m.get("gsd"),
        off_nadir=m.get("off_nadir_angle"), meta_w=w, meta_h=h, img_w=img_w, img_h=img_h,
        has_image=img_path.exists(), n_xy=len(d["features"]["xy"]), n_lnglat=len(d["features"]["lng_lat"]),
    )
    rows = []
    for ft in d["features"]["xy"]:
        p = ft["properties"]
        valid, area, oob = False, 0.0, True
        try:
            g = wkt.loads(ft["wkt"])
            valid, area = bool(g.is_valid), float(g.area)
            x0, y0, x1, y1 = g.bounds
            oob = x0 < 0 or y0 < 0 or x1 > w or y1 > h
        except Exception:
            pass
        rows.append(dict(
            split=split, name=name, event_id=img["event_id"], phase=phase, uid=p.get("uid"),
            feature_type=p.get("feature_type"), subtype=p.get("subtype"), area_px=area, valid=valid, oob=oob,
        ))
    return img, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p) for s in SPLITS for p in sorted((XBD / s / "labels").glob("*.json"))]
    print(f"{len(jobs)} label files")
    with Pool(4) as pool:
        results = pool.map(parse_label, jobs, chunksize=64)
    images = pd.DataFrame([r[0] for r in results])
    blds = pd.DataFrame([row for r in results for row in r[1]])
    images.to_parquet(META / "images.parquet")
    blds.to_parquet(META / "buildings.parquet")

    # --- per split inventory
    post = blds[blds.phase == "post"]
    counts = post.pivot_table(index="split", columns="subtype", values="uid", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=CLASSES, fill_value=0)
    inv = images.groupby("split").agg(
        label_files=("name", "size"), pre=("phase", lambda s: (s == "pre").sum()),
        post=("phase", lambda s: (s == "post").sum()), missing_png=("has_image", lambda s: (~s).sum()),
    ).join(counts).reindex(SPLITS)
    inv["post_buildings"] = counts.sum(axis=1)
    inv["pre_buildings"] = blds[blds.phase == "pre"].groupby("split").size()
    inv.to_csv(OUT / "splits.csv")
    print(inv.to_string())

    # --- events x split
    ev = images[images.phase == "post"].groupby(["disaster", "disaster_type", "split"]).agg(
        pairs=("name", "size"), gsd_mean=("gsd", "mean"), off_nadir_mean=("off_nadir", "mean"),
    ).reset_index()
    ec = post.merge(images[["name", "disaster", "disaster_type"]], on="name").pivot_table(
        index=["disaster", "disaster_type", "split"], columns="subtype", values="uid", aggfunc="count", fill_value=0
    ).reindex(columns=CLASSES, fill_value=0).reset_index()
    ev = ev.merge(ec, on=["disaster", "disaster_type", "split"], how="outer").fillna(0)
    ev.to_csv(OUT / "events.csv", index=False)
    wide = ev.pivot_table(index="disaster", columns="split", values="pairs", aggfunc="sum", fill_value=0)
    wide = wide.reindex(columns=SPLITS, fill_value=0)
    wide.to_csv(OUT / "event_by_split_pairs.csv")
    print(wide.to_string())

    # --- pairing and uid matching
    pairs = images.pivot_table(index=["split", "event_id"], columns="phase", values="n_xy", aggfunc="first")
    pairs.columns = ["n_post", "n_pre"] if list(pairs.columns) == ["post", "pre"] else list(pairs.columns)
    uid_sets = blds.groupby(["split", "event_id", "phase"]).uid.agg(set).unstack("phase")
    mism = []
    for (s, e), row in uid_sets.iterrows():
        a = row.get("pre") if isinstance(row.get("pre"), set) else set()
        b = row.get("post") if isinstance(row.get("post"), set) else set()
        mism.append(dict(split=s, event_id=e, pre=len(a), post=len(b), common=len(a & b), only_pre=len(a - b), only_post=len(b - a)))
    mism = pd.DataFrame(mism)
    mism.to_csv(OUT / "pair_uid_matching.csv", index=False)

    # --- issues
    n_pairs_one_sided = int(pairs.isna().any(axis=1).sum()) if len(pairs) else 0
    size_bad = images[images.has_image & ((images.img_w != images.meta_w) | (images.img_h != images.meta_h))]
    issues = {
        "label_files_total": len(images),
        "pairs_missing_a_phase": n_pairs_one_sided,
        "images_missing_png": int((~images.has_image).sum()),
        "png_size_differs_from_metadata": len(size_bad),
        "xy_vs_lnglat_feature_count_differs": int((images.n_xy != images.n_lnglat).sum()),
        "buildings_total": len(blds),
        "non_building_features": int((blds.feature_type != "building").sum()),
        "invalid_polygons": int((~blds.valid).sum()),
        "polygons_out_of_image_bounds": int(blds.oob.sum()),
        f"tiny_polygons_lt_{TINY_PX}px2": int((blds.area_px < TINY_PX).sum()),
        "post_unclassified": int((post.subtype == "un-classified").sum()),
        "post_missing_subtype": int(post.subtype.isna().sum()),
        "pairs_with_uid_mismatch": int(((mism.only_pre > 0) | (mism.only_post > 0)).sum()),
        "pairs_with_zero_common_uids": int((mism.common == 0).sum()),
    }
    pd.Series(issues, name="count").to_csv(OUT / "issues.csv")
    print(pd.Series(issues, name="count").to_string())

    # --- polygon size and imagery stats
    stats = blds[blds.phase == "post"].groupby("split").area_px.describe(percentiles=[0.01, 0.1, 0.5, 0.9])
    stats.to_csv(OUT / "polygon_area_px.csv")
    print(stats.round(1).to_string())
    img_stats = images.groupby("split").agg(
        gsd_min=("gsd", "min"), gsd_max=("gsd", "max"), nadir_max=("off_nadir", "max"),
        date_min=("capture_date", "min"), date_max=("capture_date", "max"),
        sizes=("img_w", lambda s: sorted(s.dropna().unique().tolist())),
    )
    img_stats.to_csv(OUT / "imagery.csv")
    print(img_stats.to_string())


if __name__ == "__main__":
    main()

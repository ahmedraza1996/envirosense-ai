# xBD data audit (Phase 1)

Run on 2026-10-25 with `src/audit_xbd.py` over the challenge release (train, tier3, test, hold) plus the
official geotransforms file. All archives matched the SHA1 hashes in `configs/xbd_sha1.txt`.
Tables: `reports/audit/*.csv`. Full per-building table: `data/xbd/_meta/buildings.parquet` (not in git).

## Inventory

| split | pairs | post buildings | no-damage | minor | major | destroyed | un-classified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2,799 | 162,787 | 117,426 | 14,980 | 14,161 | 13,227 | 2,993 |
| tier3 | 6,369 | 153,327 | 116,209 | 10,744 | 7,288 | 10,335 | 8,751 |
| test | 933 | 54,862 | 41,427 | 4,798 | 3,850 | 3,775 | 1,012 |
| hold | 933 | 54,392 | 37,971 | 6,338 | 4,605 | 4,223 | 1,255 |
| **total** | **11,034** | **425,368** | 313,033 | 36,860 | 29,904 | 31,560 | 14,011 |

- 22,068 images, all 1024 x 1024. Test and hold include labels.
- 850,736 annotations in the paper = 425,368 buildings counted once in the pre image and once in the post image.
- Class balance among classified buildings: 76.1% no-damage, 9.0% minor, 7.3% major, 7.7% destroyed.
- 14,011 post buildings (3.3%) are `un-classified`; they must be masked, never mapped to no-damage.

## Events and splits

19 events. **Train, test and hold share the same 10 events** (guatemala-volcano, hurricane-florence/harvey/matthew/michael,
mexico-earthquake, midwest-flooding, palu-tsunami, santa-rosa-wildfire, socal-fire), so the official test/hold
partitions are not unseen-event tests. **tier3 holds 9 other events**
(joplin-tornado, lower-puna-volcano, moore-tornado, nepal-flooding, pinery-bushfire, portugal-wildfire, sunda-tsunami,
tuscaloosa-tornado, woolsey-fire). Fires dominate tier3 (4,592 of 6,369 pairs). Only one earthquake event exists (mexico, 193 pairs).
`reports/audit/event_by_split_pairs.csv` has the full table.

## Integrity

No missing PNGs, no size mismatches against metadata, equal xy and lng_lat feature counts, identical pre/post
building-ID sets in all 11,034 pairs, no non-building features, no polygons under 16 px^2.
Issues: 80 invalid polygons (0.009%), 5,772 polygons crossing the image border (0.68%).

## Building size (post, px^2)

Median 650 (about 25 x 25 px), 10th percentile 134 (about 12 x 12), 90th percentile 1,920 (about 44 x 44), maximum 398,011.
Crops need context padding and a fixed output size; border polygons need clipping or padding.

## Georeferencing (needs a decision before the map overlay or the OSM-footprint experiment)

- `xview_geotransforms.json` covers all 22,068 images. Pixel size 0.39 to 0.50 m. The label `gsd` field (1.2 to 3.1 m) is not the PNG pixel size.
- Within each label file, `lng_lat` is an exact affine function of the pixel polygons (max residual under 1 cm), including a small rotation.
- That per-label mapping **disagrees with the geotransforms file**: in 14 sampled images the pixel scale differs by 0 to 12%, the
  origin by 0.3 to 12.6 m (median about 9 m), and the geotransform has no rotation. A typical building is about 11 m across.
- Which source is correct is unresolved. Resolve it with an independent check (OSM footprints over the imagery) before relying on either.
- Track A (pixel polygons) is unaffected, because training uses the pixel `xy` polygons.

## Decisions this implies

1. Mask `un-classified` in training and evaluation; keep model IDs 0-3.
2. Keep the official partitions for benchmark reporting, and build a separate event-grouped protocol (hold out whole events across disaster types).
3. Crop design: bounding box plus context, padded to a square, resized to a fixed size (96 to 128 px candidates); repair or drop the 80 invalid polygons.
4. Defer georeferencing choices until the OSM alignment check.

# Guatemala Volcano (00000012): from the raw xBD files to metadata.json

xBD split **hold**, tile `guatemala-volcano_00000012`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `guatemala-volcano_00000012_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW03_VNIR, 2018-02-05) and `features` (the 33 building outlines, in `lng_lat` and in pixel `xy`) |
| `guatemala-volcano_00000012_post_disaster.json` | label file of the after image: `metadata` (WORLDVIEW03_VNIR, 2018-06-22) and the same buildings, each with its damage class (no-damage 33) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Guatemala Volcano (00000012) | Guatemala Volcano (00000012) | `guatemala-volcano_00000012_post_disaster.json` → `metadata.disaster` = `guatemala-volcano`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | volcano | volcano | `…_post_disaster.json` → `metadata.disaster_type` = `volcano` | mapped to the app's hazard list |
| `event_date` | 2018-06-22 | 2018-06-22 | `…_post_disaster.json` → `metadata.capture_date` = `2018-06-22T16:55:40.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2018-02-05 | 2018-02-05 | `…_pre_disaster.json` → `metadata.capture_date` = `2018-02-05T17:10:18.000Z` | date part |
| `source_tile` | guatemala-volcano_00000012 | guatemala-volcano_00000012 | `metadata.img_name` = `guatemala-volcano_00000012_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -90.80885796826026 | -90.80885796826026 | `geotransforms.json` → `guatemala-volcano_00000012_pre_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[0] |
| `before_corners.south` | 14.359712664001005 | 14.359712664001005 | `geotransforms.json` → `guatemala-volcano_00000012_pre_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -90.8042622646251 | -90.8042622646251 | `geotransforms.json` → `guatemala-volcano_00000012_pre_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 14.364308367636164 | 14.364308367636164 | `geotransforms.json` → `guatemala-volcano_00000012_pre_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[3] |
| `after_corners.west` | -90.80885796826026 | -90.80885796826026 | `geotransforms.json` → `guatemala-volcano_00000012_post_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[0] |
| `after_corners.south` | 14.359712664001005 | 14.359712664001005 | `geotransforms.json` → `guatemala-volcano_00000012_post_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -90.8042622646251 | -90.8042622646251 | `geotransforms.json` → `guatemala-volcano_00000012_post_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 14.364308367636164 | 14.364308367636164 | `geotransforms.json` → `guatemala-volcano_00000012_post_disaster.png` = `[-90.80885796826026, 4.487991831209529e-06, 0.0, 14.364308367636164, 0.0, -4.487991831209529e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

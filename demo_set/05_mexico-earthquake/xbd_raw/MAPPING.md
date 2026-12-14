# Mexico Earthquake (00000073): from the raw xBD files to metadata.json

xBD split **hold**, tile `mexico-earthquake_00000073`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `mexico-earthquake_00000073_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW03_VNIR, 2017-01-04) and `features` (the 147 building outlines, in `lng_lat` and in pixel `xy`) |
| `mexico-earthquake_00000073_post_disaster.json` | label file of the after image: `metadata` (WORLDVIEW02, 2017-09-20) and the same buildings, each with its damage class (no-damage 142, minor-damage 3, major-damage 2) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Mexico Earthquake (00000073) | Mexico Earthquake (00000073) | `mexico-earthquake_00000073_post_disaster.json` → `metadata.disaster` = `mexico-earthquake`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | earthquake | earthquake | `…_post_disaster.json` → `metadata.disaster_type` = `earthquake` | mapped to the app's hazard list |
| `event_date` | 2017-09-20 | 2017-09-20 | `…_post_disaster.json` → `metadata.capture_date` = `2017-09-20T17:46:11.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2017-01-04 | 2017-01-04 | `…_pre_disaster.json` → `metadata.capture_date` = `2017-01-04T17:31:25.156Z` | date part |
| `source_tile` | mexico-earthquake_00000073 | mexico-earthquake_00000073 | `metadata.img_name` = `mexico-earthquake_00000073_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -99.2097495317774 | -99.2097495317774 | `geotransforms.json` → `mexico-earthquake_00000073_pre_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[0] |
| `before_corners.south` | 19.32688179096618 | 19.32688179096618 | `geotransforms.json` → `mexico-earthquake_00000073_pre_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -99.2051469550882 | -99.2051469550882 | `geotransforms.json` → `mexico-earthquake_00000073_pre_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 19.33148436765538 | 19.33148436765538 | `geotransforms.json` → `mexico-earthquake_00000073_pre_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[3] |
| `after_corners.west` | -99.2097495317774 | -99.2097495317774 | `geotransforms.json` → `mexico-earthquake_00000073_post_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[0] |
| `after_corners.south` | 19.32688179096618 | 19.32688179096618 | `geotransforms.json` → `mexico-earthquake_00000073_post_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -99.2051469550882 | -99.2051469550882 | `geotransforms.json` → `mexico-earthquake_00000073_post_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 19.33148436765538 | 19.33148436765538 | `geotransforms.json` → `mexico-earthquake_00000073_post_disaster.png` = `[-99.2097495317774, 4.494703798049803e-06, 0.0, 19.33148436765538, 0.0, -4.494703798049803e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

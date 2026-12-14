# Midwest Flooding (00000266): from the raw xBD files to metadata.json

xBD split **hold**, tile `midwest-flooding_00000266`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `midwest-flooding_00000266_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW02, 2019-01-26) and `features` (the 20 building outlines, in `lng_lat` and in pixel `xy`) |
| `midwest-flooding_00000266_post_disaster.json` | label file of the after image: `metadata` (WORLDVIEW03_VNIR, 2019-05-30) and the same buildings, each with its damage class (destroyed 15, major-damage 4, minor-damage 1) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Midwest Flooding (00000266) | Midwest Flooding (00000266) | `midwest-flooding_00000266_post_disaster.json` → `metadata.disaster` = `midwest-flooding`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | flooding | flooding | `…_post_disaster.json` → `metadata.disaster_type` = `flooding` | mapped to the app's hazard list |
| `event_date` | 2019-05-30 | 2019-05-30 | `…_post_disaster.json` → `metadata.capture_date` = `2019-05-30T17:35:04.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2019-01-26 | 2019-01-26 | `…_pre_disaster.json` → `metadata.capture_date` = `2019-01-26T17:16:23.000Z` | date part |
| `source_tile` | midwest-flooding_00000266 | midwest-flooding_00000266 | `metadata.img_name` = `midwest-flooding_00000266_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -96.3399585226813 | -96.3399585226813 | `geotransforms.json` → `midwest-flooding_00000266_pre_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[0] |
| `before_corners.south` | 36.16886210326522 | 36.16886210326522 | `geotransforms.json` → `midwest-flooding_00000266_pre_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -96.33528817829438 | -96.33528817829438 | `geotransforms.json` → `midwest-flooding_00000266_pre_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 36.17353244765214 | 36.17353244765214 | `geotransforms.json` → `midwest-flooding_00000266_pre_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[3] |
| `after_corners.west` | -96.3399585226813 | -96.3399585226813 | `geotransforms.json` → `midwest-flooding_00000266_post_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[0] |
| `after_corners.south` | 36.16886210326522 | 36.16886210326522 | `geotransforms.json` → `midwest-flooding_00000266_post_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -96.33528817829438 | -96.33528817829438 | `geotransforms.json` → `midwest-flooding_00000266_post_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 36.17353244765214 | 36.17353244765214 | `geotransforms.json` → `midwest-flooding_00000266_post_disaster.png` = `[-96.3399585226813, 4.560883190356758e-06, 0.0, 36.17353244765214, 0.0, -4.560883190356758e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

# Hurricane Harvey (00000198): from the raw xBD files to metadata.json

xBD split **hold**, tile `hurricane-harvey_00000198`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `hurricane-harvey_00000198_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW02, 2017-02-16) and `features` (the 210 building outlines, in `lng_lat` and in pixel `xy`) |
| `hurricane-harvey_00000198_post_disaster.json` | label file of the after image: `metadata` (GEOEYE01, 2017-08-31) and the same buildings, each with its damage class (major-damage 206, destroyed 4) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Hurricane Harvey (00000198) | Hurricane Harvey (00000198) | `hurricane-harvey_00000198_post_disaster.json` → `metadata.disaster` = `hurricane-harvey`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | flooding | flooding | `…_post_disaster.json` → `metadata.disaster_type` = `flooding` | mapped to the app's hazard list |
| `event_date` | 2017-08-31 | 2017-08-31 | `…_post_disaster.json` → `metadata.capture_date` = `2017-08-31T17:38:50.685Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2017-02-16 | 2017-02-16 | `…_pre_disaster.json` → `metadata.capture_date` = `2017-02-16T17:11:58.000Z` | date part |
| `source_tile` | hurricane-harvey_00000198 | hurricane-harvey_00000198 | `metadata.img_name` = `hurricane-harvey_00000198_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -95.64054299384038 | -95.64054299384038 | `geotransforms.json` → `hurricane-harvey_00000198_pre_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[0] |
| `before_corners.south` | 29.77026321884173 | 29.77026321884173 | `geotransforms.json` → `hurricane-harvey_00000198_pre_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -95.63588964694364 | -95.63588964694364 | `geotransforms.json` → `hurricane-harvey_00000198_pre_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 29.774916565738476 | 29.774916565738476 | `geotransforms.json` → `hurricane-harvey_00000198_pre_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[3] |
| `after_corners.west` | -95.64054299384038 | -95.64054299384038 | `geotransforms.json` → `hurricane-harvey_00000198_post_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[0] |
| `after_corners.south` | 29.77026321884173 | 29.77026321884173 | `geotransforms.json` → `hurricane-harvey_00000198_post_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -95.63588964694364 | -95.63588964694364 | `geotransforms.json` → `hurricane-harvey_00000198_post_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 29.774916565738476 | 29.774916565738476 | `geotransforms.json` → `hurricane-harvey_00000198_post_disaster.png` = `[-95.64054299384038, 4.544284078853813e-06, 0.0, 29.774916565738476, 0.0, -4.544284078853813e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

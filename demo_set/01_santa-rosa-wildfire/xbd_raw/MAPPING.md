# Santa Rosa Wildfire (00000157): from the raw xBD files to metadata.json

xBD split **hold**, tile `santa-rosa-wildfire_00000157`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `santa-rosa-wildfire_00000157_pre_disaster.json` | label file of the before image: `metadata` (GEOEYE01, 2017-06-21) and `features` (the 271 building outlines, in `lng_lat` and in pixel `xy`) |
| `santa-rosa-wildfire_00000157_post_disaster.json` | label file of the after image: `metadata` (GEOEYE01, 2017-10-11) and the same buildings, each with its damage class (destroyed 271) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Santa Rosa Wildfire (00000157) | Santa Rosa Wildfire (00000157) | `santa-rosa-wildfire_00000157_post_disaster.json` → `metadata.disaster` = `santa-rosa-wildfire`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | fire | fire | `…_post_disaster.json` → `metadata.disaster_type` = `fire` | mapped to the app's hazard list |
| `event_date` | 2017-10-11 | 2017-10-11 | `…_post_disaster.json` → `metadata.capture_date` = `2017-10-11T19:19:41.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2017-06-21 | 2017-06-21 | `…_pre_disaster.json` → `metadata.capture_date` = `2017-06-21T19:09:01.000Z` | date part |
| `source_tile` | santa-rosa-wildfire_00000157 | santa-rosa-wildfire_00000157 | `metadata.img_name` = `santa-rosa-wildfire_00000157_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -122.7517120890201 | -122.7517120890201 | `geotransforms.json` → `santa-rosa-wildfire_00000157_pre_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[0] |
| `before_corners.south` | 38.474964173077815 | 38.474964173077815 | `geotransforms.json` → `santa-rosa-wildfire_00000157_pre_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -122.74698516103935 | -122.74698516103935 | `geotransforms.json` → `santa-rosa-wildfire_00000157_pre_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 38.47969110105857 | 38.47969110105857 | `geotransforms.json` → `santa-rosa-wildfire_00000157_pre_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[3] |
| `after_corners.west` | -122.7517120890201 | -122.7517120890201 | `geotransforms.json` → `santa-rosa-wildfire_00000157_post_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[0] |
| `after_corners.south` | 38.474964173077815 | 38.474964173077815 | `geotransforms.json` → `santa-rosa-wildfire_00000157_post_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -122.74698516103935 | -122.74698516103935 | `geotransforms.json` → `santa-rosa-wildfire_00000157_post_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 38.47969110105857 | 38.47969110105857 | `geotransforms.json` → `santa-rosa-wildfire_00000157_post_disaster.png` = `[-122.7517120890201, 4.616140606204651e-06, 0.0, 38.47969110105857, 0.0, -4.616140606204651e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

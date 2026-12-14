# Hurricane Michael (00000317): from the raw xBD files to metadata.json

xBD split **hold**, tile `hurricane-michael_00000317`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `hurricane-michael_00000317_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW02, 2017-11-29) and `features` (the 186 building outlines, in `lng_lat` and in pixel `xy`) |
| `hurricane-michael_00000317_post_disaster.json` | label file of the after image: `metadata` (GEOEYE01, 2018-10-13) and the same buildings, each with its damage class (major-damage 63, no-damage 55, minor-damage 46, destroyed 15, un-classified 7) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Hurricane Michael (00000317) | Hurricane Michael (00000317) | `hurricane-michael_00000317_post_disaster.json` → `metadata.disaster` = `hurricane-michael`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | wind | wind | `…_post_disaster.json` → `metadata.disaster_type` = `wind` | mapped to the app's hazard list |
| `event_date` | 2018-10-13 | 2018-10-13 | `…_post_disaster.json` → `metadata.capture_date` = `2018-10-13T16:48:15.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2017-11-29 | 2017-11-29 | `…_pre_disaster.json` → `metadata.capture_date` = `2017-11-29T16:28:19.000Z` | date part |
| `source_tile` | hurricane-michael_00000317 | hurricane-michael_00000317 | `metadata.img_name` = `hurricane-michael_00000317_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -85.61518158283776 | -85.61518158283776 | `geotransforms.json` → `hurricane-michael_00000317_pre_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[0] |
| `before_corners.south` | 30.152359291331468 | 30.152359291331468 | `geotransforms.json` → `hurricane-michael_00000317_pre_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -85.61054927490684 | -85.61054927490684 | `geotransforms.json` → `hurricane-michael_00000317_pre_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 30.156991599262394 | 30.156991599262394 | `geotransforms.json` → `hurricane-michael_00000317_pre_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[3] |
| `after_corners.west` | -85.61518158283776 | -85.61518158283776 | `geotransforms.json` → `hurricane-michael_00000317_post_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[0] |
| `after_corners.south` | 30.152359291331468 | 30.152359291331468 | `geotransforms.json` → `hurricane-michael_00000317_post_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -85.61054927490684 | -85.61054927490684 | `geotransforms.json` → `hurricane-michael_00000317_post_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 30.156991599262394 | 30.156991599262394 | `geotransforms.json` → `hurricane-michael_00000317_post_disaster.png` = `[-85.61518158283776, 4.523738213794798e-06, 0.0, 30.156991599262394, 0.0, -4.523738213794798e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

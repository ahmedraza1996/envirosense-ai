# Socal Fire (00001014): from the raw xBD files to metadata.json

xBD split **hold**, tile `socal-fire_00001014`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `socal-fire_00001014_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW02, 2018-10-23) and `features` (the 84 building outlines, in `lng_lat` and in pixel `xy`) |
| `socal-fire_00001014_post_disaster.json` | label file of the after image: `metadata` (WORLDVIEW02, 2018-11-14) and the same buildings, each with its damage class (destroyed 70, no-damage 14) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Socal Fire (00001014) | Socal Fire (00001014) | `socal-fire_00001014_post_disaster.json` → `metadata.disaster` = `socal-fire`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | fire | fire | `…_post_disaster.json` → `metadata.disaster_type` = `fire` | mapped to the app's hazard list |
| `event_date` | 2018-11-14 | 2018-11-14 | `…_post_disaster.json` → `metadata.capture_date` = `2018-11-14T18:42:58.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2018-10-23 | 2018-10-23 | `…_pre_disaster.json` → `metadata.capture_date` = `2018-10-23T18:51:02.000Z` | date part |
| `source_tile` | socal-fire_00001014 | socal-fire_00001014 | `metadata.img_name` = `socal-fire_00001014_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | -118.82348154945765 | -118.82348154945765 | `geotransforms.json` → `socal-fire_00001014_pre_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[0] |
| `before_corners.south` | 34.029363980918546 | 34.029363980918546 | `geotransforms.json` → `socal-fire_00001014_pre_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | -118.81879418140723 | -118.81879418140723 | `geotransforms.json` → `socal-fire_00001014_pre_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | 34.03405134896897 | 34.03405134896897 | `geotransforms.json` → `socal-fire_00001014_pre_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[3] |
| `after_corners.west` | -118.82348154945765 | -118.82348154945765 | `geotransforms.json` → `socal-fire_00001014_post_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[0] |
| `after_corners.south` | 34.029363980918546 | 34.029363980918546 | `geotransforms.json` → `socal-fire_00001014_post_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | -118.81879418140723 | -118.81879418140723 | `geotransforms.json` → `socal-fire_00001014_post_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | 34.03405134896897 | 34.03405134896897 | `geotransforms.json` → `socal-fire_00001014_post_disaster.png` = `[-118.82348154945765, 4.57750786174295e-06, 0.0, 34.03405134896897, 0.0, -4.57750786174295e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

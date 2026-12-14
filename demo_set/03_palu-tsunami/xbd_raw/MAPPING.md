# Palu Tsunami (00000180): from the raw xBD files to metadata.json

xBD split **hold**, tile `palu-tsunami_00000180`. The files in this folder are copied unchanged from the xBD download (`hold/labels/` and `geotransforms/xview_geotransforms.json`).

| File | What it is |
| --- | --- |
| `palu-tsunami_00000180_pre_disaster.json` | label file of the before image: `metadata` (WORLDVIEW02, 2018-02-20) and `features` (the 408 building outlines, in `lng_lat` and in pixel `xy`) |
| `palu-tsunami_00000180_post_disaster.json` | label file of the after image: `metadata` (WORLDVIEW02, 2018-10-01) and the same buildings, each with its damage class (no-damage 222, destroyed 185, major-damage 1) |
| `geotransforms.json` | the two entries of `xview_geotransforms.json` for this tile: `[west edge, degrees per pixel east, 0, north edge, 0, −degrees per pixel south]` and the coordinate system (WGS 84) |

## How each field of `../metadata.json` was made

| Field | In metadata.json | From the raw files | Raw source | Step |
| --- | --- | --- | --- | --- |
| `name` | Palu Tsunami (00000180) | Palu Tsunami (00000180) | `palu-tsunami_00000180_post_disaster.json` → `metadata.disaster` = `palu-tsunami`; tile number from `metadata.img_name` | title case + tile number |
| `disaster_type` | tsunami | tsunami | `…_post_disaster.json` → `metadata.disaster_type` = `tsunami` | mapped to the app's hazard list |
| `event_date` | 2018-10-01 | 2018-10-01 | `…_post_disaster.json` → `metadata.capture_date` = `2018-10-01T02:26:02.000Z` | date part. **This is when the after image was taken, not the day of the disaster** |
| `before_date` | 2018-02-20 | 2018-02-20 | `…_pre_disaster.json` → `metadata.capture_date` = `2018-02-20T02:24:45.000Z` | date part |
| `source_tile` | palu-tsunami_00000180 | palu-tsunami_00000180 | `metadata.img_name` = `palu-tsunami_00000180_post_disaster.png` | without `_post_disaster.png` |
| `before_corners.west` | 119.9056926653451 | 119.9056926653451 | `geotransforms.json` → `palu-tsunami_00000180_pre_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898066, 0.0, -4.488038778923638e-06]` | geotransform[0] |
| `before_corners.south` | -0.9434217956994244 | -0.9434217956994244 | `geotransforms.json` → `palu-tsunami_00000180_pre_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898066, 0.0, -4.488038778923638e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `before_corners.east` | 119.91028841705472 | 119.91028841705472 | `geotransforms.json` → `palu-tsunami_00000180_pre_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898066, 0.0, -4.488038778923638e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `before_corners.north` | -0.9388260439898066 | -0.9388260439898066 | `geotransforms.json` → `palu-tsunami_00000180_pre_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898066, 0.0, -4.488038778923638e-06]` | geotransform[3] |
| `after_corners.west` | 119.9056926653451 | 119.9056926653451 | `geotransforms.json` → `palu-tsunami_00000180_post_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898065, 0.0, -4.488038778923638e-06]` | geotransform[0] |
| `after_corners.south` | -0.9434217956994243 | -0.9434217956994243 | `geotransforms.json` → `palu-tsunami_00000180_post_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898065, 0.0, -4.488038778923638e-06]` | geotransform[3] + 1024 × geotransform[5] |
| `after_corners.east` | 119.91028841705472 | 119.91028841705472 | `geotransforms.json` → `palu-tsunami_00000180_post_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898065, 0.0, -4.488038778923638e-06]` | geotransform[0] + 1024 × geotransform[1] |
| `after_corners.north` | -0.9388260439898065 | -0.9388260439898065 | `geotransforms.json` → `palu-tsunami_00000180_post_disaster.png` = `[119.9056926653451, 4.488038778923638e-06, 0.0, -0.9388260439898065, 0.0, -4.488038778923638e-06]` | geotransform[3] |

**Check:** every value above recomputed from the raw files matches metadata.json.

Added by us, not in xBD: `why` (what the scenario shows), `source` and `licence` (xBD's licence, CC BY-NC-SA 4.0).

Not given to the app: the building outlines and damage classes. They are the answer key for Model check and the evaluation; the app has to find the buildings itself.

Note: xBD's geotransforms are approximate. Over 383 hold tiles, the label files' own pixel-to-lon/lat mapping differs from them in scale by 1 to 9 % (38 m median, 55 m at most at the far corner of a tile); see app/docs/app_log.md.

# EnviroSense examples (demo set)

Before/after image pairs to try the app with, without imagery of your own. Scenarios 01-08 are xBD **hold** tiles (never used for training
or model selection) from eight disasters; 09-11 are stress cases built from scenario 04.

**Imagery:** the xBD dataset (xView2), Maxar Open Data imagery, licence CC BY-NC-SA 4.0 (non-commercial use, with attribution, shared
alike). Every `metadata.json` records this as the source and licence.

## What is in each folder

| File | What it is |
| --- | --- |
| `post.jpg`, `pre.jpg` | after and before image (scenarios 01-08; in git) |
| `post.tif`, `pre.tif` | the same as GeoTIFFs, which carry their own location (09 and 10 in git; the others can be rebuilt with `app/scripts/make_demo_set.py` where the xBD dataset is) |
| `metadata.json` | name, disaster type, event date, before date, the four corner coordinates of each image (what a JPEG needs), source, licence, and what to expect |
| `xbd_raw/` | (01-08) the raw xBD records the scenario was made from, unchanged: the two label files (`metadata` and the building outlines with their damage class) and the tile's two geotransform entries; `xbd_raw/MAPPING.md` shows how each field of `metadata.json` comes from them, recomputed and checked (`app/scripts/demo_set_raw.py`). The outlines are the answer key: the app never sees them |

## Run an example (about a minute)

1. Open the app (see the main README; locally http://127.0.0.1:8000) and sign in with an account that may upload (an analyst).
2. **Assessments → New assessment → Start from an example**, and pick one. Everything is filled in from its folder.
3. Tick the rights box, **Upload and check alignment**, check the overlay, **Looks right: run the assessment**.
4. Open **Map** to see the alerts on the street map; the **Colour** slider in the legend fades the damage colours.

By hand instead (to practise with your own files): in the same dialog choose `metadata.json` under **Metadata file**, then
`post.jpg` (or `post.tif`) as the after image and `pre.jpg` (or `pre.tif`) as the before image. From a terminal:
`python3 app/scripts/run_demo_set.py --route tif|jpg`.

## How the location is determined

- **GeoTIFF:** the file carries its own coordinate system and position (any projection). Nothing to type.
- **PNG / JPEG:** a plain picture has no location, so you give the four corner coordinates (west, south, east,
  north, in degrees, image north-up). The ground size of a pixel follows from them. `metadata.json` holds these
  for each image, separately for the before and the after image.
- **Before image:** its own location is used to place it on the after image's pixel grid. If you give none, the app
  searches an archive for earlier images covering the same ground (here the xBD before-images stand in for a
  commercial archive, so leaving the field empty finds the same picture).
- **Alignment check:** after placing, the app registers the before image to the after image (learned feature matching:
  shift, rotation and zoom) and then removes any leftover shift. When too few features match (for example in a completely
  burnt area) it says so and only looks for a shift. Scenario 09 shows the correction.
- The model only ever sees pixels; locations are used for the map and the report.

## Scenarios

"xBD says" is the human-labelled truth for the tile, **for the presenter only**: the app never receives it.
Structures are connected building pixels, so touching buildings merge and counts differ from building counts.
"Model" is what an earlier default model (E14 Siamese U-Net, test score 0.59) produced through the GeoTIFF route on 2026-11-01.

| Folder | Place (centre lat, lon) | xBD says | Model: alerts, structures | Talking point |
|---|---|---|---|---|
| 01_santa-rosa-wildfire | 38.4773, -122.7494 | 271 destroyed | 1 alert; 124 destroyed | Whole neighbourhood burnt; park untouched. Clean story. |
| 02_hurricane-michael | 30.1547, -85.6129 | 15 destroyed, 63 major, 46 minor, 55 none | 5 alerts; mostly minor/major | Mixed wind damage; the model leans towards minor. |
| 03_palu-tsunami | -0.9411, 119.9080 | 185 destroyed, 222 none | 3 alerts; 66 destroyed, 34 major | Destroyed and intact blocks side by side. |
| 04_hurricane-harvey | 29.7726, -95.6382 | 206 major, 4 destroyed | 1 alert; 170 major | Flood damage under intact roofs: hard from above. |
| 05_mexico-earthquake | 19.3292, -99.2075 | 142 none, 5 damaged | 0 alerts; 138 no damage | Correctly quiet: no false alarm. |
| 06_socal-fire | 34.0317, -118.8211 | 70 destroyed, 14 none | 7 alerts | Scattered losses become several small alerts. |
| 07_midwest-flooding | 36.1712, -96.3376 | 15 destroyed, 4 major | 1 alert | Small tile; few structures. |
| 08_guatemala-volcano | 14.3620, -90.8066 | 33 none | 0 alerts | A tile with nothing to report. |

## Two stress scenarios (GeoTIFF only)

| Folder | What is wrong with the images | What the app should do |
|---|---|---|
| 09_misregistered-before | Hurricane Harvey tile; the before image is rotated 3 degrees, zoomed 3% and shifted 11 m against the after image, as a different pass or sensor would give | Before image panel: registration by DISK + LightGlue, about 115 agreeing features, rotation +3.3 degrees, zoom -2.8%, shift about 11 m, corrected; the alerts stay close to scenario 04 |
| 10_utm-rotated-grid | Same tile, both images reprojected to UTM zone 13 (the scene lies in zone 15): the pixel grid is turned about 4.7 degrees against north | Map view with Satellite image on: the rotated image, the damage outlines and the alerts stay together and sit on the right streets |

| 11_large-area | The Harvey tile repeated 3 x 2 (3072 x 2048 px). The ground is repeated, so this tests the pipeline, not the model | Processed in blocks of 1024 px; the upload shows "block k of n" while it runs (about 4 minutes on the server's CPU); registration matches in four full-resolution windows |

Regenerate with `uv run --no-sync python app/scripts/make_stress_set.py` on the VM. They are built from scenario 04 on purpose: a flooded
neighbourhood keeps its roads, parcels and roofs, so before and after share many image features. In a completely burnt area (scenario 01) almost
nothing is left to match; registration then reports that it could not measure rotation and zoom and falls back to a shift-only check.

## After the upload: review, export, context

- **Review:** click an alert row, then Confirm, Needs information or Dismiss (optional note). Dismissed alerts leave the map and the report.
- **Export:** GeoJSON or CSV under the alert table (with review status and notes); Structures gives the detected structures as GeoJSON.
- **Context:** hospitals, schools, fire stations and the nearest main road around each alert come from OpenStreetMap; the first lookup can take a
  minute and needs internet on the server.
- **Map view:** Layers, Satellite image, and the Image opacity slider to compare the photo with the street map.
- **Events tab:** every tile of a disaster on one map, ranked; Assess 10 more runs the model on further tiles (about a minute each).
- **Manage uploads:** select an upload, then Rename or Delete.

## Things to know before a live demo

- **JPEG vs GeoTIFF:** compression changes pixel values slightly, so structure counts can differ between the routes
  (Santa Rosa: 124 vs 84 destroyed structures; Palu: 3 vs 4 alerts). The overall picture is the same. Use the GeoTIFF route for the headline numbers.
- **First run of a model** takes a few seconds longer while it loads.
- **Offsets:** every scenario shows a 0.6 to 3 m before/after offset. That is the real misregistration xBD pairs
  already have, not something added; the app measures it and corrects it where it can.
- **Limits you may be asked about:** floods under intact roofs (scenario 04); burnt or flooded areas where registration has
  too little to match (scenario 01); position against the street map can be off by tens of metres on some tiles (use the
  Align menu in the Map view to measure and correct it); images larger than 8192 px a side are refused.
- To show the archive search, leave **Before image** empty: the app finds the matching earlier image by location
  and reports it under **Before image** ("Archive, 1 image").

Regenerate this set (on the VM): `uv run --no-sync python app/scripts/make_demo_set.py`.

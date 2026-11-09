# Experiment log

One entry per experiment, newest last: why it was run, what changed, the result, and the decision it led to.
Numbers come from the run folders (`runs/<name>/`); `reports/experiments_table.md` is the auto-generated
summary (`uv run python src/experiments.py`); `reports/results.md` holds the result tables.
All runs on EnviroSense (2x Tesla P40, FP32), GPU memory capped at 60% per process unless noted.
Runs from 2026-10-29 onward also record their git commit and exact command in `config.json`.

## Data preparation (2026-10-25/26)

- **D1 Download and verification.** xBD challenge release (train, tier3, test, hold) and geotransforms; all SHA1
  hashes match (`configs/xbd_sha1.txt`). 11,034 pairs, 425,368 buildings.
- **D2 Audit** (`reports/audit_xbd.md`). Train/test/hold share the same 10 events; tier3 has 9 other events;
  14,011 un-classified buildings; label lng_lat and geotransforms disagree by about 9 m (unresolved).
- **D3 Event-grouped 5-fold split** (`configs/pair_splits.csv`, `src/make_splits.py`). Whole events per fold,
  co-located events grouped; class balance across folds is limited by event heterogeneity.
- **D4 Crop extraction** (`src/build_crops.py`). Wide 128 px pre/post/mask crops for all buildings; tighter crops
  derived at load time. Verified against an independent rasterisation (median IoU 0.92, residual from 128 px mask resolution).
- **D5 Tier3 target masks** (`src/make_targets.py`). Rasterised to the official format; 99.98% pixel agreement
  with the official train targets.
- **D6 YOLO datasets** (`src/make_yolo_tiles.py`). 1024 tiles cut into four 512 tiles at native resolution.

## Crop classifiers (models A and B)

### E01 smoke_overfit_A (2026-10-26)
- Why: prove the training loop can learn at all.
- Setup: A (post-only ResNet-18), 2,000 buildings, no augmentation, 12 short epochs.
- Result: train loss 0.71 -> 0.0005. Passed. Run folder deleted after the check.

### E02 smoke_speed_B (2026-10-26)
- Why: random reads on the VM disk gave only 27-75 crops/s.
- Change: chunked training stream (contiguous chunks read sequentially, class-balanced sampling in RAM).
- Result: 91 -> 368 samples/s for B after drawing at least 0.5 samples per buffered row. Kept.

### E03 A_r18_dev, B_r18_dev (2026-10-26)
- Why: first real comparison of A vs B on unseen events.
- Setup: ResNet-18, crop 2x side (min 48) -> 96 px + mask, balance 0.5, 10 x 100k samples; test fold 3 untouched,
  checkpoint selection on event fold 4 (matthew, mexico-earthquake, portugal).
- Result: val macro-F1 A 0.359, B 0.364; val jumped 0.27-0.36 between epochs.
- Decision: selecting checkpoints on an unseen-event fold is too noisy; switch to held-out pairs of the
  training events (`--val-mode pairs`). Superseded.

### E04 A_r18_official, B_r18_official (2026-10-26)
- Why: sanity check that the pipeline is sound, on the official splits (same events in train and test).
- Result (hold macro-F1): A 0.725, B 0.759. In the published xBD range. Pipeline confirmed.

### E05 A_r18_f3_s0, B_r18_f3_s0 (2026-10-27)
- Why: unseen-event generalisation with sound checkpoint selection.
- Result (test fold 3, 7 unseen events, macro-F1): A 0.492, B 0.512; minor/major collapse (0.15-0.24), destroyed holds.
- Decision: about 0.2 macro-F1 is lost on unseen events; B ahead of A in both protocols (single seed).

## YOLO-seg

### E06 Y_building_s, Y_damage_s (2026-10-27)
- Setup: YOLO26s-seg on full 1024 tiles, batch 4.
- Result: stopped by us at 23.7 / 18.7 GB GPU memory with internal OOM retries (dense tiles up to 2,295 objects).
- Decision: 512 tiles, nano model, 60% memory cap, 10% of empty training tiles.

### E07 Y_building_n512, Y_damage_n512 (2026-10-27/28)
- First attempt crashed at step 474: PyTorch 2.14 routed a bmm op to Triton, which needs a C compiler the server
  lacks. Fix: `TORCH_DISABLE_NATIVE_JIT=1` in all training scripts.
- Result (val = event fold 4, best epoch 15): building finder box mAP50 0.242 (recall 0.27); direct damage
  model box mAP50 0.065. Both weak on dense unseen events.
- Decision: keep the damage classifiers as the core; building-finder evaluation against xBD footprints pending.

## Full-image benchmark (xView2 protocol, official scoring)

### E08 S_r34_paired (2026-10-28)
- Setup: Siamese U-Net ResNet-34 (pre + post), alongside E09 on the other GPU.
- Result: stopped after about 1 epoch at the user's request (start with one simple model). Run folder deleted.

### E09 S_r34_post (2026-10-28)
- Why: first full-image benchmark with one model, post image only.
- Setup: U-Net ResNet-34, random 512 crops of train + tier3 (8,252 pairs, 916 for selection), batch 4, AdamW 2e-4
  cosine, 40 epochs, loss BCE + Dice (buildings) + weighted CE + Dice over all 4 damage classes.
  A first launch was stopped after about 2 epochs (all processes cleared) and restarted from scratch.
- Result: best val 0.40 (epoch 30; epochs counted from 1 throughout this log). Test 0.347 (loc 0.649, damage 0.217); hold 0.369. Published pre+post: 0.77.
- Findings: misses destroyed buildings (rubble is not visibly a building) and flood damage under intact roofs;
  minor/major about 0.15.

### E10 S_ddp_smoke (2026-10-28)
- Why: check two-GPU training before a full run. Result: 30 steps on both GPUs, passed.

### E11 S_r34_post_const (2026-10-28/29)
- Why: user saw slow loss descent; test a constant learning rate, plus Dice only on classes present in a batch.
- Setup: as E09 but constant LR 2e-4 after warm-up, `--dice present`, both GPUs (2 x batch 2, synced BatchNorm).
- Result so far: training loss much lower (1.58 at epoch 30 vs 2.14) but validation worse (best 0.31 at epoch 32
  vs 0.40); destroyed F1 reached 0.39 at epoch 6, then collapsed. Two GPUs only about 13% faster (small per-GPU batch).
- Final (best checkpoint, epoch 32): test 0.244 (loc 0.623, damage 0.081; destroyed 0.03), hold 0.239.
  E09 scored test 0.347 / hold 0.369 with the same model and data.
- Conclusion: lower training loss did not mean better generalisation; without learning-rate decay the model never
  settled and destroyed-building recognition collapsed. Keep the cosine schedule (E09 recipe) as the default.

### E12 S_r34_early (2026-10-29)
- Why: step 4 of the training plan; measure what the before image adds at full-image level.
- Setup: identical to E09 (cosine LR 2e-4, Dice over all classes, batch 4, 40 epochs) except the input:
  pre and post stacked as 6 channels into one U-Net (early fusion). Two GPUs (2 x 2, synced BatchNorm).
  E09's recipe chosen over E11's because E11 validated worse.
- Expected: better localization of destroyed buildings (visible in the pre image) and better minor/major.
- Result: test 0.297 (loc 0.657, damage 0.142; no 0.36, minor 0.06, major 0.21, destroyed 0.41); hold 0.318.
  Below E09 post-only (test 0.347, damage 0.217): localisation about equal, damage worse except major (0.21 vs 0.14).
- Differences from E09: the input, and two GPUs (2 x 2) instead of one (batch 4). The second is a confound.

### E12b alignment analysis (2026-10-29, evaluation only, `src/eval_aligned.py`, `src/align.py`)
- Why: the app's upload work showed xBD pre/post images are misregistered; early fusion stacks pixels, so a shifted
  pre image could add noise rather than information.
- Measured (phase correlation on smoothed, halved images): a reliable shift on 876 of 933 test pairs, median 3.4 px,
  90th percentile 9.3 px, max 40 px (hold: median 3.7, 90th 10.4). Pre and post label polygons share one geometry.
- Test-time co-registration, test score: E12 0.297 -> 0.266 moving pre onto post, 0.290 moving post onto pre;
  E09 0.347 -> 0.348 moving post onto pre. Files: runs/S_r34_*/aligned_metrics.json, runs/S_r34_early/pair_shifts.json.
- Conclusion: misregistration is real but small next to building size (20-40 px) and the models learned to tolerate it;
  it does not explain E12 < E09. Remaining explanation: the 6-channel first layer is initialised by repeating the
  ImageNet filters, so the network starts from a blend of both images and the difference signal is weak.

### E13 S_r34_paired (2026-10-29/30)
- Why: Siamese U-Net (the design of the xView2 winners): the same pretrained 3-channel U-Net runs on pre and post
  separately, features concatenated before the head, so pretrained weights stay intact and the difference survives.
- Setup: identical to E12 (2 GPUs x batch 2, synced BatchNorm, cosine LR 2e-4, Dice over all classes, 40 epochs)
  except the fusion, so E13 vs E12 isolates early vs late fusion. `scripts/next_siamese.sh`.
- Expected: damage F1 above E12 and E09. If E13 also falls below E09, rerun E09 on two GPUs to rule out the setup.
- Result: test 0.526 (loc 0.775, damage 0.420; no 0.68, minor 0.22, major 0.50, destroyed 0.62); hold 0.568.
  Flip TTA adds nothing (0.527). Best validation 0.574 at the last epoch (40): still improving when training stopped.
  Peak GPU memory 9.3 GB per GPU, about 14 min per epoch, 9.5 h in total.
- Compared with E12 (identical setup, early fusion): test 0.297 -> 0.526; damage F1 0.14 -> 0.42; localisation 0.66 -> 0.77.
  Compared with E09 (post-only): 0.347 -> 0.526. Published xView2 winners: about 0.77 (ensembles, larger encoders).
- Conclusion: late (Siamese) fusion is the right design: the before image now helps both localisation and damage.
  The two-GPU setup is not a problem (E13 used it), so the planned E09 rerun is no longer needed.

### E14 S_r34_paired_ext (2026-10-30)
- Why: E13's validation score was still rising at its last epoch (0.5735 at epoch 40, learning rate already 0), so the
  40-epoch budget, not the model, was the limit. Continue training rather than restart: E13's 40 epochs are kept.
- Setup: resume from runs/S_r34_paired/last.pt (epoch 40: weights and Adam moments), 40 more epochs = 80 in total.
  New 500-step warm-up and cosine cycle from lr 1e-4 to 0 (1e-4 is what a single 80-epoch cosine would have at epoch 40;
  E13 started at 2e-4). Everything else as E13: two GPUs x batch 2, synced BatchNorm, Dice over all classes,
  same validation pairs (seed 0). Log epochs continue from 41. `scripts/next_siamese_ext.sh`, new `--resume` option in src/seg_benchmark.py.
- Expected: validation above 0.574 and test above 0.526, mostly from minor and major damage (0.28 / 0.51 at epoch 40).
  A drop right after the restart is normal (the learning rate jumps from 0 to 1e-4) and should recover within a few epochs.
- If the gain is small, the next lever is the model (ResNet-50 encoder, class weights), not more epochs.
- Result: test 0.591 (loc 0.787, damage 0.507; no 0.72, minor 0.30, major 0.60, destroyed 0.67); hold 0.623 (TTA 0.625).
  Best validation 0.616 at epoch 74 (E13: 0.574). Test +0.065 over E13 (0.526); minor damage 0.22 -> 0.30, major 0.50 -> 0.60.
  As predicted, the score dipped for 5 epochs after the restart (0.46 at epoch 46) and recovered by epoch 48.
  Peak GPU memory 9.3 GB, RAM never under 12 GB, 13.2 min per epoch.
- Conclusion: the extra epochs paid off, but validation flattened over epochs 68-80 (0.608-0.616), so more epochs alone
  will give little. Remaining gap to the published 0.77 is the model (encoder size, ensembling, class balance).

### E14b misregistration robustness (2026-11-01, evaluation only, `src/robustness.py`)
- Why: real before/after pairs are never perfectly registered (different pass, angle, zoom). How much does E14 lose?
- Setup: 156 hold tiles (every 6th pair), the pre image shifted / rotated / scaled before inference, post and labels unchanged.
  Resolution is about 0.5 m per pixel. Results in runs/S_r34_paired_ext/robustness.json.
- Result (xView2 score; building location F1 in brackets): as stored 0.628 (0.78); shift 4 px 0.614; 8 px 0.579; 16 px 0.502 (0.58);
  32 px 0.377 (0.42); rotate 1 deg 0.564; 2 deg 0.498; 5 deg 0.358; scale 3% 0.519.
- Translation corrected by phase correlation (`src/align.py`): shift 16 px 0.502 -> 0.578, 32 px 0.377 -> 0.573.
  Rotation is not fixed by it (2 deg 0.478, 5 deg 0.356). Even exact shift correction stays 0.05 below stored: interpolation blur.
- Conclusion: the model tolerates a few pixels (2 m) but is sensitive: 8 m shift costs 0.13, 2 degrees of rotation 0.13.
  Translation is fixable with the current check; rotation, scale and perspective need a proper registration step (feature
  matching + RANSAC similarity/affine, or ortho-rectification from the provider's RPC), and training with random
  misregistration would make the model itself more tolerant.


### E14c where the label outlines sit (2026-11-02, evaluation only, `app/scripts/measure_alignment.py`, `measure_masks.py`)
- Why: the app draws outlines on the after image and on the street map. Do they sit on the roofs, and in which frame (before or after
  image) are the xBD labels, and therefore the model's masks?
- Setup: label outline moved over a +-12 px window; mean image edge strength under the outline (Gaussian 1.5 px, Sobel); sub-pixel peak.
  Hold split, 562 tiles with buildings (188 of them for the shift test); 37 stored model results for the predicted masks.
- Result: label -> before image median 0.78 px, 90th percentile 1.84 px, 32% of tiles above 1 px; label -> after image median 2.57 px,
  90th percentile 8.85 px, 82% above 1 px (subset of 188: 2.02 / 7.30 px). The before and after files carry identical geotransforms.
  The offset is not one shift per tile: the pre -> post phase-correlation shift is uncorrelated with it (r -0.09 x, -0.13 y), moving the labels
  by it raised the median from 2.02 to 3.05 px, and the offset varies inside a tile (standard deviation across the four quadrants:
  median 1.35 px, 90th percentile 3.76 px). Predicted masks sit a median 1.3 px (90th percentile 3.1 px) from the after image's edges and 1.1 px
  (90th percentile 7.1 px) from the before image's.
- Conclusion: xBD labels, and so the masks, follow the before image; on the after image the remaining outline-to-roof offset is local (building lean,
  a different pass), about 1 px (0.5 m) typically and up to 3 px (1.5 m) in one tile of ten. No global translation removes it.
  Systematic errors found and fixed in the app: outlines traced through pixel centres (half a pixel up and left; stored outlines now reproduce the
  mask with IoU 0.998, against 0.947 for a half-pixel error), 1 px simplification (now 0.5), and rotated geotransforms drawn as axis-aligned images.
  Absolute error against the street map is not established (OpenStreetMap footprints of the Santa Rosa tile gave IoU 0.17 and no clear peak).

### E15 S_r34_paired_mis (started 2026-11-02)
- Why: E14b: 2 degrees of rotation or 8 m of shift cost 0.13 of the score. Real before/after pairs are never perfectly registered, and the learned
  registration in the app (E15b) only fixes what it can match. Make the model itself more tolerant, and push minor damage (F1 0.30), which limits the
  harmonic mean.
- Setup: resume from runs/S_r34_paired_ext/last.pt (epoch 80), 30 more epochs, new cosine cycle from lr 8e-5 to 0. In 60% of training pairs the
  pre image alone is moved by a random shift (up to 24 px), rotation (up to 4 degrees) and zoom (up to 4%), each applied with probability 1/2 (at least
  one), reflected or empty borders; post, labels and the validation pairs stay as they are. Damage class weights: inverse frequency (as before) x1.5
  for minor damage. Two GPUs x batch 2, synced BatchNorm, same validation pairs. `scripts/next_siamese_mis.sh`, options `--misalign-*` and `--class-boost`.
  Two changes at once on purpose (one run is 7 hours); `src/robustness.py` and the per-class scores will show which one moved what.
- Expected: clean test score within about 0.01 of E14 (0.591), much flatter robustness curve (E14: 8 px shift 0.58, 2 degrees 0.50), minor damage F1 up.
- Result (finished 2026-11-02; epochs 81 to 110, 7.6 h, 15.2 min per epoch, peak GPU memory 9.3 GB, RAM never under 10 GB): best validation 0.633 at epoch 97
  (E14: 0.616 at epoch 74). Validation on clean pairs dipped to 0.52 to 0.60 while the learning rate was high (epochs 81 to 93), then recovered.
  Test 0.625 (loc 0.776, damage 0.561; no 0.77, minor 0.37, major 0.64, destroyed 0.64), flip TTA 0.630. Hold 0.644 (loc 0.776, damage 0.588; no 0.77,
  minor 0.42, major 0.60, destroyed 0.70), TTA 0.648. Against E14 (test 0.591, hold 0.623): test +0.034, hold +0.021; minor damage F1 0.30 -> 0.37 (test),
  0.36 -> 0.42 (hold); localisation F1 0.787 -> 0.776 and destroyed F1 0.67 -> 0.64 on test went down slightly.
  Robustness on the 156-tile subset (`src/robustness.py`, score; E14 in brackets): as stored 0.628 (0.628); shift 4 px 0.619 (0.614), 8 px 0.600 (0.579),
  16 px 0.558 (0.502), 32 px 0.485 (0.377); rotate 1 deg 0.596 (0.564), 2 deg 0.562 (0.498), 5 deg 0.482 (0.358); zoom 3% 0.571 (0.519);
  shift 16 px with phase-correlation alignment 0.599 (0.578), 32 px 0.595 (0.573); rotate 2 deg with translation-only alignment 0.547 (0.478), 5 deg 0.480 (0.356).
- Conclusion: the expectation held and was exceeded. The clean score did not drop; it rose by 0.034, mostly through minor and major damage (the weight change),
  and the robustness curves are much flatter (8 m shift costs 0.03 instead of 0.05; 5 degrees costs 0.15 instead of 0.27). The price is small: localisation F1 -0.011
  and destroyed F1 -0.03 on test. Two things changed at once (misalignment augmentation, minor-class weight), so which gain comes from which is not known;
  separate runs are planned (see `output/EnviroSense_Gap_Analysis_and_Completion_Plan.md`, WP-M2). Single seed. The registration step is still useful on top of the
  augmentation for large offsets (E15c, below, when finished).

### E15b learned registration (2026-11-02, evaluation only, `app/scripts/eval_registration.py`)
- Why: E14b showed rotation and zoom cost as much as shift, and phase correlation (what the app had) only measures shift.
- Method: DISK keypoints + LightGlue matching (kornia, pretrained, CPU) -> RANSAC similarity transform (shift, rotation, zoom), accepted when at least 15
  matches agree over at least 15% of the image. Hold tiles with 40+ buildings, spread over all events; the before image is moved by a known transform and
  registration is run on the moved pair and on the original pair. Error = mean distance at the four corners between the transform found for the moved pair
  and (transform of the original pair composed with the inverse of the move). The original pair's own registration cancels, so this measures repeatability;
  it contains the matcher's noise on the original pair (inlier residual about 2 px), so about 1.5 px is the floor.
- Result (11 tiles: the 24-tile run was stopped at 11 to leave the CPU to the E15 training run, `runs/logs/eval_registration.log`; 9 tiles registered on the
  original pair, 2 Hurricane Matthew tiles had 2-3 agreeing matches and were declined). Median corner error in px (0.5 m each); in brackets the tiles within
  2 px of the tiles where a transform was found; learned | phase correlation:
  shift 16 px 1.46 (5/9) | 0.00 (8/8); shift 48 px 2.42 (3/9) | 0.10 (7/8); rotate 2 deg 1.54 (6/9) | 25.5 (0/7); rotate 5 deg 1.84 (5/9) | 64.4 (0/3);
  zoom 3% 2.62 (2/9) | 21.5 (0/8); rotate 3 deg + zoom 3% + shift 22 px 1.48 (6/9) | 43.2 (0/1); rotate 15 deg 1.65 (4/7) | no transform found (0/0).
- Conclusion: translation-only phase correlation is exact for shifts and useless for rotation and zoom; the learned matcher finds a consistent transform
  in all nine registered tiles for every condition except 15 degrees (7 of 9), with a median corner error of 1.5-2.6 px (0.7-1.3 m), about the matcher's own noise. The app therefore applies
  the learned transform first and phase correlation afterwards for the residual shift. Two limits: scenes with almost no persistent structure (a completely burnt
  neighbourhood, forest after wind damage) give too few matches and registration is declined (the app says so); and the effect on the xView2 score
  (E14b: rotation 2 degrees 0.50, shift 8 m 0.58) has not yet been re-measured with the corrected pairs because both GPUs are training E15.

### E15c does registration give the score back? (2026-11-02, evaluation only, `app/scripts/eval_registration_effect.py`)
- Why: E14b and E15 measured how much misalignment costs; E15b measured how well registration recovers a known transform. Not yet measured: how much of the damage
  score each remedy returns, and whether registration hurts pairs that need none (resampling blur, a wrong transform). Proposal experiment X6.
- Setup: the 156-tile hold subset of E14b; the before image is moved (shift 16 and 32 px, rotation 2 and 5 degrees, zoom 3%, and rotation 3 degrees + zoom 3% + shift
  22 px) or left alone; then one of three strategies: none; phase correlation (translation only, `src/align.py`); learned (the upload pipeline: DISK + LightGlue
  similarity transform with SIFT fallback, then a residual phase-correlation shift). Both E14 and E15 are scored. Registration runs on one GPU (60% memory cap),
  transforms are cached in `runs/tmp/registration_effect/transforms.json`. Results: `runs/<run>/registration_effect.json`.
- Expected: for shifts, phase correlation and learned registration are about equal; for rotation and zoom and the combined case, learned registration clearly better;
  on the unmoved pair a small loss at most (a few thousandths); E15 needs the remedy less than E14.
- Result (156 hold tiles; xView2 score; strategy none | phase correlation | learned). A correction was applied for 56 to 57% of the pairs by the learned
  pipeline (for the rest registration was declined or found nothing worth correcting; the declined share is not separated).
  E14 (`S_r34_paired_ext`): unmoved pair 0.628 | 0.582 | 0.575; shift 16 px 0.502 | 0.578 | 0.573; shift 32 px 0.377 | 0.573 | 0.566; rotate 2 deg 0.498 | 0.478 | 0.534;
  rotate 5 deg 0.358 | 0.356 | 0.500; zoom 3% 0.519 | 0.496 | 0.529; rotate 3 deg + zoom 3% + shift 22 px 0.387 | 0.391 | 0.501.
  E15 (`S_r34_paired_mis`): unmoved pair 0.628 | 0.602 | 0.601; shift 16 px 0.558 | 0.599 | 0.598; shift 32 px 0.485 | 0.595 | 0.590; rotate 2 deg 0.562 | 0.547 | 0.579;
  rotate 5 deg 0.482 | 0.480 | 0.555; zoom 3% 0.571 | 0.559 | 0.573; combined 0.491 | 0.497 | 0.552.
- Reading the table. (1) Registered scores must be compared with the registered unmoved pair (E14 0.575, E15 0.601), not with the unregistered 0.628: the xBD labels fit the
  before image (E14c, 0.78 px against 2.57 px for the after image), so moving the before image onto the after image moves the predictions away from the label frame; the
  benchmark penalises correct registration by about 0.03. In the app the outlines are drawn on the registered (after-image) frame, so this loss does not apply there.
  (2) For shifts, phase correlation and learned registration are equal (within 0.005) and recover almost everything. (3) For rotation and combined moves only learned
  registration helps; phase correlation is as bad as no correction or worse (rotate 2 deg: 0.478 against 0.498 for E14). (4) Gains of learned registration over no
  correction: E14 +0.07 (shift 16), +0.19 (shift 32), +0.04 (rotate 2), +0.14 (rotate 5), +0.01 (zoom 3%), +0.11 (combined); E15 +0.04, +0.11, +0.02, +0.07, +0.00, +0.06.
  (5) E15 needs the remedy less than E14 and is still better after it (combined: 0.552 against 0.501), but its corrected rotation of 5 degrees (0.555) stays 0.046 below the
  registered unmoved pair.
- Conclusion: the expectation held on rotation, the combined move and E15 needing less; the loss on unmoved pairs was larger than expected but is explained by the label frame.
  Keep learned registration in the upload pipeline (it is the only remedy that handles rotation), keep E15 as the candidate default, and report both the unregistered and the
  registered unmoved baselines whenever registration is evaluated against xBD labels. Single seed; 156 tiles; no intervals.

### E16 ablation of E15: control, augmentation only, class weight only (started 2026-11-02, `scripts/next_siamese_ablate.sh`)
- Why: E15 changed two things at once (misalignment augmentation, minor-damage class weight x1.5) and also trained 30 more epochs than E14, so its gain over E14 (test +0.034,
  minor F1 0.30 -> 0.37) and its flatter robustness curves cannot be assigned to a cause. Proposal experiments X2 and X3 and the open point F13 of the gap analysis.
- Setup: three runs, each continuing E14 (`S_r34_paired_ext/last.pt`, epoch 80) for 30 epochs with E15's schedule (lr 8e-5 cosine, 2 GPUs x batch 2, same validation pairs):
  `S_r34_paired_ctl` (neither change), `S_r34_paired_aug` (misalignment augmentation only), `S_r34_paired_wgt` (class weight only). One at a time, about 7.6 h each; test and hold
  scoring, robustness on the 156-tile subset after each.
- Expected: the control gains a little over E14 from the extra epochs (E14's validation had flattened, so at most +0.01 on test). The augmentation run reproduces most of E15's robustness
  gain with a clean score near the control; the weight run raises minor F1 (about +0.05 to +0.07) and leaves robustness near the control. If both changes are needed for E15's clean-score gain, neither
  single run will reach 0.625.
- Interruption (2026-11-03): the server rebooted during the control run (last epoch written 101 of 80 to 109); no other run had started. The control was continued from its own `last.pt` at epoch 102 with the cosine cycle where it stopped (`--cycle-offset 22`, `scripts/next_siamese_ablate_resume.sh`), then the other two start from E14 as planned. The data order after epoch 101 differs from an uninterrupted run, so the control is the same recipe but not bit-for-bit repeatable. The offset study (X8) finished before the reboot.
- Result so far (control, `S_r34_paired_ctl`, one run, 2026-11-03): test 0.622 (loc 0.794, minor 0.346, major 0.602, destroyed 0.683), hold 0.643 (loc 0.795, minor 0.399, major 0.589, destroyed 0.706); E14 was 0.591 / 0.623 and E15 0.625 / 0.644. So 30 more epochs on the E14 recipe give E15's score: the score gain of E15 over E14 is not evidence for its two changes. What the changes did do: E15 has the higher minor-class F1 (0.37 against 0.346 on test, from the class weight) and lower localisation (0.776 against 0.794) and destroyed F1 (0.64 against 0.683). Registration robustness on the 156-tile subset (score kept relative to its own stored score): shift 16 px, control 0.79 against E15 0.89 against E14 0.80; rotation 5 deg, control 0.57 against E15 0.77 against E14 0.57. The control is as fragile as E14; the flat robustness curves of E15 come from the changes, most probably the misalignment augmentation (the augmentation-only run will say). The augmentation-only and weight-only runs are still to come; one seed each, so differences of a few thousandths are not distinguishable from seed noise (seed repeats are WP-M3).
- Result, all three runs (2026-11-08; test / hold; then minor, major, destroyed F1 and localisation on test):
  control 0.622 / 0.643 (minor 0.346, major 0.602, destroyed 0.683, loc 0.794); augmentation only (`S_r34_paired_aug`) 0.622 / 0.643 (0.359, 0.615, 0.645, loc 0.780);
  weight only (`S_r34_paired_wgt`) 0.606 / 0.631 (0.319, 0.624, 0.685, loc 0.792); E15 (both) 0.625 / 0.644 (0.371, 0.636, 0.636, loc 0.776).
  Robustness on the 156-tile subset (score; control, E15, augmentation only, weight only): unmoved 0.644, 0.628, 0.651, 0.623; shift 16 px 0.509, 0.558, 0.578, 0.495;
  shift 32 px 0.377, 0.485, 0.499, 0.368; rotation 5 deg 0.369, 0.482, 0.486, 0.352; zoom 3% 0.537, 0.571, 0.590, 0.514; before warped by perspective 2.5% 0.465, 0.541, 0.557, 0.440;
  before and after in different colour 0.497, 0.513, 0.434, 0.492.
- Reading: (1) the misalignment augmentation is what made E15 robust: the augmentation-only run is as robust as E15 or more on every shift, rotation, zoom and
  perspective row, with the same clean score as the control. (2) The minor-class weight on its own did not help: it lowered the score (0.606 against 0.622) and the
  minor F1 (0.319 against 0.346). The earlier reading in this entry, that E15's higher minor F1 came from the weight, is therefore wrong; the augmentation-only run already
  raises minor F1 to 0.359, and the combination gives 0.371, so the weight helps only together with the augmentation, if at all (single seeds, differences of about 0.01).
  (3) The augmentation-only run has the weakest result when the two dates differ in colour (0.434 against 0.497 for the control). (4) Localisation drops a little with
  the augmentation (0.780 against 0.794) and destroyed F1 falls (0.645 against 0.683).
- Conclusion: the augmentation-only recipe is the best candidate so far (clean score equal to the best, most robust to misregistration). It becomes the proposed default,
  to be approved through the change-control workflow; E15 stays available. The weight change is dropped. Colour difference between the dates is its open weakness (see E18).

### E17 calibration of the damage head (2026-11-02, evaluation only, `src/calibrate.py`)
- Why: the app flags structures below 60% confidence for review, and the proposal (2.8, control V4) asks for confidence that means something. Is the damage head calibrated, and
  what does the coverage-risk trade-off look like?
- Setup: 200 of the 916 validation pairs of the training pool (seed 0; these also chose the checkpoint, so numbers are slightly optimistic), target building pixels only (20,000
  sampled per tile, about 1.4 million pixels), temperature scaling by negative log-likelihood, ECE with 15 bins, coverage-risk at confidence thresholds. Results: `runs/<run>/calibration.json`.
- Result: E14: temperature 1.048, accuracy 0.772 against mean confidence 0.761 (under-confident by 0.011), ECE 0.0555 before and 0.0579 after, NLL 0.5962 and 0.5957.
  E15: temperature 1.134, accuracy 0.765 against mean confidence 0.779 (over-confident by 0.014), ECE 0.0560 and 0.0577, NLL 0.5955 and 0.5918.
  Coverage-risk after scaling (share of building pixels kept; error rate among those kept), E14: threshold 0.5 keeps 89% with 18.0% error, 0.6 keeps 73% with 10.7%, 0.7 keeps 59% with
  4.3%, 0.8 keeps 47% with 1.7%; overall error 22.8%. E15: 0.5 keeps 91% with 20.1%, 0.6 keeps 75% with 13.6%, 0.7 keeps 59% with 6.1%, 0.8 keeps 46% with 1.4%; overall error 23.5%.
- Conclusion: both heads are already close to calibrated at pixel level (confidence within 1.5 points of accuracy), so temperature scaling gains nothing worth applying (ECE does
  not improve; rule: apply only when ECE falls by at least 0.005) and the stored `apply` flag is false. The review threshold of 0.6 keeps about three quarters of the
  building pixels and cuts the error rate among them from about 23% to 11 to 14%; raising it to 0.7 keeps about 59% at 4 to 6% error. The 0.6 default is therefore reasonable and now has
  a measured basis; the choice between 0.6 and 0.7 is a decision about how much the analyst is willing to review (recorded in the decision log when made). Pixel-level calibration is not
  structure-level or alert-level calibration; the share of unsure structures is shown per alert for that reason.

### E18 robust augmentation: any orientation, colour, viewing angle (queued 2026-11-03, `scripts/next_siamese_aug.sh`, run `S_r34_paired_rob`)
- Why: the E16 control shows that the score gain of E15 came from more epochs, and that the registration robustness came from the misalignment augmentation. The training augmentation so far was flip, quarter turns, one brightness/contrast change per image, and E15's pre-image shift / rotation / zoom. Real before and after captures also differ in colour (season, sun, sensor), in viewing angle (off-nadir) and in orientation of the scene, and the model has not seen those. `src/augment.py` adds them with the masks following the images.
- What it does (all training only): rotation of pre, post and both masks by any angle with one matrix, flip and zoom (masks by nearest neighbour, so class ids are not blended; ground outside the tile is empty and unlabelled); a perspective warp of the pre image only, with the labels kept in the post frame; independent colour changes of pre and post (brightness, contrast, gamma, white balance, saturation, hue, noise, blur, haze). Checked by `tests/test_augment.py` (49 tests: the mask is where the buildings are after any angle, zoom and flip; a quarter turn equals numpy `rot90`; perspective moves only pre; colour never touches masks; sampling is reproducible) and by eye on real tiles (`reports/aug_examples.jpg`, outlines drawn from the augmented masks).
- Setup: the same recipe as the E16 control (continue E14 for 30 epochs, cosine lr 8e-5, same validation pairs) with `--aug robust` and E15's pre-image misregistration (`--misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04`). Starts after the E16 queue ends. Test, hold and the robustness table are scored afterwards; the robustness table has new rows (before darker, after brighter, colour cast, haze, gamma, different colour for the two dates, perspective 2.5%, whole scene rotated 30 and 90 degrees), and the control and E15 are re-scored on the same rows.
- Expected, written before the run: the clean test and hold score stays within 0.01 of the control (0.622 / 0.643), because the extra variety costs capacity; the colour, perspective and rotation rows lose clearly less than for the control; the registration rows are at least as flat as E15. If the clean score drops by more than 0.01 the augmentation strength (`--aug-strength`) is reduced before a decision is taken.
- Result (2026-11-08): test 0.575, hold 0.588 (minor 0.305, major 0.592, destroyed 0.615, loc 0.745), 0.047 / 0.055 below the control. On the 156-tile subset it is the
  only model that holds up when the two dates differ in colour (0.550 against 0.434 to 0.513 for the others) and it loses the least under the whole-scene rotations
  relative to its own clean score, but in absolute terms it is below the augmentation-only run on every row except the colour-difference one.
- Conclusion: the expectation failed on the clean score (more than 0.01 lower), so by the rule written above the augmentation is too strong. Next: a milder run that
  keeps E16's misalignment augmentation and adds only the independent colour changes of pre and post at reduced strength (`--aug-strength 0.5`), without any-angle
  rotation, zoom or perspective, to fix the colour weakness of the augmentation-only model without its cost. Single seed.

### E18b misalignment augmentation plus mild colour (started 2026-11-08, `scripts/next_siamese_colour.sh`, run `S_r34_paired_augcol`)
- Why: E16 made the misalignment-augmentation-only recipe the best candidate (clean score equal to the best, most robust to misregistration), but it is the weakest model when
  the two dates differ in colour (0.434 against 0.497 for the control). E18 fixed that (0.550) but its any-angle rotation, zoom and perspective cost about 0.05 of clean score.
- Setup: the E16 augmentation-only recipe (continue E14 for 30 epochs, cosine lr 8e-5, pre-image misregistration p 0.6, 24 px, 4 degrees, 4%) plus `--aug colour
  --aug-strength 0.5`: the original geometry (flips, quarter turns, crop inside the tile, checked by `tests/test_augment.py`) and independent colour changes of pre and
  post at half the E18 strength. Test, hold and the robustness table afterwards. Single seed.
- Expected, written before the run: clean test and hold within 0.01 of the augmentation-only run (0.622 / 0.643); the different-colour row clearly above 0.434 (at least
  0.50); the shift, rotation, zoom and perspective rows within 0.02 of the augmentation-only run. If the clean score drops by more than 0.01, colour augmentation at this
  strength is not worth it and the augmentation-only recipe stays the candidate.
- Result (2026-11-08): test 0.574, hold 0.607 (minor 0.298, major 0.612, destroyed 0.623, loc 0.751), 0.048 / 0.036 below the augmentation-only run. On the 156-tile
  subset the different-colour row rose from 0.434 to 0.485 (target 0.50 not reached); every other row is lower than for the augmentation-only run (unmoved 0.615
  against 0.651, shift 32 px 0.480 against 0.499, rotation 5 deg 0.475 against 0.486, perspective 0.529 against 0.557).
- Conclusion: the expectation failed. Even at half strength the colour changes cost about 0.04 to 0.05 of clean score, as in E18, so the cost comes from the colour
  part, not only from E18's geometry. The augmentation-only recipe (`S_r34_paired_aug`) stays the candidate; colour robustness is left to input checks (a warning
  when the two images differ strongly in colour) rather than training. Next: the strong-baseline replication (`notebooks/strong_baseline_replication.ipynb`).

### E19 out-of-fold results over the whole dataset, plain against hazard-conditioned (prepared 2026-11-04, `scripts/next_siamese_cv.sh`, not started)
- Why: Hafner et al. 2025 (DisasterAdaptiveNet, IJAEOG 143:104756) report that the same Siamese ResNet-34 U-Net that scores 0.739 on the xView2 split scores 0.483 when whole events are held
  out (damage F1 0.691 to 0.349; minor 0.18, major 0.29), and that a hazard-type conditioning (FiLM on the post-image features, five hazards) lifts the event-held-out score to 0.541
  (damage F1 0.431) at the same size, but only +0.011 on the xView2 split. All of E14 to E18 are on the xView2 split (same events in training and scoring); the paper also finds that Woolsey
  fire (tier3) and Socal fire (test/hold) are one fire in overlapping tiles, so our Socal test and hold tiles are probably leaked by training on train+tier3. The app needs the
  number for a new disaster, and the full dataset to produce it.
- Setup: the five event-grouped folds of `configs/pair_splits.csv` (11,034 pairs, 19 events; Socal and Woolsey fire together, both tsunamis together). For fold k, train from ImageNet on every
  pair outside fold k (all four xBD subsets; 10% of those for checkpoint selection) and score fold k per event; `src/oof_report.py` adds the TP/FP/FN counts of the folds, so the pooled
  score is the xView2 score of the full dataset with every pair scored by a model that never saw its event. Two variants, same recipe (40 epochs, lr 2e-4 cosine, 2 GPUs x batch 2, no
  robust augmentation): plain, and `--film` (embedding of the hazard type, six hazards plus "unknown", gamma and beta from two small MLPs, identity at the start; 20% of training pairs
  with the hazard given as unknown). Held-out events whose hazard does not occur in the training pool (both volcanoes in fold 3, both tsunamis in fold 0, the earthquake in fold 4)
  are scored with the hazard unknown; the conditioned network is also scored with the hazard unknown everywhere. Order: fold 0 plain, fold 0 film, fold 1 plain, ... so the comparison
  is readable after two folds. Estimated 9 to 10 hours per run from the E16 epoch time (14 min with 2 GPUs), about 45 hours per variant; starts after the E16 and E18 queues.
- Expected, written before the run: pooled out-of-fold score clearly below the xView2-split numbers (0.62 to 0.64), with minor and major F1 the lowest; the conditioned variant
  above the plain one by 0.03 to 0.06 in pooled score, mostly through minor and major F1, and equal to it within 0.01 with the hazard unknown. If the conditioned variant gains less than
  0.02 on folds 0 and 1, the remaining folds of that variant are skipped. Code: `PerilFiLM` and `--film/--holdout-fold` in `src/seg_benchmark.py`, checked by `tests/test_film.py`
  (starts as the plain network, old checkpoints load, folds disjoint by event, pooled counts equal the whole-set score).
- Result: pending.

### X8 street-map offset study (finished 2026-11-02, `app/scripts/measure_offset_study.py`, results `reports/offset_study.md` and `.csv`)
- Question: how far is each xBD tile from the street map, and how much does that vary between tiles, so that the map offset the app lets an analyst set has a measured size?
- Setup: 27 hold tiles (3 per event, those with the most buildings). The OpenStreetMap buildings are drawn into the image grid and slid over the image edges (`api/geocal.measure`, the method behind the Align menu); each tile gets a measured east and north offset in metres, how sharp the match is, how much the before and after images disagree, whether the match is called clear, and how many OpenStreetMap buildings were used. Tiles without enough OpenStreetMap buildings are listed with the reason.
- Result: 16 of 27 tiles measurable, 7 clear matches, 11 not measurable (too few OpenStreetMap buildings, as in Hurricane Harvey tile 475, or no agreement). Over the 16 measured tiles the median offset is 12.2 m east and 4.5 m north; length median 22.6 m, 90th percentile 30.8 m, largest 37.6 m; spread of 16.4 m (east) and 12.5 m (north). Over the 7 clear matches: median 15.3 m east, 5.4 m north, length median 17.5 m, largest 37.6 m.
- Reading: xBD imagery and the street map disagree by tens of metres, and not by one constant: the spread between tiles is about as large as the median. A single country-wide correction is therefore not justified; the per-assessment offset measured in the app is the right tool, and alerts placed on a street map need the offset stated (the position flag in the app does this). Limits: 16 measurable tiles, OpenStreetMap coverage differs between places, and the offset is a measurement against another map, not against ground truth.


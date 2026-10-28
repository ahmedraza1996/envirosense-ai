# Results log

All runs: ResNet-18 (ImageNet), crop = 2x building side (min 48 px) -> 96 px + footprint mask channel,
class-balanced sampling (count^-0.5), 10 epochs x 100k samples, batch 64, FP32, seed 0. Single seed unless noted.
Macro-F1 = mean of the 4 class F1 values. Run folders: `runs/<name>/` on the VM.

## 1. Official xBD splits (in-distribution sanity check)

Train = train + tier3, checkpoint selection = official test, score = official hold (same 10 events as train).

| Model | Macro-F1 | No-damage | Minor | Major | Destroyed | Run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A post-only | 0.725 | 0.920 | 0.610 | 0.607 | 0.765 | A_r18_official |
| B paired | **0.759** | 0.935 | 0.628 | 0.662 | 0.810 | B_r18_official |

Comparable range to published xBD damage F1 (about 0.73 to 0.78), but not directly comparable: we use the
annotated footprints and score per building, published scores use predicted pixels.

## 2. Unseen events, first attempt (superseded)

Test fold 3 untouched; checkpoint selection on event fold 4 (hurricane-matthew, mexico-earthquake, portugal-wildfire).

| Model | Val macro-F1 | No-damage | Minor | Major | Destroyed | Run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A post-only | 0.359 | 0.886 | 0.074 | 0.069 | 0.408 | A_r18_dev |
| B paired | 0.364 | 0.843 | 0.165 | 0.025 | 0.421 | B_r18_dev |

Findings: Matthew minor damage mostly predicted as no-damage (accuracy 32%); many Mexico-earthquake no-damage
buildings flagged as destroyed/major (the only earthquake event, absent from training); validation macro-F1
fluctuated 0.27 to 0.36 between epochs. Selection on an unseen-event fold is too noisy, and some folds hold out a
whole hazard type. Superseded by selection on held-out pairs of the training events (`--val-mode pairs`).

## 3. Unseen events, fold 3 test, pair validation

Test fold 3 = guatemala-volcano, hurricane-florence, joplin-tornado, lower-puna-volcano, midwest-flooding,
moore-tornado, tuscaloosa-tornado (never seen in training). Checkpoint selection on 10% held-out pairs of the
training events.

| Model | Val macro-F1 (seen events) | Test macro-F1 (unseen) | No-damage | Minor | Major | Destroyed | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A post-only | 0.681 | 0.492 | 0.842 | 0.223 | 0.152 | 0.752 | A_r18_f3_s0 |
| B paired | 0.723 | **0.512** | 0.799 | 0.237 | 0.230 | 0.781 | B_r18_f3_s0 |

About 0.2 macro-F1 is lost moving to unseen events; minor and major damage collapse, destroyed holds.
B is ahead of A in both protocols (+3.4 official, +2.0 unseen), largest on major damage. Single seed: needs
repeated seeds and the other folds before it is a finding.

## 4. YOLO26n-seg on 512 tiles (validation = event fold 4, unseen events)

Trained 25 epochs at 512 px (1024 tiles cut into 4), batch 8, FP32, GPU memory capped at 60%; best epoch 15
for both (early stopping). Validation fold 4 = hurricane-matthew, mexico-earthquake, portugal-wildfire.
Metrics are Ultralytics instance-level precision/recall/mAP at IoU 0.5.

| Model | Box P | Box R | Box mAP50 | Mask P | Mask R | Mask mAP50 | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Building finder (1 class) | 0.389 | 0.272 | 0.242 | 0.364 | 0.229 | 0.196 | runs/yolo/Y_building_n512 |
| Direct damage (4 classes) | 0.135 | 0.085 | 0.065 | 0.136 | 0.072 | 0.054 | runs/yolo/Y_damage_n512 |

Both are weak on unseen dense events. Pending: building-level recall and pixel F1 against xBD footprints on the
unseen test fold, and a larger model (YOLO26s) within the memory cap.

## 5. Full-image benchmark (xView2 protocol), post-only U-Net

U-Net ResNet-34 (ImageNet) on the original 1024 post images and official target masks; trained on random 512
crops of train + tier3 (8,252 pairs, 10% held out for checkpoint selection), batch 4, AdamW 2e-4 cosine, 40 epochs,
loss = BCE + Dice (buildings) + weighted CE + Dice over all 4 damage classes. Official xView2 scoring.
Best checkpoint: epoch 29 (val score 0.40). Run: S_r34_post.

| Split | Score | Loc F1 | Damage F1 | No-damage | Minor | Major | Destroyed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 0.347 | 0.649 | 0.217 | 0.529 | 0.132 | 0.142 | 0.522 |
| test + flip TTA | 0.347 | 0.648 | 0.218 | 0.529 | 0.133 | 0.142 | 0.525 |
| hold | 0.369 | 0.651 | 0.248 | 0.549 | 0.157 | 0.163 | 0.564 |
| hold + flip TTA | 0.371 | 0.650 | 0.251 | 0.550 | 0.157 | 0.168 | 0.564 |

Published on test (pre + post): 1st-place ensemble 0.804 (loc 0.862, dmg 0.779); 1st-place single ResNet-34
0.770 (loc 0.854, dmg 0.734); Gerard et al. simplified baseline 0.73. Post-only cannot localize destroyed
buildings from rubble and cannot see flood damage under intact roofs; minor/major stay low.

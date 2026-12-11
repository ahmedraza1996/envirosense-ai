# Model card: S_r34_paired_mis

Written 2026-12-11 15:02 UTC by `src/model_card.py` from the run's own records. Do not edit by hand.

## 1. Model details
- Network: Siamese U-Net, resnet34 encoder, mode `paired`; 30 epochs, batch 4, learning rate 8e-05 (cosine).
- Training changes: misalignment p=0.6, augmentation `default`, class weights 1,1.5,1,1, continued from `runs/S_r34_paired_ext/last.pt`.
- Code version `d4e0610a10a2b38802c03e9caeeefbb3fca9a72c` (with uncommitted changes in src); data split hash `not recorded`; seed 0.
- Command: `src/seg_benchmark.py --name S_r34_paired_mis --mode paired --epochs 30 --bs 4 --lr 8e-5 --lr-schedule cosine --dice all --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04 --class-boost 1,1.5,1,1 --resume runs/S_r34_paired_ext/last.pt --eval-test`; started 2026-11-02 01:56:16 UTC.

## 2. Intended use
- Decision support for analysts triaging building damage from before and after optical satellite images (app/governance/intended_use.md).
- Not for dispatch, safety, insurance or legal decisions; every alert is a draft until a person confirms it.

## 3. Training and evaluation data
- xBD train + tier3: 8252 pairs for training, 916 for picking the checkpoint (frozen in configs/pair_splits.csv).
- Scored on the official xBD test (933 pairs) and hold (933 pairs) splits. They contain the same disasters as training (in-distribution).

## 4. Results (xView2 score = 0.3 x building F1 + 0.7 x damage F1)

| Split | Score | Building F1 | Damage F1 | no-damage | minor-damage | major-damage | destroyed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 0.625 | 0.776 | 0.561 | 0.773 | 0.371 | 0.636 | 0.636 |
| hold | 0.644 | 0.776 | 0.588 | 0.765 | 0.418 | 0.599 | 0.696 |
| test_tta | 0.630 | 0.779 | 0.566 | 0.774 | 0.374 | 0.649 | 0.638 |
| hold_tta | 0.648 | 0.780 | 0.591 | 0.767 | 0.418 | 0.607 | 0.699 |

- Repeated with other seeds: no (single training run: differences under about 0.01 may be noise).
- Disasters never seen in training: mean not measured, lowest event not measured.

## 5. Robustness (share of the score kept on 156 hold tiles)
- Before image shifted 8 px (4 m): 0.955; rotated 2 degrees: 0.895.

## 6. Calibration (validation pairs)
- Expected calibration error 0.056; error among pixels above 70% confidence 0.061.

## 7. Limits
- Minor damage is the weakest class; flood damage under intact roofs is not visible from above; quality drops on disasters unlike the training set;
  misaligned before and after images lower the score (section 5).

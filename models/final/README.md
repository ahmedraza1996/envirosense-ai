# Final model: Siamese U-Net with misalignment augmentation (M9, run `S_r34_paired_mis`)

This is the model EnviroSense uses (the app's approved default, `unet_paired_mis`). It finds buildings in an after-disaster image and grades
each building pixel as no damage, minor, major or destroyed, comparing it with the before image.

| File | What it is |
| --- | --- |
| `best.pt` | weights at the best validation score (97.9 MB, not in git: get it with `sh scripts/get_models.sh`) |
| `config.json` | every training setting, the command, code version and seed |
| `test_metrics.json` | xView2 scores on the test and hold splits, with and without test-time augmentation |
| `robustness.json` | score kept when the before image is shifted, rotated or scaled |
| `registration_effect.json` | how much image registration gives back on misaligned pairs |
| `calibration.json` | expected calibration error and error above the 0.7 review threshold |
| `model_card.md` | the model card, written from the files above by `src/model_card.py` |

`best.pt` SHA-256: `aac9c1f305f1389e005e8d0c00f7523e0a787074e4f052df4c81ec309dfacb38`

**Results:** xView2 score 0.625 on test and 0.644 on hold; building F1 0.776; minor damage is the weakest class (F1 0.37 on test).

**Use it:**
```sh
uv run python scripts/predict.py --pre before.png --post after.png          # predict.py reads runs/S_r34_paired_mis/best.pt
```
The same files are in `runs/S_r34_paired_mis/`, which the app and the scripts read. This folder is the copy to hand on. Check a download with
`shasum -a 256 models/final/best.pt`.

# EnviroSense: building damage from before/after satellite images

Trains and evaluates models that find buildings in a satellite image taken after a disaster and grade each one: no damage, minor, major or destroyed.
Data: [xBD](https://xview2.org) (19 disasters, 22,068 image pairs). The web application lives in a second repo, [envirosense-app](https://github.com/ahmedraza1996/envirosense-app),
checked out inside this one at `app/`.

**Best model so far:** Siamese U-Net (ResNet-34) with misalignment augmentation, xView2 score **0.625 test / 0.644 hold** (`runs/S_r34_paired_mis`, approved in the app).
Every training iteration and its effect: `notebooks/ablation_study.ipynb`; the full record: `reports/experiment_log.md`.

## Quick start (about 10 minutes, macOS or Linux)

1. **Install uv** (it installs the right Python and every package):
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Get the code**:
   ```sh
   git clone git@github.com:ahmedraza1996/envirosense-ai.git envirosense
   cd envirosense
   uv sync
   ```
   On Linux and Windows this installs PyTorch with CUDA (it also runs without a GPU); on macOS the standard build, which uses the Apple GPU.
3. **Get the trained models and demo images** (too large for git, so they are attached to a GitHub release). This needs the GitHub CLI, signed in:
   ```sh
   brew install gh        # or see https://cli.github.com
   gh auth login
   sh scripts/get_models.sh
   ```
   Without the CLI: download the files of release `models-v1` from the repo's **Releases** page into a folder `release/`, then unpack them with
   `tar -xzf release/S_r34_paired_mis.tar.gz -C runs` (same for the other model) and `tar -xzf release/demo_set_images.tar.gz`.
4. **Try the model** on a before/after pair:
   ```sh
   uv run python scripts/predict.py --pre demo_set/02_hurricane-michael/pre.jpg --post demo_set/02_hurricane-michael/post.jpg
   ```
   It writes `predictions/damage_map.png` (green no damage, yellow minor, orange major, red destroyed) and prints the share of each class.
   Any pair of images of the same area at about 0.3 to 1 m per pixel works.

That is all you need to use the models. The steps below are only for training and evaluation.

## Training and evaluation (needs the xBD dataset and an NVIDIA GPU)

1. Register at [xview2.org](https://xview2.org) and download the five archives listed in `configs/xbd_sha1.txt` into `data/xbd/_archives/`.
2. Check and unpack them, then make the tier3 masks (xBD ships tier3 without them):
   ```sh
   sh scripts/verify_xbd.sh
   for f in train_images_labels_targets.tar.gz tier3.tar.gz test_images_labels_targets.tar.gz hold_images_labels_targets.tar.gz; do sh scripts/extract_xbd.sh $f; done
   uv run python src/make_targets.py
   ```
   The frozen train/validation/test assignment of every pair is already in `configs/pair_splits.csv`.
3. Train a model (about 7 to 10 hours on two Tesla P40):
   ```sh
   uv run python src/seg_benchmark.py --name my_run --mode paired --epochs 40 --bs 4 --lr-schedule cosine --dice all --eval-test
   ```
   Results go to `runs/my_run/` (`best.pt`, `config.json`, `test_metrics.json`). The exact command of every past run is in its `config.json` and in
   `reports/experiment_log.md`.
4. Compare all models: open `notebooks/ablation_study.ipynb` (or run it headless:
   `uv run jupyter nbconvert --to notebook --execute notebooks/ablation_study.ipynb --output-dir runs/ablation`).
5. Re-train the published strong baseline: `notebooks/strong_baseline_replication.ipynb`.

Long jobs on a server: `sh scripts/bg.sh NAME command...` keeps them running after you log out (log in `runs/logs/NAME.log`).

## Layout
| Folder | What is in it | In git |
| --- | --- | --- |
| `src/` | data, models, training, evaluation | yes |
| `scripts/` | set-up, model download, prediction, long-job helpers | yes |
| `notebooks/` | ablation study, strong-baseline replication, training demo | yes |
| `reports/` | experiment log, audit, results tables | yes |
| `configs/` | frozen data splits, archive checksums | yes |
| `runs/` | trained models and their metrics | no (release) |
| `data/` | xBD images and labels | no (xview2.org) |
| `app/` | the web application ([envirosense-app](https://github.com/ahmedraza1996/envirosense-app)) | separate repo |

## Run the web application
```sh
git clone git@github.com:ahmedraza1996/envirosense-app.git app
```
then follow `app/README.md` (a database in Docker, one build command, one start command).

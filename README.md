# EnviroSense: building damage from before/after satellite images

EnviroSense finds the buildings in a satellite image taken after a disaster and grades each one as no damage, minor, major or destroyed. It turns
the severe damage into draft area alerts that people review and export. A governance layer covers the whole life cycle, and three agents assist the
reviewers (an OpenAI-compatible language model of your choice).

There are two repositories, one inside the other:

| Repository | What is in it |
| --- | --- |
| **envirosense-ai** (this one) | training and evaluation code, data splits, experiment log, the paper |
| **envirosense-app** | the web application (FastAPI + React + PostgreSQL), governance and the agents; checked out at `app/` inside this one |

Data: [xBD](https://xview2.org) (19 disasters, 22,068 image pairs). You only need it to train or to evaluate; using the models does not.

## The final model

**Siamese U-Net, ResNet-34 encoder, trained with misaligned pairs and a 1.5× weight on minor damage** (run `S_r34_paired_mis`, M9 in the paper).

| Split | xView2 score | Building F1 | Damage F1 | No damage | Minor | Major | Destroyed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test (933 pairs) | 0.625 | 0.776 | 0.561 | 0.773 | 0.371 | 0.636 | 0.636 |
| hold (933 pairs) | 0.644 | 0.776 | 0.588 | 0.765 | 0.418 | 0.599 | 0.696 |

xView2 score = 0.3 × building F1 + 0.7 × damage F1, where damage F1 is the harmonic mean of the four class F1 values (so the weakest
class, minor damage, pulls it down most). Test and hold contain the same 10 disasters as training, so expect lower scores on a new disaster.

The final weights are kept in `models/final/` (`best.pt`, with the run's settings, metrics and model card), and the same files are in
`runs/S_r34_paired_mis/`, which the app and the scripts read. Every other trained model is under `runs/` (table at the end).

## Set up (macOS or Linux, about 15 minutes)

You need `git`, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and every package), and for the web application
[Docker Desktop](https://www.docker.com/products/docker-desktop/). A GPU is optional: the app runs on the CPU, and training needs an NVIDIA GPU.

1. **Install uv**
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Get both repositories, the app inside the AI repo**
   ```sh
   git clone git@github.com:ahmedraza1996/envirosense-ai.git envirosense
   cd envirosense
   git clone git@github.com:ahmedraza1996/envirosense-app.git app
   uv sync
   ```
   On Linux and Windows `uv sync` installs PyTorch with CUDA (it also runs without a GPU). On macOS it installs the standard build, which uses the Apple GPU.
3. **Get the trained models and the demo images.** They are too large for git, so they are attached to a GitHub release. This needs the GitHub CLI, signed in:
   ```sh
   brew install gh        # or see https://cli.github.com
   gh auth login
   sh scripts/get_models.sh
   ```
   Without the CLI, download the files of release `models-v1` from the repository's **Releases** page into a folder `release/`, then unpack them:
   `tar -xzf release/S_r34_paired_mis.tar.gz -C runs` (the same for the other model) and `tar -xzf release/demo_set_images.tar.gz`.
4. **Try the model on a before/after pair**
   ```sh
   uv run python scripts/predict.py --pre demo_set/02_hurricane-michael/pre.jpg --post demo_set/02_hurricane-michael/post.jpg
   ```
   It writes `predictions/damage_map.png` (green no damage, yellow minor, orange major, red destroyed) and prints the share of each class.
   Any pair of images of the same area at about 0.3 to 1 m per pixel works. `--run <folder under runs/>` picks another model.

That is all you need to use the model. Continue below for the web application.

## Run the web application

From the project root (`envirosense/`), with Docker Desktop running:

```sh
sh app/scripts/db_docker.sh                                   # 1. PostgreSQL + PostGIS in Docker; writes the connection strings to .env.db
(cd app && uv run alembic -c alembic.ini upgrade head)        # 2. create the tables
sh app/scripts/setup_node.sh                                  # 3. Node 22 inside the project (once)
(cd app/web && PATH="../../.cache/node/bin:$PATH" npm ci && PATH="../../.cache/node/bin:$PATH" npm run build)   # 4. build the web pages
cp app/.env.example app/.env && chmod 600 app/.env            # 5. settings (edit it: see the next section)
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000  # 6. start
```

Open http://127.0.0.1:8000 and pick one of the demo accounts on the sign-in page (see `app/docs/operations.md`). Uploads work with any
before/after pair, for example the folders in `demo_set/`. The **Events** page also needs the xBD dataset in `data/`. Next time only step 6 is needed.

**Before any real use:** set `ENVIROSENSE_DEMO_ACCOUNTS=0` in `app/.env`, so the demo accounts and their shared password are switched off, and set
your own `ENVIROSENSE_ADMIN_USER` / `ENVIROSENSE_ADMIN_PASSWORD` before the first start.

## Connect a language model (for the agents)

The damage model does not use a language model. Only the three agents on the **Agents** page do (report drafter, incident investigator, audit
assistant). They call any **OpenAI-compatible** chat-completions server through the official `openai` Python client: we run open-weight Qwen models
on our own GPUStack server, but vLLM, SGLang, Ollama, LM Studio, OpenRouter or OpenAI itself work the same way.

Edit `app/.env` (made from [`app/.env.example`](https://github.com/ahmedraza1996/envirosense-app/blob/main/.env.example) in step 5):

```sh
LLM_BASE_URL=https://api.openai.com/v1     # your server's base URL, ending in /v1
LLM_API_KEY=<your key>                     # any text for a local server without keys
MODEL_NAME=gpt-4.1                         # main model: needs tool calling and JSON-schema output
AGENT_MODEL_FAST=gpt-4.1-mini              # cheaper model for short steps
GUARD_MODEL=gpt-4.1-mini                   # prompt-injection check on untrusted text
LLM_FLAVOUR=openai                         # vllm (GPUStack, vLLM, SGLang), openai, or basic (Ollama, LM Studio, OpenRouter, others)
```

`LLM_FLAVOUR` only decides which optional request fields are sent (`max_tokens` or `max_completion_tokens`, `reasoning_effort`, and a switch that
turns a Qwen model's thinking off). The template has examples for each kind of server. Then start the agent services next to the app:

```sh
sh app/scripts/agents.sh start      # tool server :8104, agents :8101-8103 on 127.0.0.1; also: stop, status
```

An agent version is used only after two administrators release it on the Agents page (its pass marks are in `app/governance/agent_acceptance_criteria.json`).
The agents have no database access: they read through a read-only tool server, every number they write is checked against the recorded tool
results, and a person accepts, edits or rejects each output. Details: `app/docs/agentic_ai_plan.md`.

## Train and evaluate (needs the xBD dataset and an NVIDIA GPU)

1. Register at [xview2.org](https://xview2.org) and download the five archives listed in `configs/xbd_sha1.txt` into `data/xbd/_archives/`.
2. Check and unpack them, then make the tier3 masks (xBD ships tier3 without them):
   ```sh
   sh scripts/verify_xbd.sh
   for f in train_images_labels_targets.tar.gz tier3.tar.gz test_images_labels_targets.tar.gz hold_images_labels_targets.tar.gz; do sh scripts/extract_xbd.sh $f; done
   uv run python src/make_targets.py
   ```
   The frozen train/validation/test assignment of every pair is in `configs/pair_splits.csv`.
3. Train a model (about 7 to 10 hours on two Tesla P40):
   ```sh
   uv run python src/seg_benchmark.py --name my_run --mode paired --epochs 40 --bs 4 --lr-schedule cosine --dice all --eval-test
   ```
   Results go to `runs/my_run/` (`best.pt`, `config.json`, `test_metrics.json`). The exact command of every past run is in its `config.json` and
   in `reports/experiment_log.md`. `uv run python src/model_card.py --run my_run` writes its model card.
4. Compare all models: `notebooks/ablation_study.ipynb` (headless:
   `uv run jupyter nbconvert --to notebook --execute notebooks/ablation_study.ipynb --output-dir runs/ablation`).
5. Re-train the published strong baseline: `notebooks/strong_baseline_replication.ipynb`.

On a shared server, `sh scripts/bg.sh NAME command...` keeps a job running after you log out (log in `runs/logs/NAME.log`). Training caps
GPU memory at 60% and stops cleanly when host memory runs low.

## All trained models

Full-image models (`src/seg_benchmark.py`), scored with the xView2 score on the test split. M-numbers are the paper's (Tables I and II).

| Paper | Run folder | What changed | Test | Hold |
| --- | --- | --- | --- | --- |
| M1 | `S_r34_post_const` | after image only, constant learning rate | 0.244 | 0.239 |
| M2 | `S_r34_post` | after image only, cosine schedule, Dice on all grades | 0.347 | 0.369 |
| M3 | `S_r34_early` | before and after stacked as 6 channels (early fusion) | 0.297 | 0.318 |
| M4 | `S_r34_paired` | Siamese, shared weights | 0.526 | 0.568 |
| M5 | `S_r34_paired_ext` | M4 trained 40 more epochs | 0.591 | 0.623 |
| M6 | `S_r34_paired_ctl` | M5 + 30 epochs, no change (control) | 0.622 | 0.643 |
| M7 | `S_r34_paired_wgt` | M5 + 30 epochs, minor weight ×1.5 | 0.606 | 0.631 |
| M8 | `S_r34_paired_aug` | M5 + 30 epochs, misaligned pairs | 0.622 | 0.643 |
| **M9** | **`S_r34_paired_mis`** | **M5 + 30 epochs, both: the final model** | **0.625** | **0.644** |
| M10 | `S_r34_paired_rob` | M9 recipe + any-angle rotation, perspective, colour | 0.575 | 0.588 |
| M11 | `S_r34_paired_augcol` | M9 recipe + mild colour change | 0.574 | 0.607 |
| | `strong_baseline_replication` | replication of a published strong baseline | see its `test_metrics.json` | |
| | `S_ddp_smoke` | two-GPU smoke test, not a real model | | |

Other models: per-building crop classifiers (`src/train.py`): `A_r18_*` (after image only) and `B_r18_*` (Siamese ResNet-18), on the dev split,
the official split and unseen-event fold 3. YOLO segmentation baselines are in `runs/yolo/Y_building_n512` and `Y_damage_n512`.

Only `best.pt` (the weights at the best validation score) is kept for each run. The `last.pt` files, which also hold the optimiser state and
are only needed to resume training, stay on the training server.

## Proof of training

[`reports/training_evidence/`](reports/training_evidence/README.md) holds what the training runs wrote themselves on the training server
(2 × Tesla P40): for every model the exact command, code version, start time and per-epoch log (loss, minutes, GPU memory, validation
scores), the console output of the jobs, the executed notebooks with their outputs, the commit history, and the SHA-256 of every weight file.
Its summary table and training curves are generated from those records by `scripts/make_training_evidence.py`. About 213 GPU hours over 20
models. To check that downloaded weights are the trained ones: `shasum -a 256 -c reports/training_evidence/weights_SHA256SUMS` from the models folder.

## Layout

| Folder | What is in it | In git |
| --- | --- | --- |
| `src/` | data, models, training, evaluation | yes |
| `scripts/` | set-up, model download, prediction, long-job helpers | yes |
| `notebooks/` | ablation study, strong-baseline replication, training demo | yes |
| `reports/` | experiment log, audit, results tables, training evidence | yes |
| `configs/` | frozen data splits, archive checksums | yes |
| `models/final/` | the final model, its settings, metrics and model card | the weights: no (release) |
| `runs/` | every trained model and its metrics | no (release) |
| `data/` | xBD images and labels | no (xview2.org) |
| `app/` | the web application ([envirosense-app](https://github.com/ahmedraza1996/envirosense-app)) | separate repository |

## Secrets

`app/.env` (language model key, app settings) and `.env.db` (database passwords) are git-ignored and should be readable only by you
(`chmod 600`). Never commit them. `app/.env.example` is the template.

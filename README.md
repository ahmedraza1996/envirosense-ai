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

The final model's settings, metrics and model card are in git in `models/final/`; its weights (`best.pt`, 93 MB) come from Google Drive
(set-up step 3) and are unpacked to `runs/S_r34_paired_mis/`, which the app and the scripts read, with a copy in `models/final/`.

## Set up (macOS or Linux, about 15 minutes)

You need `git`, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and every package), and for the web application
[Docker Desktop](https://www.docker.com/products/docker-desktop/). A GPU is optional: the app runs on the CPU, and training needs an NVIDIA GPU.

1. **Install uv**
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Get both repositories, the app inside the AI repo**
   ```sh
   git clone https://github.com/ahmedraza1996/envirosense-ai.git envirosense
   cd envirosense
   git clone https://github.com/ahmedraza1996/envirosense-app.git app
   uv sync
   ```
   On Linux and Windows `uv sync` installs PyTorch with CUDA (it also runs without a GPU). On macOS it installs the standard build, which uses the Apple GPU.
3. **Get the trained model.** It is too large for git and is shared from Google Drive
   ([final_trained_model](https://drive.google.com/drive/folders/1va__yo823byLFcchk1z-8VigsmmTk1Ko)); the example images are in git:
   ```sh
   sh scripts/get_models.sh          # the final model, 98 MB
   ```
   The script downloads `best.pt`, checks its SHA-256 and puts it in `runs/S_r34_paired_mis/` and `models/final/` (see
   [Where the models go](#where-the-models-go)). If the download is blocked, download `final_trained_model/best.pt` from the Drive folder
   by hand into `models/final/` and run the same command. All 20 trained models (1.4 GB) are available from the owner as
   `envirosense_all_models.zip`; put it in `release/` and run `sh scripts/get_models.sh all`.
4. **Try the model on a before/after pair**
   ```sh
   uv run python scripts/predict.py --pre demo_set/02_hurricane-michael/pre.jpg --post demo_set/02_hurricane-michael/post.jpg
   ```
   It writes `predictions/damage_map.png` (green no damage, yellow minor, orange major, red destroyed) and prints the share of each class.
   Any pair of images of the same area at about 0.3 to 1 m per pixel works. `--run <folder under runs/>` picks another model.

That is all you need to use the model. Continue below for the web application.

## Where the models go

Each trained model is a folder named after its run, holding the weights and the files the app reads with them:

```
envirosense/
  runs/                          <- the models folder (ENVIROSENSE_MODELS_DIR, default runs/)
    S_r34_paired_mis/            <- the final, approved model (app id unet_paired_mis)
      best.pt                       weights (93 MB, from Google Drive)
      config.json                   training settings and code version
      test_metrics.json             test and hold scores (the app needs this file next to best.pt)
      model_card.md, calibration.json, robustness.json, ...
    S_r34_paired_ext/ ...        <- other models (only with the all-models zip: sh scripts/get_models.sh all)
    yolo/Y_building_n512/weights/best.pt
  models/final/                  <- copy of the final model with its model card (metadata in git)
  demo_set/<event>/pre.jpg, post.jpg, pre.tif, post.tif
```

| Who reads it | Path | To change it |
| --- | --- | --- |
| The web app | `<models folder>/<run>/best.pt`; the default model is `S_r34_paired_mis` | `ENVIROSENSE_MODELS_DIR` in `app/.env` (absolute, or relative to `envirosense/`) |
| `scripts/predict.py` | `runs/S_r34_paired_mis/best.pt` | `--models-dir <folder>` or `ENVIROSENSE_MODELS_DIR`; `--run <folder>` for another model |
| Training and evaluation scripts | write to and read from `runs/<run>/` | `--name` / `--run` |

The app lists only the models whose folder is present, so with the final model alone it offers that one. To keep the weights elsewhere (a
data disk, for example), move the folders inside `runs/` there and set `ENVIROSENSE_MODELS_DIR=/that/folder` in `app/.env`.
To check that weights are the trained ones: `shasum -a 256 runs/S_r34_paired_mis/best.pt` gives
`aac9c1f305f1389e005e8d0c00f7523e0a787074e4f052df4c81ec309dfacb38`; the hashes of all models are in `reports/training_evidence/weights_SHA256SUMS`.

## Run the web application

From the project root (`envirosense/`), with Docker Desktop running:

```sh
sh app/scripts/db_docker.sh                                   # 1. PostgreSQL + PostGIS in Docker; writes the connection strings to .env.db (other port: ENVIROSENSE_DB_PORT=5441 sh ...)
(cd app && uv run alembic -c alembic.ini upgrade head)        # 2. create the tables
sh app/scripts/setup_node.sh                                  # 3. Node 22 inside the project (once)
(cd app/web && PATH="../../.cache/node/bin:$PATH" npm ci && PATH="../../.cache/node/bin:$PATH" npm run build)   # 4. build the web pages
cp app/.env.example app/.env && chmod 600 app/.env            # 5. settings: language model, models folder, admin (see below)
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000  # 6. start
```

Open http://127.0.0.1:8000 and pick one of the demo accounts on the sign-in page (see `app/docs/operations.md`). Uploads work with any
before/after pair, for example the folders in `demo_set/`. The **Events** and **Model check** pages compare against the xBD benchmark tiles, so they stay empty (with a note) until the xBD dataset is in `data/`; everything else works without it. Next time only step 6 is needed.

**Settings** (`app/.env`, from [`app/.env.example`](https://github.com/ahmedraza1996/envirosense-app/blob/main/.env.example); all optional
except the language model, which only the Agents page needs):

| Setting | What it does | Default |
| --- | --- | --- |
| `ENVIROSENSE_MODELS_DIR` | folder with the trained models ([Where the models go](#where-the-models-go)) | `runs/` |
| `LLM_BASE_URL`, `LLM_API_KEY`, `MODEL_NAME`, ... | language model for the agents ([next section](#connect-a-language-model-for-the-agents)) | none |
| `ENVIROSENSE_DEMO_ACCOUNTS` | `0` switches off the eight demo accounts and their shared password | `1` (on) |
| `ENVIROSENSE_ADMIN_USER`, `ENVIROSENSE_ADMIN_PASSWORD` | first administrator, created on the first start | `admin`, random password in `runs/app/auth/first_admin.txt` |
| `ENVIROSENSE_SECRET_KEY` | key that signs sessions (64 hex characters) | generated in `runs/app/auth/` |
| `APP_TORCH_THREADS` | CPU threads for inference | `2` |
| `REGISTRATION_DEVICE` | device for image registration: `cpu`, `cuda` or `mps` | `cpu` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | where to send agent traces (for example Jaeger at `http://127.0.0.1:4318`) | not sent |

The database connection strings are not in `app/.env`: step 1 writes them to `.env.db` in the project folder.

**Before any real use:** set `ENVIROSENSE_DEMO_ACCOUNTS=0` in `app/.env`, so the demo accounts and their shared password are switched off, and set
your own `ENVIROSENSE_ADMIN_USER` / `ENVIROSENSE_ADMIN_PASSWORD` before the first start.

## Try it: example images and your own

### Examples (nothing to prepare)

`demo_set/` comes with the repository: eight before/after pairs from eight disasters, and two stress cases (a misaligned before image, a
rotated map grid). Each folder holds the two images and a `metadata.json` with everything the upload needs.

1. Sign in (on a fresh install, any demo account on the sign-in page; an analyst account is the usual choice).
2. **Assessments → New assessment**, then **Start from an example** and pick one, for example *Santa Rosa Wildfire*. The images, name,
   disaster type, date, corner coordinates, source and licence are filled in.
3. Tick **I have the right to process these images** and press **Upload and check alignment**.
4. **Check the alignment**: swipe, blink or overlay the before and after images, then **Looks right: run the assessment**.
5. The result: every structure coloured by damage (green no damage, yellow minor, orange major, red destroyed; dashed = needs review) and
   the area alerts on the right. The **Colour** slider in the legend fades the colours, so you can see the roofs underneath; **Map** puts
   it all on the street map.

`demo_set/README.md` says what each example shows and what to expect. `ENVIROSENSE_EXAMPLES_DIR` in `app/.env` points to another folder
of examples laid out the same way.

### Your own images

Any pair of satellite or aerial images of the same area, one taken before the disaster and one after, works.

| Input | Required | What to give |
| --- | --- | --- |
| After image | yes | **GeoTIFF** (its location is read from the file, any projection), or **PNG/JPEG** plus its four corner coordinates |
| Before image | recommended | Same area, taken before the event, in the same two ways. It shows where the buildings stood. Left empty, the app searches its image archive (here: the xBD before-images, so only with the dataset installed) |
| Corner coordinates | PNG/JPEG only | West, south, east, north of the image in decimal degrees (WGS84), image north-up. Each image has its own corners |
| Ground resolution | – | About 0.3 to 1 m per pixel, like the training imagery. Images outside 0.25 to 0.9 m are resampled to 0.5 m; coarser than 1.2 m is accepted with a warning that damage classes are less reliable |
| Size | – | Up to 8192 px a side after resampling (about 4 km at 0.5 m). Large images are processed in blocks of 1024 px |
| Name, disaster type, event date | type: yes | Type is one of earthquake, fire, flooding, wind, tsunami, volcano, other. The before image must be taken before the event date |
| Source, licence | yes | Where the imagery comes from and the licence or agreement that allows its use (recorded with the assessment) |
| Rights | yes | Tick the box confirming you may process the images. Camera and device metadata are removed from the files on upload; the georeference is kept |

To avoid typing the corners, put a `metadata.json` next to your images and choose it in the dialog's **Metadata file** field. Every key is
optional; the format is the one the examples use:

```json
{
  "name": "Lahaina, west side",
  "disaster_type": "fire",
  "event_date": "2023-08-08",
  "after_corners":  {"west": -156.6870, "south": 20.8650, "east": -156.6760, "north": 20.8760},
  "before_corners": {"west": -156.6870, "south": 20.8650, "east": -156.6760, "north": 20.8760},
  "source": "Maxar Open Data",
  "licence": "CC BY-NC 4.0"
}
```

GeoTIFFs need no corners. To get one from a GIS: export the image as GeoTIFF (QGIS: right-click the layer → Export → Save As, format GeoTIFF).

Without the web app, `scripts/predict.py` runs the model on any two images of the same size and needs no coordinates:
`uv run python scripts/predict.py --pre before.jpg --post after.jpg` (see set-up step 4).

## Roles and the user journey

Every action needs a role that is allowed it, and some steps need two different people, so a full run-through switches accounts. The
demo accounts (password `abc12345`, listed on the sign-in page; turn them off with `ENVIROSENSE_DEMO_ACCOUNTS=0` for real use):

| Account | Role, unit | Sees (left menu) | Can do |
| --- | --- | --- | --- |
| `karachi.analyst1`, `karachi.analyst2` | Analyst, Karachi district team | Assessments, Events, Model check, Incidents | Upload imagery, run assessments, propose or dismiss alerts (own unit only) |
| `nda.officer`, `sindh.officer`, `punjab.officer` | Approving officer, national or provincial unit | The analyst screens, plus Monitoring, Agent runs | Everything an analyst can, plus confirm or retract alerts, export reports and GeoJSON, manage incidents, ask the agents for drafts. Sees its own unit and the units below it |
| `admin`, `nda.admin` | Administrator | Governance (model registry, thresholds, approvals, audit log, monitoring), Agents, Users, Units, Roles, Access review | Manage people and units, file and approve releases and threshold changes, run and suspend agents. **No imagery or alerts** (separation of duties) |
| `nda.auditor` | Auditor | Compliance, risk, data and decision registers, audit log, model registry, Agent runs | Read everything that shows how the system is governed, verify the audit chain, prepare the internal audit. Changes nothing, sees no imagery |

Changes that matter need two people: an analyst proposes and a **different** officer confirms an alert; one administrator files a model,
threshold or agent release and a **second** approves it. The database refuses the same person doing both.

**One disaster, start to finish:**

| Step | Account | Where |
| --- | --- | --- |
| 1. Upload and assess | `karachi.analyst1` | **Assessments → New assessment** → pick an example (or your own images) → tick the rights box → **Upload and check alignment** → check the overlay → **Looks right: run the assessment** |
| 2. Review the alerts | `karachi.analyst1` | Open the assessment → select an alert → look at the before/after evidence → **Propose for confirmation** (or **Dismiss** with a reason) |
| 3. Confirm | `nda.officer` | Same assessment → the proposed alert → **Confirm** (or **Return to draft**). The analyst cannot confirm their own proposal |
| 4. Report | `nda.officer` | **Situation report** or **Markdown** at the top of the assessment; **Draft with AI** for an agent-written draft (needs a released report drafter, below) |
| 5. Something looks wrong | anyone | **Incidents → Report an incident**; an officer or administrator assesses and closes it |
| 6. Check the record | `nda.auditor` | **Audit log** (verify the chain), **Compliance**, **Agent runs** |

**Testing the agents** (needs a language model, next section):

| Step | Account | Where |
| --- | --- | --- |
| 1. File the release | `admin` | **Agents** → Report drafter → **Release** (only possible when its release gate shows the pass marks met) |
| 2. Approve it | `nda.admin` | **Approvals** → the request → **Approve** |
| 3. Use it | `nda.officer` | An assessment → **Draft with AI**. Every number in the draft is checked against the agent's tool results; you accept, edit or reject it |
| 4. Audit assistant | `admin` then `nda.admin`, then `nda.auditor` | Release it the same way; then **Compliance → Prepare internal audit with AI** |
| 5. Inspect the run | `admin` or `nda.auditor` | **Agents** / **Agent runs**: steps, tool calls, checks, tokens, the human decision |

The incident investigator stays unreleased: it did not meet its pass marks.

## Notifications: who is told, and how

Monitoring that nobody hears about does nothing, so every event that needs a person reaches them twice: in the app (the bell at the top
right) and by email. Who is told is a table in the database (`gov.notify_rules`), not code, and the application can only read it.

| Event | Who is told | Escalation if nobody acts |
| --- | --- | --- |
| An analyst proposes a high-priority alert | Officers of that unit and the units above it | After 4 h, the officers one unit up |
| An officer confirms an alert | The unit's **responders** list (email), with location, area, structures and the limits of use; the analyst in the app | – |
| An officer retracts a confirmed alert | The responders, so nobody acts on it | – |
| An incident opens (by a person, or by monitoring: live precision below its floor, upload drift, rubber-stamp reviews, a broken audit chain, an agent failing its checks) | Incident managers; a serious one also the **supervisor** list | After 8 h a reminder; a serious incident not assessed in 24 h goes to the supervisor |
| A release or threshold change is filed | The administrators who may approve it (never the requester) | After 24 h a reminder |

- **Every message is a record.** `gov.notifications` keeps each message with its delivery state; the database refuses deleting one or
  changing what it said. Governance staff see them on **Notifications** (auditor, administrator), with the rules and the scheduler.
- **Nothing is sent twice, nobody is silently left out.** An email that cannot be delivered is retried, then marked failed; three failures
  in an hour open an incident. A person or list with no address uses `ENVIROSENSE_NOTIFY_DEFAULT_EMAIL`, and the message says whom it was
  meant for, so a demonstration works with one mailbox.
- **A message cannot approve anything.** It links into the page where the person acts, under the normal rules (two people, own unit).
- **Live monitoring runs on its own.** Every 5 minutes (threshold `scheduler_interval_s`) the app runs the monitoring checks, the
  reminders and the delivery; **Notifications → Run checks now** does it at once. `ENVIROSENSE_SCHEDULER=0` turns it off.

**Sending real email.** Without a mail server, emails are written to `runs/outbox/*.eml` (open them in any mail program) and nothing
leaves the machine. To send them, add to `app/.env` (git-ignored):

```
ENVIROSENSE_NOTIFY_DEFAULT_EMAIL=you@example.org
ENVIROSENSE_SMTP_HOST=smtp.gmail.com
ENVIROSENSE_SMTP_PORT=587
ENVIROSENSE_SMTP_USER=you@example.org
ENVIROSENSE_SMTP_PASSWORD=<an app password: Google account → Security → 2-Step Verification → App passwords>
ENVIROSENSE_SMTP_FROM=you@example.org
ENVIROSENSE_APP_URL=http://127.0.0.1:8000
```

Restart the app, then **account menu → Email for notifications → Send a test**. Each person can set their own address there.

**Demonstration scenarios:**

| Scenario | How to trigger it | What arrives |
| --- | --- | --- |
| A disaster | Steps 1–3 of the journey above | "Alert proposed" to the officers; on confirmation, "Confirmed damage alert" to the responders |
| A change needing a second person | `uv run python -m app.scripts.demo_notify approval` | "Approval needed" to the other administrator |
| Silence escalates | `uv run python -m app.scripts.demo_notify escalate` (judges the deadlines 25 h ahead) | Reminders, and an open serious incident to the supervisor |
| Tampering | `uv run python -m app.scripts.demo_notify tamper` | One audit entry is changed with the database owner's rights, the chain check opens a serious incident and people are emailed; the entry is then restored and the chain verifies again |
| A reviewer rubber-stamping | Confirm at least 10 alerts, more than half of them in under 5 s or without opening the evidence; the next scheduled check (or **Run checks now**) | "Many confirmations look like rubber stamps" incident to the incident managers |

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
| `models/final/` | the final model, its settings, metrics and model card | the weights: no (Google Drive) |
| `runs/` | every trained model and its metrics | no (Google Drive) |
| `data/` | xBD images and labels | no (xview2.org) |
| `app/` | the web application ([envirosense-app](https://github.com/ahmedraza1996/envirosense-app)) | separate repository |

## Secrets

`app/.env` (language model key, app settings) and `.env.db` (database passwords) are git-ignored and should be readable only by you
(`chmod 600`). Never commit them. `app/.env.example` is the template.

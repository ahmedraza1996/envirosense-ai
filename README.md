# envirosense-xbd

xBD building damage assessment: post-only vs paired (pre+post) models.

Layout
- src/        pipeline and model code
- configs/    experiment settings
- scripts/    gpu_check.py, bg.sh (run a job detached from SSH)
- notebooks/  audit and analysis
- reports/    audit report, results tables
- data/       xbd/ (raw), xbd_crops/ (extracted crops)   [not in git]
- runs/       checkpoints, metrics, logs/                 [not in git]

Setup: uv sync   (PyTorch cu126 build; Tesla P40 = sm_61 runs via the sm_60 kernels)
Check GPUs: uv run python scripts/gpu_check.py
Long jobs:  scripts/bg.sh NAME command...   (log in runs/logs/NAME.log)

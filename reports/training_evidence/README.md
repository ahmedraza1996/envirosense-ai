# Training evidence

Records written by the training runs themselves on the project's training server (2 × Tesla P40, `hardware.txt`), copied here unchanged.
This page is generated from them by `scripts/make_training_evidence.py`; nothing in it is typed by hand.

**How to check that a set of weights came from these runs:** every weight file's SHA-256 is in `weights_SHA256SUMS`. Download the
models (see the main README), then run `shasum -a 256 -c reports/training_evidence/weights_SHA256SUMS` from the models folder. Each run's
`config.json` holds the exact command, the code version (git commit) and the start time; `log.jsonl` holds one line per epoch (loss, minutes,
GPU memory, validation scores); `console_logs/` holds the full console output of the training jobs.

| Paper | Run | Started (UTC) | best.pt written (server time) | Epochs | GPU hours | Peak GPU GB | Result | Code | best.pt SHA-256 (first 16) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M01 | `S_r34_post_const` |  | 2026-10-29 02:11:11 | 40 | 16.0 | 9.0 | xView2 0.244 test, 0.239 hold |  | `3964e26f65de8d3f` |
| M02 | `S_r34_post` |  | 2026-10-28 15:24:53 | 40 | 9.0 | 8.9 | xView2 0.347 test, 0.369 hold |  | `ad0241216e57d89f` |
| M03 | `S_r34_early` | 2026-10-29 03:50:46 | 2026-10-29 10:38:06 | 40 | 15.4 | 9.1 | xView2 0.297 test, 0.318 hold | dc2d5aa | `67d171b4d95fdfe8` |
| M04 | `S_r34_paired` | 2026-10-29 13:57:14 | 2026-10-30 00:38:31 | 40 | 18.6 | 9.3 | xView2 0.526 test, 0.568 hold | 7e7738c | `a2e2e930d333f1f4` |
| M05 | `S_r34_paired_ext` | 2026-10-30 07:28:37 | 2026-10-30 16:52:13 | 40 | 19.3 | 9.3 | xView2 0.591 test, 0.623 hold | 44ec853 | `4b950494333e9ba5` |
| M06 | `S_r34_paired_ctl` | 2026-11-03 09:47:27 | 2026-11-02 18:16:03 | 30 | 14.4 | 9.3 | xView2 0.622 test, 0.643 hold | 638c92a | `9e6bfafec394d9f3` |
| M07 | `S_r34_paired_wgt` | 2026-11-03 20:42:22 | 2026-11-04 04:41:56 | 30 | 14.0 | 9.3 | xView2 0.606 test, 0.631 hold | 515baad | `0965cffab3f1eb0b` |
| M08 | `S_r34_paired_aug` | 2026-11-03 12:16:47 | 2026-11-03 17:06:12 | 30 | 14.1 | 9.3 | xView2 0.622 test, 0.643 hold | 638c92a | `5dc5411d42377137` |
| M09 | `S_r34_paired_mis` | 2026-11-02 01:56:16 | 2026-11-02 07:11:09 | 30 | 15.2 | 9.3 | xView2 0.625 test, 0.644 hold | d4e0610 | `aac9c1f305f1389e` |
| M10 | `S_r34_paired_rob` | 2026-11-04 05:08:13 | 2026-11-04 10:58:59 | 30 | 17.6 | 9.3 | xView2 0.575 test, 0.588 hold | 58d8e1a | `6ac192278456d377` |
| M11 | `S_r34_paired_augcol` | 2026-11-08 10:37:12 | 2026-11-08 18:18:52 | 30 | 17.3 | 9.3 | xView2 0.574 test, 0.607 hold | bb2a1df | `e989414dddd23711` |
|  | `A_r18_dev` |  | 2026-10-26 17:36:52 | 10 | 0.5 | 2.9 | macro-F1 0.359 (validation) |  | `f54cc8a2816a1079` |
|  | `A_r18_f3_s0` |  | 2026-10-26 22:05:48 | 10 | 0.5 | 2.9 | macro-F1 0.492 (78986 buildings) |  | `823a866de0b4cc44` |
|  | `A_r18_official` |  | 2026-10-26 18:56:25 | 10 | 0.5 | 2.9 | macro-F1 0.725 (53137 buildings) |  | `5330491bbab24e98` |
|  | `B_r18_dev` |  | 2026-10-26 18:00:55 | 10 | 0.9 | 3.5 | macro-F1 0.364 (validation) |  | `dd397bf9d59b8bd1` |
|  | `B_r18_f3_s0` |  | 2026-10-26 22:41:03 | 10 | 1.0 | 3.5 | macro-F1 0.512 (78986 buildings) |  | `38f9c5996991d377` |
|  | `B_r18_official` |  | 2026-10-26 19:31:59 | 10 | 1.0 | 3.5 | macro-F1 0.759 (53137 buildings) |  | `ef821b3c1e5af97b` |
|  | `Y_building_n512` |  | 2026-10-27 15:58:31 | 25 | 8.4 |  | mask mAP50 0.175 |  | `3f7d716ece6ae38e` |
|  | `Y_damage_n512` |  | 2026-10-27 19:49:57 | 25 | 12.2 |  | mask mAP50 0.051 |  | `4ae6f82be7b8da2a` |
|  | `strong_baseline_replication` |  | 2026-11-20 05:21:32 | 32 | 16.7 |  | val loss 0.4832 at epoch 32 |  | `56b401e6319b840b` |

Total: 20 trained models, about **213 GPU hours** (GPU hours = training minutes per epoch × GPUs, from the logs; evaluation
time not included). M5-M11 continue from earlier runs, so their epoch numbers in `log.jsonl` start where the earlier run ended.
*Started* is the last (re)start recorded in `config.json` (older runs did not record it); a run resumed after a crash can therefore show
a start after its `best.pt` time, because `best.pt` is only rewritten when the validation score improves.
`strong_baseline_replication`: epoch 31 spans a pause of the job and is left out of the GPU hours.
The final model is M09 (`S_r34_paired_mis`).

![Training curves](training_curves.png)

## What is in this folder

| Path | What it is |
| --- | --- |
| `notebooks_executed/EnviroSense_Training_and_Inference_Demo.ipynb` | executed notebook: data, a short training run, inference, with all outputs |
| `notebooks_executed/ablation_study_executed.ipynb` | executed ablation notebook (quick mode, `ABL_SMOKE=1`): the stored test and hold scores of every full-image model, and the per-tile pictures and figures on 12 hold tiles per model |
| `runs/<run>/` | each run's own records: `config.json`, `log.jsonl`, `test_metrics.json` and, where measured, robustness and calibration |
| `console_logs/` | console output of the training and evaluation jobs (YOLO logs gzipped) |
| `weights_SHA256SUMS` | SHA-256 of every `best.pt` |
| `weights_file_times.txt` | when each `best.pt` was written on the training server, and its size |
| `git_log.txt` | the training repository's commit history with dates |
| `hardware.txt` | the training server's GPUs and CPU |

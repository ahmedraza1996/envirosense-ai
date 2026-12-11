"""Summary of the training evidence in reports/training_evidence/: one row per trained model, read only from the records the runs wrote
themselves (config.json, log.jsonl, test_metrics.json, YOLO results.csv, the strong baseline's train_log.csv), the weight hashes and the
weight file times on the training server. Writes reports/training_evidence/README.md and training_curves.png. Nothing is typed by hand.

  uv run python scripts/make_training_evidence.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "reports" / "training_evidence"


def _jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip().startswith("{")] if p.exists() else []


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def hashes() -> dict:
    out = {}
    for line in (EV / "weights_SHA256SUMS").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        parts = Path(path).parts                       # ./all/<run>/best.pt or ./final/best.pt
        out[parts[-2]] = h
    return out


def file_times() -> dict:
    out = {}
    for line in (EV / "weights_file_times.txt").read_text().splitlines():
        t, _size, path = line.split()
        p = Path(path).parts                           # runs/<run>/best.pt or runs/yolo/<run>/weights/best.pt
        out[p[2] if p[1] == "yolo" else p[1]] = t.replace("T", " ")
    return out


def row(d: Path, sha: dict, times: dict) -> dict:
    name = d.name
    run = name.split("_", 1)[1] if name[:1] == "M" and name[1:3].isdigit() else name
    r = {"paper": name[:3] if run != name else "", "run": run, "folder": name, "sha": sha.get(name, ""), "finished": times.get(run, "")}
    cfg, log, tm = _json(d / "config.json"), _jsonl(d / "log.jsonl"), _json(d / "test_metrics.json")
    r["started"] = (cfg.get("started_utc") or "").replace("T", " ")[:19]
    r["commit"] = (cfg.get("git_commit") or "")[:7]
    if log:
        r["epochs"] = len(log)
        mins = sum(e.get("train_min", 0) for e in log) + sum(e.get("train_s", 0) for e in log) / 60
        r["gpu_h"] = mins / 60
        r["gpu_gb"] = max(e.get("gpu_peak_gb", 0) for e in log)
        r["gpus"] = cfg.get("world_size") or 1
    if "test" in tm and isinstance(tm["test"], dict) and "score" in tm["test"]:
        r["result"] = f"xView2 {tm['test']['score']:.3f} test, {tm.get('hold', {}).get('score', float('nan')):.3f} hold"
    elif "macro_f1" in tm:
        r["result"] = f"macro-F1 {tm['macro_f1']:.3f} ({tm.get('n', '?')} buildings)"
    elif (d / "val_metrics.json").exists():
        v = _json(d / "val_metrics.json")
        r["result"] = f"macro-F1 {v.get('macro_f1', float('nan')):.3f} (validation)"
    if (d / "results.csv").exists():                   # YOLO: cumulative seconds in column "time"
        rows = list(csv.DictReader((d / "results.csv").open()))
        rows = [{k.strip(): v for k, v in x.items()} for x in rows]
        r["epochs"], r["gpu_h"], r["gpus"] = len(rows), float(rows[-1]["time"]) / 3600, 1
        r["result"] = f"mask mAP50 {float(rows[-1]['metrics/mAP50(M)']):.3f}"
    if (d / "train_log.csv").exists():                 # strong baseline: epoch, lr, train loss, val loss, minutes
        rows = [x for x in csv.reader((d / "train_log.csv").open()) if x and x[0].isdigit()]
        mins = sorted(float(x[-1]) for x in rows)
        med = mins[len(mins) // 2]
        paused = [x[0] for x in rows if float(x[-1]) > 10 * med]       # an epoch that spans a pause of the job (kill -STOP) is not GPU time
        r["epochs"], r["gpus"] = len(rows), 1
        r["gpu_h"] = sum(float(x[-1]) for x in rows if x[0] not in paused) / 60
        r["result"] = f"val loss {float(rows[-1][3]):.4f} at epoch {rows[-1][0]}"
        if paused:
            r["note"] = f"epoch {', '.join(paused)} spans a pause of the job and is left out of the GPU hours"
    return r


def curves(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, d in enumerate(sorted((EV / "runs").glob("M*_S_r34_*"))):
        style = {"color": plt.cm.tab20(i / 11), "ls": "--" if i % 2 else "-"}     # 11 runs: distinct colours, alternate dashes
        log = _jsonl(d / "log.jsonl")
        if not log:
            continue
        ep = [e["epoch"] for e in log]
        a.plot(ep, [e["loss"] for e in log], lw=1, label=d.name[:3], **style)
        v = [(e["epoch"], e["val"]["score"]) for e in log if "val" in e]
        if v:
            b.plot(*zip(*v), lw=1, marker=".", ms=3, label=d.name[:3], **style)
    a.set(title="Training loss per epoch", xlabel="epoch", ylabel="loss")
    b.set(title="Validation xView2 score", xlabel="epoch", ylabel="score")
    for ax in (a, b):
        ax.grid(alpha=0.3)
    b.legend(fontsize=7, ncol=2)
    fig.suptitle("Full-image models M1-M11, as logged by src/seg_benchmark.py on the training server (2 x Tesla P40)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    sha, times = hashes(), file_times()
    rows = [row(d, sha, times) for d in sorted((EV / "runs").iterdir()) if d.is_dir()]
    rows.sort(key=lambda r: (r["paper"] == "", r["paper"], r["run"]))
    total = sum(r.get("gpu_h", 0) * r.get("gpus", 1) for r in rows)
    lines = [
        "# Training evidence",
        "",
        "Records written by the training runs themselves on the project's training server (2 × Tesla P40, `hardware.txt`), copied here unchanged.",
        "This page is generated from them by `scripts/make_training_evidence.py`; nothing in it is typed by hand.",
        "",
        "**How to check that a set of weights came from these runs:** every weight file's SHA-256 is in `weights_SHA256SUMS`. Download the",
        "models (see the main README), then run `shasum -a 256 -c reports/training_evidence/weights_SHA256SUMS` from the models folder. Each run's",
        "`config.json` holds the exact command, the code version (git commit) and the start time; `log.jsonl` holds one line per epoch (loss, minutes,",
        "GPU memory, validation scores); `console_logs/` holds the full console output of the training jobs.",
        "",
        "| Paper | Run | Started (UTC) | best.pt written (server time) | Epochs | GPU hours | Peak GPU GB | Result | Code | best.pt SHA-256 (first 16) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        gh = f"{r['gpu_h'] * r.get('gpus', 1):.1f}" if "gpu_h" in r else ""
        gb = f"{r['gpu_gb']:.1f}" if r.get("gpu_gb") else ""
        lines.append(f"| {r['paper']} | `{r['run']}` | {r['started']} | {r['finished']} | {r.get('epochs', '')} | {gh} | {gb} | "
                     f"{r.get('result', '')} | {r['commit']} | `{r['sha'][:16]}` |")
    lines += [
        "",
        f"Total: {len(rows)} trained models, about **{total:.0f} GPU hours** (GPU hours = training minutes per epoch × GPUs, from the logs; evaluation",
        "time not included). M5-M11 continue from earlier runs, so their epoch numbers in `log.jsonl` start where the earlier run ended.",
        "*Started* is the last (re)start recorded in `config.json` (older runs did not record it); a run resumed after a crash can therefore show",
        "a start after its `best.pt` time, because `best.pt` is only rewritten when the validation score improves.",
        *[f"`{r['run']}`: {r['note']}." for r in rows if r.get("note")],
        "The final model is M09 (`S_r34_paired_mis`).",
        "",
        "![Training curves](training_curves.png)",
        "",
        "## What is in this folder",
        "",
        "| Path | What it is |",
        "| --- | --- |",
        "| `notebooks_executed/EnviroSense_Training_and_Inference_Demo.ipynb` | executed notebook: data, a short training run, inference, with all outputs |",
        "| `notebooks_executed/ablation_study_executed.ipynb` | executed ablation notebook (quick mode, `ABL_SMOKE=1`): the stored test and hold scores of every full-image model, and the per-tile pictures and figures on 12 hold tiles per model |",
        "| `runs/<run>/` | each run's own records: `config.json`, `log.jsonl`, `test_metrics.json` and, where measured, robustness and calibration |",
        "| `console_logs/` | console output of the training and evaluation jobs (YOLO logs gzipped) |",
        "| `weights_SHA256SUMS` | SHA-256 of every `best.pt` |",
        "| `weights_file_times.txt` | when each `best.pt` was written on the training server, and its size |",
        "| `git_log.txt` | the training repository's commit history with dates |",
        "| `hardware.txt` | the training server's GPUs and CPU |",
    ]
    (EV / "README.md").write_text("\n".join(lines) + "\n")
    curves(EV / "training_curves.png")
    print(f"wrote {EV / 'README.md'} ({len(rows)} runs, {total:.0f} GPU hours) and training_curves.png")


if __name__ == "__main__":
    main()

"""Build the experiment records from the run folders, so they always match what is on disk.

  reports/experiments_table.md      one row per run: settings, losses, best validation, test/hold, checkpoints
  reports/experiments/<run>.md      full history of one run: every epoch's loss and validation metrics,
                                    test/hold metrics, config, checkpoint files to reload that version
Scans runs/<name>/ (crop classifiers: train.py; full-image U-Nets: seg_benchmark.py) and runs/yolo/<name>/.
The reasoning behind each experiment is hand-written in reports/experiment_log.md.

  uv run python src/experiments.py
"""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
DETAIL = REPORTS / "experiments"
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
SHORT = {"no-damage": "none", "minor-damage": "minor", "major-damage": "major", "destroyed": "destr"}


def utc(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M")


def n(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}"


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else {}


def checkpoints(d: Path):
    files = [p for p in [d / "best.pt", d / "last.pt", d / "weights" / "best.pt", d / "weights" / "last.pt"] if p.exists()]
    return [f"{p.relative_to(ROOT)} ({p.stat().st_size / 2**20:.0f} MB, {utc(p)})" for p in files]


def per_class(m: dict) -> str:
    """Per-class F1 from either metric layout (crop: per_class dict, U-Net: flat keys)."""
    if not m:
        return ""
    get = (lambda c: m["per_class"][c]["f1"]) if "per_class" in m else (lambda c: m.get(c))
    return " ".join(f"{SHORT[c]} {n(get(c), 2)}" for c in CLASSES if get(c) is not None)


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]
    return out


def crop_run(d: Path, cfg: dict):
    log, val, test = read_jsonl(d / "log.jsonl"), read_json(d / "val_metrics.json"), read_json(d / "test_metrics.json")
    losses = [r["train_loss"] for r in log]
    proto = cfg.get("protocol", "folds")
    summary = {
        "type": "crop classifier", "model": f"{cfg['model']} {cfg['arch']}",
        "data": "official: train+tier3, select on test, score hold" if proto == "official"
        else f"folds: test fold {cfg.get('test_fold')}, val by {cfg.get('val_mode', 'fold')}",
        "settings": f"ctx {cfg.get('context')} floor {cfg.get('floor')} {cfg.get('size')}px mask {not cfg.get('no_mask')} "
                    f"bs {cfg.get('bs')} lr {cfg.get('lr')} {len(log)}/{cfg.get('epochs')} ep x {cfg.get('samples_per_epoch')}",
        "loss (last / min)": f"{n(losses[-1])} / {n(min(losses))}" if losses else "",
        "metric": "macro-F1",
        "best val": n(val.get("macro_f1")), "best val per class": per_class(val),
        "test": n(test.get("macro_f1")), "test per class": per_class(test),
    }
    history = [{"epoch": r["epoch"] + 1, "train loss": n(r["train_loss"], 4), "img/s": r.get("img_per_s"),
                "val macro-F1": r["val"].get("macro_f1"), **{SHORT[c]: r["val"].get(c) for c in CLASSES}} for r in log]
    finals = {"best validation": val, "test": test}
    return summary, history, finals


def seg_run(d: Path, cfg: dict):
    log, test = read_jsonl(d / "log.jsonl"), read_json(d / "test_metrics.json")
    vals = [r for r in log if "val" in r]
    best = max(vals, key=lambda r: r["val"]["score"]) if vals else None
    losses = [r["loss"] for r in log]
    t, h = test.get("test", {}), test.get("hold", {})
    summary = {
        "type": "full-image U-Net", "model": f"{cfg.get('mode')} {cfg.get('encoder')}",
        "data": "train+tier3 (10% pairs for selection), score test and hold",
        "settings": f"bs {cfg.get('bs')} on {cfg.get('world_size', 1)} GPU lr {cfg.get('lr')} {cfg.get('lr_schedule', 'cosine')} "
                    f"dice {cfg.get('dice', 'all')} {len(log)}/{cfg.get('epochs')} ep",
        "loss (last / min)": f"{n(losses[-1])} / {n(min(losses))}" if losses else "",
        "metric": "xView2 score",
        "best val": f"{n(best['val']['score'])} @ ep {best['epoch'] + 1} (loc {n(best['val']['loc_f1'], 2)})" if best else "",
        "best val per class": per_class(best["val"]) if best else "",
        "test": f"test {n(t.get('score'))} / hold {n(h.get('score'))}" if t else "",
        "test per class": f"test: {per_class(t)}; hold: {per_class(h)}" if t else "",
    }
    history = [{"epoch": r["epoch"] + 1, "train loss": n(r["loss"], 4), "lr": r.get("lr"), "train min": r.get("train_min"),
                **({"val score": r["val"]["score"], "loc F1": r["val"]["loc_f1"], "dmg F1": r["val"]["dmg_f1"],
                    **{SHORT[c]: r["val"].get(c) for c in CLASSES}} if "val" in r else {})} for r in log]
    finals = {"best validation": best["val"] if best else {}, **test}
    return summary, history, finals


def yolo_run(d: Path):
    rows = list(csv.DictReader(open(d / "results.csv"))) if (d / "results.csv").exists() else []
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    best = max(rows, key=lambda r: float(r["metrics/mAP50(B)"])) if rows else None
    args = (d / "args.yaml").read_text() if (d / "args.yaml").exists() else ""
    arg = lambda k: next((l.split(":", 1)[1].strip() for l in args.splitlines() if l.startswith(k + ":")), "")
    loss = lambda r: sum(float(r[k]) for k in r if k.startswith("train/") and k.endswith("_loss"))
    summary = {
        "type": "YOLO-seg", "model": Path(arg("model")).name, "data": Path(arg("data")).name + " (val = event fold 4)",
        "settings": f"{arg('imgsz')}px bs {arg('batch')} {len(rows)}/{arg('epochs')} ep",
        "loss (last / min)": f"{n(loss(rows[-1]))} / {n(min(loss(r) for r in rows))}" if rows else "",
        "metric": "box mAP50",
        "best val": f"{n(float(best['metrics/mAP50(B)']))} @ ep {best['epoch']}" if best else "",
        "best val per class": f"P {n(float(best['metrics/precision(B)']), 2)} R {n(float(best['metrics/recall(B)']), 2)} "
                              f"mask mAP50 {n(float(best['metrics/mAP50(M)']), 2)}" if best else "",
    }
    history = [{"epoch": r["epoch"], "train loss (sum)": n(loss(r), 4), "box P": r["metrics/precision(B)"],
                "box R": r["metrics/recall(B)"], "box mAP50": r["metrics/mAP50(B)"], "mask mAP50": r["metrics/mAP50(M)"]}
               for r in rows]
    return summary, history, {}, {"args.yaml": args}


def write_detail(name, summary, history, finals, cfg, ckpts):
    DETAIL.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name}", "", "Generated by src/experiments.py from the run folder. Reload this version with the checkpoint below.", "",
             "## Summary", ""] + [f"- **{k}:** {v}" for k, v in summary.items() if v not in ("", None)]
    lines += ["", "## Checkpoints", ""] + ([f"- `{c}`" for c in ckpts] or ["- none kept"])
    if history:
        cols = list(dict.fromkeys(k for r in history for k in r))
        fmt = [{k: (n(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in history]
        lines += ["", "## Epoch history", ""] + table(fmt, cols)
    for title, m in finals.items():
        if m:
            lines += ["", f"## {title}", "", "```json", json.dumps(m, indent=1)[:6000], "```"]
    lines += ["", "## Config", "", "```json" if isinstance(cfg, dict) else "```yaml",
              json.dumps(cfg, indent=1) if isinstance(cfg, dict) else cfg.get("args.yaml", ""), "```"]
    (DETAIL / f"{name.replace('/', '__')}.md").write_text("\n".join(lines) + "\n")


def main():
    rows = []
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir() and p.name not in ("logs", "yolo")):
        cfg = read_json(d / "config.json")
        if not cfg:
            continue
        summary, history, finals = (seg_run if "encoder" in cfg else crop_run)(d, cfg)
        ckpts = checkpoints(d)
        write_detail(d.name, summary, history, finals, cfg, ckpts)
        rows.append({"run": f"[{d.name}](experiments/{d.name}.md)", "date": utc(d / "config.json"),
                     "commit": cfg.get("git_commit", "")[:7], "checkpoint": "yes" if ckpts else "no", **summary})
    for d in sorted((RUNS / "yolo").glob("*")) if (RUNS / "yolo").exists() else []:
        if d.is_dir():
            summary, history, finals, cfg = yolo_run(d)
            ckpts = checkpoints(d)
            write_detail("yolo/" + d.name, summary, history, finals, cfg, ckpts)
            rows.append({"run": f"[yolo/{d.name}](experiments/yolo__{d.name}.md)", "date": utc(d), "commit": "",
                         "checkpoint": "yes" if ckpts else "no", **summary})
    rows.sort(key=lambda r: r["date"])
    cols = ["run", "date", "type", "model", "data", "settings", "loss (last / min)", "metric", "best val",
            "best val per class", "test", "test per class", "checkpoint", "commit"]
    lines = ["# Experiment table", "",
             f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `src/experiments.py` from the run "
             "folders; do not edit by hand. Click a run for its epoch-by-epoch history and checkpoint paths. "
             "Reasoning per experiment: `experiment_log.md`. Losses are not comparable across loss definitions "
             "(e.g. Dice over all classes vs present classes).", ""] + table(rows, cols)
    (REPORTS / "experiments_table.md").write_text("\n".join(lines) + "\n")
    print(f"wrote reports/experiments_table.md and {len(rows)} detail pages in reports/experiments/")


if __name__ == "__main__":
    main()

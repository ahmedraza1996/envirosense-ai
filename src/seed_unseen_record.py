"""Seed repeats and the event-held-out fold, written next to the approved run so the model card and the release gate can read them (controls T4, V2, V3).

  seeds.json          {"hold": [score per seed], "test": [...], "runs": [...], "note": ...}   from runs/<base>{,_s1,_s2}/test_metrics.json
  unseen_metrics.json {"events": {event: score}, "mean": mean over events, "pooled": score of all held-out pairs, "fold": k, "run": ...}
                      from runs/<fold run>/fold_metrics.json

Only numbers the runs wrote themselves are copied; nothing is typed by hand. A file is written only when all its inputs exist.

  uv run python src/seed_unseen_record.py --base S_r34_paired_mis --fold-run S_r34_cv_f0
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def seeds(base: str) -> dict | None:
    runs = [base, f"{base}_s1", f"{base}_s2"]
    tms = [_load(ROOT / "runs" / r / "test_metrics.json") for r in runs]
    if not all(tms):
        return None
    return {"runs": runs, "seeds": [0, 1, 2], "hold": [round(t["hold"]["score"], 4) for t in tms], "test": [round(t["test"]["score"], 4) for t in tms],
            "note": f"Seeds 1 and 2 repeat the final training stage of {base} (same command and base checkpoint, only --seed differs, which also changes "
                    "the validation pairs used to pick the checkpoint). Earlier stages were trained once, with seed 0."}


def unseen(fold_run: str) -> dict | None:
    rec = _load(ROOT / "runs" / fold_run / "fold_metrics.json")
    if not rec:
        return None
    mode, m = next(iter(rec["modes"].items()))
    events = {ev: round(v["score"], 4) for ev, v in sorted(m["events"].items())}
    return {"run": fold_run, "fold": rec["fold"], "mode": mode, "events": events, "mean": round(sum(events.values()) / len(events), 4),
            "pooled": round(m["overall"]["score"], 4), "n_pairs": rec["n_pairs"], "n_train": rec["n_train"],
            "note": f"A separate model trained from ImageNet weights on every pair outside fold {rec['fold']} (configs/pair_splits.csv), so it never saw "
                    "these events; scored per event. It estimates how the approved recipe does on a new disaster; it is not the approved model's own score."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="S_r34_paired_mis")
    ap.add_argument("--fold-run", default="S_r34_cv_f0")
    a = ap.parse_args()
    out = ROOT / "runs" / a.base
    for name, rec in (("seeds.json", seeds(a.base)), ("unseen_metrics.json", unseen(a.fold_run))):
        if rec:
            (out / name).write_text(json.dumps(rec, indent=2))
            print("wrote", out / name, json.dumps({k: rec[k] for k in ("hold", "events", "mean") if k in rec}))
        else:
            print("not yet:", name)


if __name__ == "__main__":
    main()

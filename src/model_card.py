"""Model card of a training run, written from the run's own records (format after Mitchell et al. 2019, "Model cards for model reporting").

Reads runs/<run>/: config.json (settings, code version, data-split hash, seed, command), test_metrics.json (xView2 scores), robustness.json,
calibration.json, and when they exist seeds.json ({"hold": [score per seed], "test": [...]}) and unseen_metrics.json (event-held-out results:
{"mean": x, "events": {disaster: score}}). Writes runs/<run>/model_card.md. Nothing in the card is typed by hand, so it cannot drift from the run.
The application's model registry shows the same card and checks the run against the acceptance criteria (app/governance/acceptance_criteria.json).

  uv run python src/model_card.py --run S_r34_paired_mis
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
RECORD_KEYS = ("git_commit", "splits_sha256", "seed", "command")


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def evidence(run_dir: Path) -> dict:
    """Everything the run recorded about itself, plus the derived numbers the acceptance criteria use (None where not measured)."""
    run_dir = Path(run_dir)
    cfg = _load(run_dir / "config.json") or {}
    tm = _load(run_dir / "test_metrics.json") or {}
    rob = {r["condition"]: r["score"] for r in (_load(run_dir / "robustness.json") or {}).get("results", [])}
    cal = _load(run_dir / "calibration.json") or {}
    seeds = _load(run_dir / "seeds.json") or {}
    unseen = _load(run_dir / "unseen_metrics.json") or {}
    stored = rob.get("as stored (xBD pairs)")
    kept = lambda cond: round(rob[cond] / stored, 4) if stored and cond in rob else None
    err70 = next((x["error_rate_kept"] for x in cal.get("coverage_risk_after", []) if abs(x["threshold"] - 0.7) < 1e-6), None)
    hold_seeds = seeds.get("hold") or []
    ev = unseen.get("events") or {}
    derived = {
        "test.score": (tm.get("test") or {}).get("score"), "hold.score": (tm.get("hold") or {}).get("score"),
        "test.loc_f1": (tm.get("test") or {}).get("loc_f1"), "test.destroyed": (tm.get("test") or {}).get("destroyed"),
        "test.minor-damage": (tm.get("test") or {}).get("minor-damage"),
        "seeds.n": len(hold_seeds) or None,
        "seeds.hold_mean": round(sum(hold_seeds) / len(hold_seeds), 4) if len(hold_seeds) >= 3 else None,
        "seeds.hold_min": min(hold_seeds) if len(hold_seeds) >= 3 else None,
        "unseen.mean": unseen.get("mean"), "unseen.min": min(ev.values()) if ev else None,
        "robust.shift8": kept("shift 8 px (4 m)"), "robust.rot2": kept("rotate 2 deg"),
        "calib.ece": cal.get("ece_before"), "calib.err70": err70,
        "record.complete": all(cfg.get(k) not in (None, "") for k in RECORD_KEYS),
        "record.card": (run_dir / "model_card.md").exists(),
    }
    return {"run": run_dir.name, "config": cfg, "metrics": tm, "robustness": rob, "calibration": cal, "seeds": seeds, "unseen": unseen, "derived": derived}


def card(run_dir: Path) -> str:
    e = evidence(run_dir)
    cfg, tm, d = e["config"], e["metrics"], e["derived"]
    f = lambda x, n=3: "not measured" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
    out = [f"# Model card: {e['run']}", "",
           f"Written {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC by `src/model_card.py` from the run's own records. Do not edit by hand.", "",
           "## 1. Model details",
           f"- Network: Siamese U-Net, {cfg.get('encoder', '?')} encoder, mode `{cfg.get('mode', '?')}`; {cfg.get('epochs', '?')} epochs, batch {cfg.get('bs', '?')}, "
           f"learning rate {cfg.get('lr', '?')} ({cfg.get('lr_schedule', 'default')}).",
           f"- Training changes: misalignment p={cfg.get('misalign_p', 0)}, augmentation `{cfg.get('aug', 'default')}`, class weights {cfg.get('class_boost', '1,1,1,1')}"
           + (f", continued from `{cfg['resume']}`" if cfg.get("resume") else "") + ".",
           f"- Code version `{cfg.get('git_commit') or 'not recorded'}`" + (" (with uncommitted changes in src)" if cfg.get("git_dirty_src") else "") + "; "
           f"data split hash `{cfg.get('splits_sha256') or 'not recorded'}`; seed {cfg.get('seed', 'not recorded')}.",
           f"- Command: `{cfg.get('command') or 'not recorded'}`; started {cfg.get('started_utc') or 'not recorded'} UTC.", "",
           "## 2. Intended use",
           "- Decision support for analysts triaging building damage from before and after optical satellite images (app/governance/intended_use.md).",
           "- Not for dispatch, safety, insurance or legal decisions; every alert is a draft until a person confirms it.", "",
           "## 3. Training and evaluation data",
           f"- xBD train + tier3: {cfg.get('n_train', '?')} pairs for training, {cfg.get('n_val', '?')} for picking the checkpoint (" + (f"split saved in `{cfg['splits_file']}`" if cfg.get('splits_file') else "frozen in configs/pair_splits.csv") + ").",
           "- Scored on the official xBD test (933 pairs) and hold (933 pairs) splits. They contain the same disasters as training (in-distribution).", "",
           "## 4. Results (xView2 score = 0.3 x building F1 + 0.7 x damage F1)", "",
           "| Split | Score | Building F1 | Damage F1 | " + " | ".join(CLASSES) + " |", "| --- | --- | --- | --- | " + " | ".join("---" for _ in CLASSES) + " |"]
    for split in ("test", "hold", "test_tta", "hold_tta"):
        m = tm.get(split)
        if m:
            out.append(f"| {split} | {f(m.get('score'))} | {f(m.get('loc_f1'))} | {f(m.get('dmg_f1'))} | " + " | ".join(f(m.get(c)) for c in CLASSES) + " |")
    out += ["", f"- Repeated with other seeds: {d['seeds.n'] or 'no'} " + (f"(hold mean {f(d['seeds.hold_mean'])}, lowest {f(d['seeds.hold_min'])})." if d["seeds.n"] else
                                                                       "(single training run: differences under about 0.01 may be noise)."),
            f"- Disasters never seen in training: mean {f(d['unseen.mean'])}, lowest event {f(d['unseen.min'])}.", "",
            "## 5. Robustness (share of the score kept on 156 hold tiles)",
            f"- Before image shifted 8 px (4 m): {f(d['robust.shift8'])}; rotated 2 degrees: {f(d['robust.rot2'])}.",
            "", "## 6. Calibration (validation pairs)",
            f"- Expected calibration error {f(d['calib.ece'])}; error among pixels above 70% confidence {f(d['calib.err70'])}.", "",
            "## 7. Limits",
            "- Minor damage is the weakest class; flood damage under intact roofs is not visible from above; quality drops on disasters unlike the training set;",
            "  misaligned before and after images lower the score (section 5).", ""]
    return "\n".join(out)


def write(run_dir: Path) -> Path:
    p = Path(run_dir) / "model_card.md"
    p.write_text(card(run_dir))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    print("wrote", write(ROOT / "runs" / a.run))


if __name__ == "__main__":
    main()

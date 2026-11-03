"""Pool the five event-held-out folds of one variant into out-of-fold results over the whole dataset.

Every pair of every event is scored exactly once, by a model that never saw its event; the TP/FP/FN counts of the folds are added before the F1 values are
formed, so the pooled score is the xView2 score of the full dataset and not an average of fold scores.

  uv run python src/oof_report.py --prefix S_r34_cv            # runs/S_r34_cv_f0 .. _f4
  uv run python src/oof_report.py --prefix S_r34_cv_film --compare S_r34_cv
"""
import argparse
import json
from pathlib import Path

from seg_benchmark import DMG_NAMES, XView2Score

ROOT = Path(__file__).resolve().parents[1]


def load(prefix, mode):
    events, folds = {}, []
    for k in range(5):
        f = ROOT / "runs" / f"{prefix}_f{k}" / "fold_metrics.json"
        if not f.exists():
            continue
        rec = json.loads(f.read_text())
        folds.append(k)
        for ev, m in rec["modes"][mode]["events"].items():
            events[ev] = (XView2Score.from_counts(m), m["peril"], k)
    return events, folds


def pooled(items):
    tot = XView2Score()
    for sc in items:
        tot.merge(sc)
    return tot.result()


def row(name, r):
    return f"| {name} | {r['score']:.3f} | {r['loc_f1']:.3f} | {r['dmg_f1']:.3f} | " + " | ".join(f"{r[n]:.3f}" for n in DMG_NAMES) + " |"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True)
    p.add_argument("--mode", default="given", choices=["given", "unknown"])
    p.add_argument("--compare", default="", help="prefix of another variant: prints the difference of the pooled rows")
    a = p.parse_args()
    ev, folds = load(a.prefix, a.mode)
    if not ev:
        raise SystemExit(f"no fold_metrics.json under runs/{a.prefix}_f0..4")
    head = "| | score | loc F1 | dmg F1 | " + " | ".join(DMG_NAMES) + " |\n|---|---|---|---|" + "---|" * 4
    lines = [f"Out-of-fold results of `{a.prefix}` (hazard {a.mode}), folds {folds} of 0-4; each pair scored by a model that never saw its event.", "", head,
             row("**all events (pooled)**", pooled(s for s, _, _ in ev.values()))]
    perils = sorted({p for _, p, _ in ev.values()})
    for pe in perils:
        lines.append(row(f"hazard: {pe}", pooled(s for s, p_, _ in ev.values() if p_ == pe)))
    for name, (sc, pe, k) in sorted(ev.items()):
        lines.append(row(f"{name} ({pe}, fold {k})", sc.result()))
    if a.compare:
        base, _ = load(a.compare, "given")
        common = sorted(set(base) & set(ev))
        if common:
            d = {key: pooled(ev[e][0] for e in common)[key] - pooled(base[e][0] for e in common)[key] for key in ("score", "loc_f1", "dmg_f1", *DMG_NAMES)}
            lines += ["", f"Difference to `{a.compare}` on the {len(common)} events both have: " + ", ".join(f"{k} {v:+.3f}" for k, v in d.items())]
    text = "\n".join(lines)
    print(text)
    (ROOT / "reports" / f"oof_{a.prefix}_{a.mode}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()

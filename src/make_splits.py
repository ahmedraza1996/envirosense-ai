"""Build the pair-level split manifest: official partitions plus an event-grouped K-fold protocol.

Output: configs/pair_splits.csv (one row per pre/post pair). Splitting happens here, before any crop is generated.
Events are assigned to folds as whole units (co-located events share a group), balancing class counts as far as
whole-event units allow. Class mix per event is very uneven, so results must also be reported per event.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = 5
SEED = 0
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
# Events that are spatially close must stay in the same fold.
GROUPS = {
    "palu-tsunami": "indonesia-tsunami", "sunda-tsunami": "indonesia-tsunami",
    "socal-fire": "socal-fires", "woolsey-fire": "socal-fires",
}


def assign_folds(counts: np.ndarray, pairs: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Hill-climb with restarts: minimise squared deviation of each fold's class and pair shares from 1/k."""
    tot, ptot = counts.sum(0), pairs.sum()

    def cost(a):
        c = 0.0
        for f in range(k):
            m = a == f
            c += (((counts[m].sum(0) / tot) - 1 / k) ** 2).sum() + 0.5 * ((pairs[m].sum() / ptot) - 1 / k) ** 2
        return c

    rng = random.Random(seed)
    n, best = len(counts), (1e9, None)
    for _ in range(300):
        a = np.array([rng.randrange(k) for _ in range(n)])
        if len(set(a)) < k:
            continue
        c, improved = cost(a), True
        while improved:
            improved = False
            for i in range(n):
                for f in range(k):
                    if f == a[i]:
                        continue
                    b = a.copy(); b[i] = f
                    if len(set(b)) == k and (cb := cost(b)) < c - 1e-12:
                        a, c, improved = b, cb, True
            for i in range(n):
                for j in range(i + 1, n):
                    if a[i] != a[j]:
                        b = a.copy(); b[i], b[j] = a[j], a[i]
                        if (cb := cost(b)) < c - 1e-12:
                            a, c, improved = b, cb, True
        if c < best[0]:
            best = (c, a)
    return best[1]


def main():
    imgs = pd.read_parquet(ROOT / "data/xbd/_meta/images.parquet")
    blds = pd.read_parquet(ROOT / "data/xbd/_meta/buildings.parquet")
    post = blds[(blds.phase == "post") & blds.subtype.isin(CLASSES)]
    pairs = imgs[imgs.phase == "post"][["event_id", "split", "disaster", "disaster_type"]].rename(
        columns={"event_id": "pair_id", "split": "official_split"})
    pairs["group"] = pairs.disaster.map(lambda d: GROUPS.get(d, d))

    by_group = post.merge(pairs[["pair_id", "group"]], left_on="event_id", right_on="pair_id").pivot_table(
        index="group", columns="subtype", values="uid", aggfunc="count", fill_value=0).reindex(columns=CLASSES, fill_value=0)
    npairs = pairs.groupby("group").size().reindex(by_group.index)
    fold = assign_folds(by_group.values.astype(float), npairs.values.astype(float), K, SEED)
    pairs["fold"] = pairs.group.map(dict(zip(by_group.index, fold)))
    pairs = pairs.sort_values("pair_id").reset_index(drop=True)
    pairs.to_csv(ROOT / "configs/pair_splits.csv", index=False)

    tot = by_group.values.sum(0)
    print(f"{len(pairs)} pairs, {K} folds (seed {SEED})")
    for f in range(K):
        m = fold == f
        s = by_group.values[m].sum(0)
        print(f"fold {f}: pairs={int(npairs.values[m].sum()):5d} class shares %={np.round(s / tot * 100).astype(int).tolist()} "
              f"counts={s.astype(int).tolist()}\n         groups={list(by_group.index[m])}")


if __name__ == "__main__":
    main()

#!/bin/sh
# E19: out-of-fold results over the whole dataset, plain against hazard-conditioned (FiLM, Hafner et al. 2025).
# Five event-grouped folds (configs/pair_splits.csv, the folds of models A and B; Socal and Woolsey fire share a fold, both tsunamis share a fold). For fold k:
# train from ImageNet weights on every pair outside fold k (all four xBD subsets), then score the pairs of fold k per event. Every pair is scored once by a model
# that never saw its event; src/oof_report.py pools the folds. Order: fold 0 plain, fold 0 film, fold 1 plain, ... so the comparison is readable after two folds.
# Same recipe for both variants (40 epochs, lr 2e-4 cosine, 2 GPUs x batch 2, no robust augmentation); only --film differs. Waits for the E16 and E18 queues.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
while pgrep -f "next_siamese_ablate|next_siamese_aug" > /dev/null; do sleep 120; done
for k in 0 1 2 3 4; do
  for v in cv cv_film; do
    extra=""; [ "$v" = cv_film ] && extra="--film"
    [ -f "runs/S_r34_${v}_f${k}/fold_metrics.json" ] && continue          # finished earlier (restart-safe)
    $UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name "S_r34_${v}_f${k}" --mode paired --epochs 40 --bs 4 --lr 2e-4 \
      --lr-schedule cosine --dice all --holdout-fold "$k" $extra
    echo "S_r34_${v}_f${k} finished $(date -u) exit $?"
  done
done
$UV run --no-sync python src/oof_report.py --prefix S_r34_cv
$UV run --no-sync python src/oof_report.py --prefix S_r34_cv_film --compare S_r34_cv
$UV run --no-sync python src/oof_report.py --prefix S_r34_cv_film --mode unknown --compare S_r34_cv
echo "E19 all done $(date -u)"

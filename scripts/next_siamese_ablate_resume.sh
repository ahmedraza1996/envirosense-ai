#!/bin/sh
# E16 after the server rebooted (2026-11-03, about 3 h 44 min before this was written): the queue of scripts/next_siamese_ablate.sh died inside the control run
# at epoch 101 of 80-109. This continues that run from its own last.pt (epoch 102, the cosine cycle where it stopped: --cycle-offset 22 of 30 epochs), then runs the
# other two exactly as in the original script. Same settings otherwise.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
COMMON="--mode paired --epochs 30 --bs 4 --lr 8e-5 --lr-schedule cosine --dice all --eval-test"
run() {
  name="$1"; shift
  $UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name "$name" $COMMON "$@"
  echo "$name finished $(date -u) exit $?"
  $UV run --no-sync python src/robustness.py --run "$name"
}
run S_r34_paired_ctl --resume runs/S_r34_paired_ctl/last.pt --cycle-offset 22
run S_r34_paired_aug --resume runs/S_r34_paired_ext/last.pt --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04
run S_r34_paired_wgt --resume runs/S_r34_paired_ext/last.pt --class-boost 1,1.5,1,1
$UV run --no-sync python src/experiments.py
echo "E16 all done $(date -u)"

#!/bin/sh
# E16: what did E15's two changes do? Three runs, each continues E14 (runs/S_r34_paired_ext/last.pt) for 30 epochs with the same
# schedule as E15 (new warm-up and cosine cycle from lr 8e-5 to 0, 2 GPUs x batch 2, synced BatchNorm, same validation pairs):
#   S_r34_paired_ctl  neither change (more epochs only): the control E15 must beat
#   S_r34_paired_aug  misalignment augmentation only (60% of pairs, 24 px, 4 deg, 4%), class weights as in E14
#   S_r34_paired_wgt  minor-damage class weight x1.5 only, no misalignment augmentation
# One run at a time (about 7.6 h each); robustness and test scoring after each; the experiments table is refreshed at the end.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
COMMON="--mode paired --epochs 30 --bs 4 --lr 8e-5 --lr-schedule cosine --dice all --resume runs/S_r34_paired_ext/last.pt --eval-test"
run() {
  name="$1"; shift
  $UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name "$name" $COMMON "$@"
  echo "$name finished $(date -u) exit $?"
  $UV run --no-sync python src/robustness.py --run "$name"
}
run S_r34_paired_ctl
run S_r34_paired_aug --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04
run S_r34_paired_wgt --class-boost 1,1.5,1,1
$UV run --no-sync python src/experiments.py
echo "E16 all done $(date -u)"

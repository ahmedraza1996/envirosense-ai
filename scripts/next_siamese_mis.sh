#!/bin/sh
# E15: continue E14 (Siamese U-Net, 80 epochs) for 30 more epochs, now with random before/after misregistration in training
# (60% of pairs: up to 24 px shift, 4 deg rotation, 4% zoom on the pre image only) and the minor-damage class weight x1.5.
# Weights and Adam moments from runs/S_r34_paired_ext/last.pt; new warm-up and cosine cycle from lr 8e-5 to 0.
# Same validation pairs (seed 0), 2 GPUs x batch 2, synced BatchNorm.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_paired_mis \
    --mode paired --epochs 30 --bs 4 --lr 8e-5 --lr-schedule cosine --dice all \
    --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04 --class-boost 1,1.5,1,1 \
    --resume runs/S_r34_paired_ext/last.pt --eval-test
echo "S_r34_paired_mis finished $(date -u) exit $?"
$UV run --no-sync python src/robustness.py --run S_r34_paired_mis
$UV run --no-sync python src/experiments.py

#!/bin/sh
# E14: continue E13 (Siamese U-Net, 40 epochs) for 40 more epochs = 80 in total.
# Weights and Adam moments come from runs/S_r34_paired/last.pt; new warm-up and cosine cycle from lr 1e-4 (what a single
# 80-epoch cosine would have at epoch 40) to 0. Same validation pairs (seed 0), 2 GPUs x batch 2, synced BatchNorm.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_paired_ext \
    --mode paired --epochs 40 --bs 4 --lr 1e-4 --lr-schedule cosine --dice all \
    --resume runs/S_r34_paired/last.pt --eval-test
echo "S_r34_paired_ext finished $(date -u) exit $?"
$UV run --no-sync python src/experiments.py

#!/bin/sh
# E13: Siamese U-Net (shared ResNet-34 U-Net on pre and post separately, features concatenated).
# Identical to E12 (2 GPUs x batch 2, synced BatchNorm, cosine LR 2e-4, Dice over all classes, 40 epochs) except the fusion,
# so E13 vs E12 isolates early vs late fusion. Then update the experiment records.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_paired \
    --mode paired --epochs 40 --bs 4 --lr-schedule cosine --dice all --eval-test
echo "S_r34_paired finished $(date -u) exit $?"
$UV run --no-sync python src/experiments.py

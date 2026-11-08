#!/bin/sh
# E18b: E16's misalignment augmentation (the best recipe so far) plus mild, independent colour changes of pre and post (--aug colour, strength 0.5),
# keeping the original geometry (flips, quarter turns, crop inside the tile). Fixes the colour weakness of the augmentation-only model without
# E18's any-angle rotation, zoom and perspective, which cost 0.05 of clean score. Same recipe otherwise: continue E14 for 30 epochs, cosine lr 8e-5, 2 GPUs x batch 2.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_paired_augcol --mode paired --epochs 30 --bs 4 --lr 8e-5 \
  --lr-schedule cosine --dice all --resume runs/S_r34_paired_ext/last.pt --eval-test \
  --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04 --aug colour --aug-strength 0.5
echo "S_r34_paired_augcol finished $(date -u) exit $?"
$UV run --no-sync python src/robustness.py --run S_r34_paired_augcol
$UV run --no-sync python src/experiments.py
echo "E18b all done $(date -u)"

#!/bin/sh
# E18: does robust augmentation make the model robust, and at what cost to the clean score?
# Same recipe as the E16 control (continue E14 for 30 epochs, cosine lr 8e-5, 2 GPUs x batch 2), plus --aug robust (src/augment.py: rotation by any angle, flip, zoom,
# a pre-only perspective warp, independent colour changes of pre and post, masks following the images) and the pre-image misregistration of E15.
# It waits for the E16 queue to end (one run on the GPUs at a time), then trains, scores test and hold, and runs the robustness table (now with colour, viewing angle and
# orientation rows). Compare with S_r34_paired_ctl (no augmentation change) and S_r34_paired_aug (misalignment only).
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
export TORCH_DISABLE_NATIVE_JIT=1
while pgrep -f "next_siamese_ablate" > /dev/null; do sleep 120; done
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_paired_rob --mode paired --epochs 30 --bs 4 --lr 8e-5 \
  --lr-schedule cosine --dice all --resume runs/S_r34_paired_ext/last.pt --eval-test \
  --aug robust --misalign-p 0.6 --misalign-px 24 --misalign-deg 4 --misalign-scale 0.04
echo "S_r34_paired_rob finished $(date -u) exit $?"
$UV run --no-sync python src/robustness.py --run S_r34_paired_rob
# the control and E15 were scored before the colour, viewing-angle and orientation rows existed: score them on the same rows for the comparison
for r in S_r34_paired_ctl S_r34_paired_mis; do $UV run --no-sync python src/robustness.py --run "$r"; done
$UV run --no-sync python src/experiments.py
echo "E18 all done $(date -u)"

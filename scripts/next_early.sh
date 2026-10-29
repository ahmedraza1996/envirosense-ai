#!/bin/sh
# Chain, one job at a time: wait for the constant-LR run (E11), update experiment records,
# then train the pre+post early-fusion U-Net with the E09 recipe (cosine LR, Dice over all classes), then update records.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
while kill -0 "$(cat runs/logs/chain_post_const.pid)" 2>/dev/null; do sleep 60; done
echo "E11 finished $(date -u)"
$UV run --no-sync python src/experiments.py
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_early \
    --mode early --epochs 40 --bs 4 --lr-schedule cosine --dice all --eval-test
echo "S_r34_early finished $(date -u) exit $?"
$UV run --no-sync python src/experiments.py

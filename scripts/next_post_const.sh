#!/bin/sh
# Chain, one job at a time: wait for S_r34_post, render its examples, smoke-test 2-GPU training, then the full run.
set -u
cd "$HOME/envirosense"
UV="$HOME/.local/bin/uv"
while kill -0 "$(cat runs/logs/S_r34_post.pid)" 2>/dev/null; do sleep 60; done
echo "S_r34_post finished $(date -u)"
$UV run --no-sync python src/visualize_seg.py --run S_r34_post --gpu 1
rm -rf runs/S_ddp_smoke
$UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_ddp_smoke \
    --mode post --epochs 1 --max-steps-per-epoch 30 --bs 4 --lr-schedule constant --dice present \
    || { echo "SMOKE FAILED $(date -u)"; exit 1; }
grep -q "\"epoch\": 0" runs/S_ddp_smoke/log.jsonl || { echo "SMOKE NO LOG"; exit 1; }
echo "SMOKE OK $(date -u)"
exec $UV run --no-sync python -m torch.distributed.run --nproc_per_node 2 src/seg_benchmark.py --name S_r34_post_const \
    --mode post --epochs 40 --bs 4 --lr-schedule constant --dice present --eval-test

#!/bin/sh
# Runs the strong-baseline replication notebook; it continues from runs/strong_baseline_replication/last.pt, so a crash (the kernel died
# once, most likely host memory) is retried up to 3 times. The executed notebook is written next to the run.
cd $HOME/envirosense
export TORCH_DISABLE_NATIVE_JIT=1
for attempt in 1 2 3 4; do
  .venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/strong_baseline_replication.ipynb \
    --output-dir runs/strong_baseline_replication --output strong_baseline_replication.executed.ipynb && break
  echo "attempt $attempt failed $(date -u); continuing from the last saved epoch"
  sleep 60
done
echo "replication notebook finished $(date -u)"

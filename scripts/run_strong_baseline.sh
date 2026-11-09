#!/bin/sh
cd $HOME/envirosense
export TORCH_DISABLE_NATIVE_JIT=1
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/strong_baseline_replication.ipynb --output-dir runs/strong_baseline_replication --output strong_baseline_replication.executed.ipynb
echo "replication notebook finished $(date -u) exit $?"

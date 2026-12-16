#!/usr/bin/env bash
# Train one model under the sealed held-out protocol of the paper revision.
#   msig_compat/train_sealed.sh <baseline|posenoise> <seed>
# Training excludes the DEV sequences (31-35, 37) and the sealed sequences
# (1, 2, 3, 28, 29, 30); 17 sequences remain. The reference recipe is kept:
# 55 epochs, learning-rate decay at epoch 50, gradient clipping as in the
# released checkpoint's run (MSIG_NO_GRAD_CLIP=1). The run directory is
# Mixed-Signals-Dataset/opencood/logs/msig_sealed_<variant>_seed<seed>_<timestamp>.
set -euo pipefail
variant=${1:?baseline or posenoise}
seed=${2:?seed}
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/Mixed-Signals-Dataset"
export MSIG_EXCLUDE_SEQUENCES=1,2,3,28,29,30
export MSIG_SEED="$seed"
export MSIG_NO_GRAD_CLIP=1
PYTHONPATH="$root:$root/mixed-signals-devkit:." "$root/.venv/bin/python" "$root/msig_compat/run_train.py" \
    --hypes_yaml "opencood/hypes_yaml/msig_sealed_${variant}.yaml" --tag "seed${seed}" --workers 8

#!/bin/bash
# Stage A epoch_1 second-order mechanism diagnostic (4ch breakdown + Doppler +
# occupancy IoU/F1 + frozen-latent linear probe), GPU5, 2026-12-17.
set -euo pipefail
SNAP=/data/lurui/source/r4det_predpretrain_20261217
W=/data/lurui/work_dirs/stageA_valdiag_20261217
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CKPT=/data/lurui/work_dirs/predpretrain_stageA_2e_seed0_gpu6_20261217/epoch_1.pth
cd "$SNAP"
export PYTHONPATH="$SNAP"
export TMPDIR=/data/lurui/tmp
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
exec >> "$W/epoch1_val2.log" 2>&1
echo "=== start $(date -u '+%F %T UTC') CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ==="
"$PY" "$W/stageA_val_diag2.py" \
  --config configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py \
  --ckpt "$CKPT" --samples 0 --probe-max-cells 64 --out "$W/epoch1_val2.json"
echo "=== done $(date -u '+%F %T UTC') ==="
date -u '+%F %T UTC' > "$W/DONE_EP1_V2"

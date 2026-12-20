#!/bin/bash
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
OUT=/data/lurui/work_dirs/valprofile_20261130
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
cd "$SNAP"
CUDA_VISIBLE_DEVICES=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2 TMPDIR=/tmp PYTHONPATH="$SNAP" \
  $PY "$OUT/profile_val.py" \
  --config "$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_existence.py" \
  --ckpt /data/lurui/work_dirs/sgcb_laca_sgcb_existence_curhz_detachcls_18e_gpu5_20261124/epoch_16.pth \
  --batches 40 > "$OUT/run.log" 2>&1
echo "rc=$? $(date +%s.%N)" >> "$OUT/run.log"

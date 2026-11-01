#!/usr/bin/env bash
# Run WM-0 k=0/1/2 on GPU4 and write a single evidence summary.
set -euo pipefail

REPO=/home/lurui/workspace/R4Det
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=${1:?usage: run_wm0_frame_drop.sh CONFIG CHECKPOINT TAG}
CKPT=${2:?usage: run_wm0_frame_drop.sh CONFIG CHECKPOINT TAG}
TAG=${3:?usage: run_wm0_frame_drop.sh CONFIG CHECKPOINT TAG}
ROOT=/data/lurui/work_dirs/wm0_prior_use_20261101/$TAG
mkdir -p "$ROOT"

export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=8

for K in 0 1 2; do
  OUT="$ROOT/k$K"
  mkdir -p "$OUT"
  "$PY" "$REPO/me_rssm/sanity/eval_prior_frame_drop.py" \
    --config "$CFG" \
    --checkpoint "$CKPT" \
    --drop-count "$K" \
    --out "$OUT/predictions.pkl" \
    --saveoutput "$OUT/ap.json" \
    --report "$OUT/report.json" \
    > "$OUT/eval.log" 2>&1
done

"$PY" "$REPO/me_rssm/sanity/summarize_wm0_frame_drop.py" \
  --k0 "$ROOT/k0/ap.json" \
  --k1 "$ROOT/k1/ap.json" \
  --k2 "$ROOT/k2/ap.json" \
  --report0 "$ROOT/k0/report.json" \
  --report1 "$ROOT/k1/report.json" \
  --report2 "$ROOT/k2/report.json" \
  --out "$ROOT/summary.json" \
  > "$ROOT/summary.log" 2>&1

echo "summary: $ROOT/summary.json"
echo "log: $ROOT/summary.log"

#!/bin/bash
# Train-AP mechanism-signature probe (2026-12-17): train-split AP under the
# official eval caliber (bs=1 single-card, CUDA rotate IoU, test pipeline) for
# running-arm checkpoints + matched references.  §313 carrier (tools/test_vod.py
# + data.test.ann_file swap) regenerated per-arm from as-run dumped configs.
#
# Usage: train_ap_signature_20261217.sh <tag> <snap> <cfg> <ckpt> <ann_pkl> <gpu_uuid>
# All four points run in parallel (one card each); WITHIN-pass sharding is
# forbidden by caliber discipline (comparisons are cross-point paired).
set -euo pipefail

TAG=$1; SNAP=$2; CFG=$3; CKPT=$4; ANN=$5; UUID=$6
OUT=/data/lurui/work_dirs/train_ap_signature_20261217
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python

mkdir -p "$OUT"
[ -f "$CFG" ]  || { echo "ABORT $TAG: config missing $CFG";  exit 3; }
[ -f "$ANN" ]  || { echo "ABORT $TAG: ann missing $ANN";     exit 3; }
[ -f "$CKPT" ] || { echo "ABORT $TAG: ckpt missing $CKPT";   exit 3; }
SZ=$(stat -c %s "$CKPT"); [ "$SZ" -gt 500000000 ] || { echo "ABORT $TAG: ckpt too small $SZ"; exit 3; }
used=$(nvidia-smi --id="$UUID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ "$used" -lt 1000 ] || { echo "ABORT $TAG: GPU $UUID busy (${used}MiB)"; exit 4; }

cd "$SNAP"
export TMPDIR=/tmp OMP_NUM_THREADS=4 PYTHONPATH="$SNAP"
CUDA_VISIBLE_DEVICES="$UUID" $PY tools/test_vod.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --out "$OUT/res_$TAG.pkl" --saveoutput "$OUT/metrics_$TAG.json" --eval bbox \
  --deterministic \
  --cfg-options data.test.ann_file="$ANN" \
                data.test_dataloader.samples_per_gpu=1 \
                data.test_dataloader.workers_per_gpu=4 \
  > "$OUT/run_$TAG.log" 2>&1

echo "DONE $TAG rc=0 $(TZ=Asia/Shanghai date '+%m-%d %H:%M')"
grep -A4 "Overall_3D" "$OUT/run_$TAG.log" | tail -5 || true

#!/usr/bin/env bash
# P0 history-only RSSM short probe launcher (GPU5 when free).
# Read-only probe; NOT formal training.  Waits for explicit manual run.
set -euo pipefail

cd /home/lurui/workspace/R4Det

PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
GPU_UUID=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745   # physical GPU5
OUT_DIR=docs/evidence/history_only_p0_20261217
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py
CKPT=/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth

# Hard invariant: do not run on occupied GPU5 (check physical UUID, not index).
USED=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits |
       awk -v u="$GPU_UUID" -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==u) print $2}')
if [ -z "${USED:-}" ]; then
  echo "[p0] GPU5 UUID not found: $GPU_UUID" >&2
  exit 2
fi
if [ "$USED" -gt 500 ]; then
  echo "[p0] GPU5 is occupied (${USED} MiB used); refuse to start" >&2
  exit 3
fi
if [ ! -f "$CKPT" ]; then
  echo "[p0] missing ckpt: $CKPT" >&2
  exit 4
fi
if [ ! -f "$CONFIG" ]; then
  echo "[p0] missing config: $CONFIG" >&2
  exit 4
fi

mkdir -p "$OUT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

echo "[p0] GPU5 UUID=$GPU_UUID used=${USED}MiB"
echo "[p0] smoke: 2 val samples, 1 grad sample"
$PY tools/probe_history_only_p0_20261217.py \
  --config "$CONFIG" --ckpt "$CKPT" \
  --frames 2 --grad-frames 1 \
  --out "$OUT_DIR/smoke_2samples.json" \
  2>&1 | tee "$OUT_DIR/smoke.log"

echo "[p0] full: 8 val samples, 2 grad samples"
$PY tools/probe_history_only_p0_20261217.py \
  --config "$CONFIG" --ckpt "$CKPT" \
  --frames 8 --grad-frames 2 \
  --out "$OUT_DIR/full_8samples.json" \
  2>&1 | tee "$OUT_DIR/full.log"

echo "[p0] DONE logs in $OUT_DIR"

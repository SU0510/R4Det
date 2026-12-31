#!/bin/bash
# DPx jitter-grid superset dump — FailFast chain (2026-12-02).
# Stage 1: 2-frame GPU smoke (same ops as the full run)
# Stage 2: artifact verification (boxes differ, iou_s monotone, contract)
# Stage 3: full dump (5706 frames x 4 levels, resume-safe)
# Any stage failure exits nonzero -> systemd Restart=on-failure + StartLimit.
set -u
SNAP=/data/lurui/source/r4det_sgcbq_dpx_20261201
WORK=/data/lurui/work_dirs/dpx_feature_cache_20261201
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py
CKPT=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122/epoch_16.pth
CHAIN_LOG="$WORK/train_split_jitter/chain.log"
mkdir -p "$WORK/train_split_jitter" "$WORK/jitter_smoke"
echo "[chain] start $(date -u +%FT%TZ) cwd=$(pwd) CVD=$CUDA_VISIBLE_DEVICES" >> "$CHAIN_LOG"

cd "$SNAP" || { echo "[chain] FATAL: cd $SNAP failed" >> "$CHAIN_LOG"; exit 3; }

echo "[chain] stage 1: smoke (2 frames)" >> "$CHAIN_LOG"
"$PY" tools/dump_dpx_features_jitter_20261202.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --out-dir "$WORK/jitter_smoke" --split train --limit 2 --tag jitter_smoke \
  >> "$CHAIN_LOG" 2>&1 || { echo "[chain] SMOKE_FAILED" >> "$CHAIN_LOG"; exit 4; }

echo "[chain] stage 2: verify" >> "$CHAIN_LOG"
"$PY" /home/lurui/workspace/R4Det/tools/verify_jitter_smoke_20261202.py \
  --smoke-dir "$WORK/jitter_smoke" --orig-dir "$WORK/train_split_fixed" \
  >> "$CHAIN_LOG" 2>&1 || { echo "[chain] VERIFY_FAILED" >> "$CHAIN_LOG"; exit 5; }

echo "[chain] stage 3: full dump" >> "$CHAIN_LOG"
exec "$PY" tools/dump_dpx_features_jitter_20261202.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --out-dir "$WORK/train_split_jitter" --split train --tag jitter_superset \
  >> "$CHAIN_LOG" 2>&1
rc=$?
echo "[chain] full dump rc=$rc $(date -u +%FT%TZ)" >> "$CHAIN_LOG"
exit "$rc"

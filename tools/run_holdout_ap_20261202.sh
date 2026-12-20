#!/bin/bash
# Holdout AP eval driver (v2 screen, 2026-12-02) — one head, paired
# actual/dpx arms, 571-frame holdout, official KITTI AP, CPU only.
# Usage: run_holdout_ap_20261202.sh <head_pth> <out_dir> [arm_mode] [gated] [cache_dir]
# NOTE: absolute paths are mandatory — the eval script chdirs to the dump
# snapshot before touching --heads/--out-dir (round-1 lineage).
set -e
set -o pipefail
HEAD=$(readlink -f "$1"); OUT=$(readlink -f "$2"); MODE=${3:-dpx}; GATED=${4:-}
CACHE=$(readlink -f "${5:-/data/lurui/work_dirs/dpx_feature_cache_20261201/train_split_fixed}")
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
REPO=/home/lurui/workspace/R4Det
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=
cd "$REPO"
ARGS=(--heads "$HEAD" --cache-dir "$CACHE"
      --frame-list "$REPO/docs/evidence/dpx_screen_20261201/split_fit_holdout_seed0.json"
      --split train --out-dir "$OUT" --arms actual,dpx --arm-mode "$MODE")
[ -n "$GATED" ] && ARGS+=(--gated-classes "$GATED")
"$PY" tools/eval_dpx_offline_20261201.py "${ARGS[@]}" 2>&1 |
  grep -E "^\[eval\] (frames|COMPLETE|actual|dpx)"

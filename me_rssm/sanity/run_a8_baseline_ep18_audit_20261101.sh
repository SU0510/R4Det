#!/usr/bin/env bash
# Read-only baseline ep18 dump + near-miss component audit for A8 comparison.
set -euo pipefail
ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_b403963_20261022
CFG=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
CKPT=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_18.pth
OUT=/data/lurui/work_dirs/a8_baseline_ep18_audit_20261101
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
EXPECTED_CKPT_SHA=dcbbd876afbd826fcb8c924640aff6b5283eb66f2b0eef3df4ffd854c1888129
EXPECTED_COMMIT=b403963099c1f092c95182bc72bbdde9c85e83f1

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export NATTEN_LOG_LEVEL=critical PYTHONWARNINGS=ignore

mkdir -p "$OUT"
[[ "$(git -C "$SNAP" rev-parse HEAD)" == "$EXPECTED_COMMIT" ]]
[[ "$(sha256sum "$CKPT" | cut -d' ' -f1)" == "$EXPECTED_CKPT_SHA" ]]
cd "$ROOT"

"$PY" -u "$SNAP/tools/test_vod.py" --config "$SNAP/$CFG" \
  --checkpoint "$CKPT" --eval bbox --gpu-id 0 --launcher none \
  --out "$OUT/base_ep18_pts_bbox.pkl" > "$OUT/base_ep18_eval.log" 2>&1

"$PY" -u tools/nearmiss_geometry_audit.py \
  --pred "$OUT/base_ep18_pts_bbox.pkl" --tag base_ep18 \
  > "$OUT/base_ep18_audit.log" 2>&1

{
  echo "created_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source_commit=$(git -C "$SNAP" rev-parse HEAD)"
  echo "source_tree=$(git -C "$SNAP" rev-parse HEAD^{tree})"
  echo "config=$CFG"
  echo "checkpoint=$CKPT"
  sha256sum "$CKPT" "$SNAP/$CFG" "$SNAP/tools/eval_tools/TJ4D-eval.py" \
    "$OUT/base_ep18_pts_bbox.pkl" "$OUT/base_ep18_eval.log" "$OUT/base_ep18_audit.log"
} > "$OUT/artifact_sha256.txt"
echo "baseline ep18 audit PASS -> $OUT"

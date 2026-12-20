#!/usr/bin/env bash
# Read-only A8 ep16/ep18 dumps plus near-miss geometry audits.
set -euo pipefail
ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_a8_e3263f3_20261101
CFG_REL=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_code_weight_z_h_20261101.py
RUN=/data/lurui/work_dirs/a8_code_weight_z_h_seed0_20261101
OUT=/data/lurui/work_dirs/a8_mechanism_audit_20261101
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export NATTEN_LOG_LEVEL=critical PYTHONWARNINGS=ignore
mkdir -p "$OUT"
cd "$SNAP"

eval_one() {
  local EP="$1"; local GPU="$2"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u tools/test_vod.py \
    --config "$CFG_REL" --checkpoint "$RUN/epoch_${EP}.pth" \
    --eval bbox --gpu-id 0 --launcher none \
    --out "$OUT/ep${EP}_pts_bbox.pkl" > "$OUT/ep${EP}_eval.log" 2>&1
}

audit_one() {
  local EP="$1"
  cd "$ROOT"
  "$PY" -u tools/nearmiss_geometry_audit.py \
    --pred "$OUT/ep${EP}_pts_bbox.pkl" --tag "a8_ep${EP}" \
    > "$OUT/ep${EP}_audit.log" 2>&1
  cd "$SNAP"
}

eval_one 16 5 & P16=$!
eval_one 18 6 & P18=$!
wait "$P16"; R16=$?
wait "$P18"; R18=$?
[[ "$R16" == 0 && "$R18" == 0 ]]
audit_one 16
audit_one 18

{
  echo "created_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source_commit=$(git -C "$SNAP" rev-parse HEAD)"
  echo "source_tree=$(git -C "$SNAP" rev-parse HEAD^{tree})"
  echo "config=$CFG_REL"
  sha256sum "$RUN/epoch_16.pth" "$RUN/epoch_18.pth" "$SNAP/$CFG_REL" \
    "$SNAP/tools/eval_tools/TJ4D-eval.py" \
    "$OUT/ep16_pts_bbox.pkl" "$OUT/ep18_pts_bbox.pkl" \
    "$OUT/ep16_eval.log" "$OUT/ep18_eval.log" \
    "$OUT/ep16_audit.log" "$OUT/ep18_audit.log"
} > "$OUT/artifact_sha256.txt"
echo "A8 mechanism audit PASS -> $OUT"

#!/usr/bin/env bash
# C3 mechanism audit: same-epoch near-miss bands at ep16 (arm vs N3 BPTT0 base).
#
# C3 changes the inference graph (Z=3 and height_fold='channel'), so unlike A6a
# this evaluation must use the C3 config and the frozen c0d06d8 source snapshot.
# The baseline ep16 pickle comes from the Arm1 audit at the same checkpoint,
# source snapshot, config and 2040-frame protocol.
set -euo pipefail

EP=${1:-16}
OUT=${C3_AUDIT_OUT:-/data/lurui/work_dirs/c3_mechanism_audit_20261028}
SNAP=${C3_AUDIT_SNAP:-/data/lurui/source/r4det_c0d06d8_20261028}
CFG=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_c3height_20261026.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
ARM=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_c3height24e_seed0_20261026
BASE_PKL=/data/lurui/work_dirs/arm1_mechanism_audit_20261026/base_ep16_pts_bbox.pkl

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6}
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export NATTEN_LOG_LEVEL=critical PYTHONWARNINGS=ignore
mkdir -p "$OUT"
cd "$SNAP"

[[ -f $ARM/epoch_${EP}.pth ]] || { echo "missing arm checkpoint" >&2; exit 2; }
[[ -f $BASE_PKL ]] || { echo "missing baseline ep16 pickle" >&2; exit 2; }

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) START eval c3_ep${EP}"
"$PY" -u "$SNAP/tools/test_vod.py" --config "$SNAP/$CFG" \
    --checkpoint "$ARM/epoch_${EP}.pth" --eval bbox --gpu-id 0 --launcher none \
    --out "$OUT/c3_ep${EP}_pts_bbox.pkl" > "$OUT/c3_ep${EP}_eval.log" 2>&1
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DONE eval c3_ep${EP}"

ln -sfn "$BASE_PKL" "$OUT/base_ep${EP}_pts_bbox.pkl"
for TAG in c3_ep${EP} base_ep${EP}; do
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) START audit $TAG"
    "$PY" -u "$SNAP/tools/nearmiss_geometry_audit.py" \
        --pred "$OUT/${TAG}_pts_bbox.pkl" --tag "$TAG" \
        > "$OUT/${TAG}_audit.log" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DONE audit $TAG"
done

{
    echo "created_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "arm_run=$ARM"
    echo "base_pickle=$BASE_PKL"
    echo "epoch=$EP"
    echo "source_commit=$(git -C "$SNAP" rev-parse HEAD)"
    echo "source_tree=$(git -C "$SNAP" rev-parse HEAD^{tree})"
    echo "config=$CFG"
    echo "note=C3 vs N3 BPTT0 postfix baseline, same epoch, inference only"
    echo "note2=c0d06d8 snapshot + C3 config required because Z/channel shape is active at inference"
    sha256sum "$ARM/epoch_${EP}.pth" "$BASE_PKL" "$SNAP/$CFG" \
        "$SNAP/tools/test_vod.py" "$SNAP/tools/eval_tools/TJ4D-eval.py"
    for TAG in c3_ep${EP} base_ep${EP}; do
        sha256sum "$OUT/${TAG}_pts_bbox.pkl"
    done
    sha256sum "$OUT/c3_ep${EP}_eval.log" "$OUT/c3_ep${EP}_audit.log" \
        "$OUT/base_ep${EP}_audit.log"
} > "$OUT/artifact_sha256.txt"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) SUPERVISOR_DONE"

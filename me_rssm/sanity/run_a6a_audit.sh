#!/usr/bin/env bash
# A6a mechanism audit: same-epoch near-miss bands (arm vs N3 BPTT0 postfix base).
#
# Inference only, so both checkpoints are loaded with the frozen b403963 snapshot
# and the unmodified baseline config: A6a's single delta is a 3D-IoU class weight
# used in the training loss, which test_vod never constructs.
#
#   bash run_a6a_audit.sh 16
#
# GPU: one eval process at a time on GPU5 (bs1), never GPUs 0-4.
# ep16 reuses the baseline pickle already produced by the Arm1 audit from the
# same baseline checkpoint, snapshot and config (sha recorded in the manifest).
set -u
EP=${1:?usage: run_a6a_audit.sh EPOCH}
OUT=/data/lurui/work_dirs/a6a_mechanism_audit_20261026
SNAP=/data/lurui/source/r4det_b403963_20261022
CFG=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
ARM=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026
BASE=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022
ARM1_OUT=/data/lurui/work_dirs/arm1_mechanism_audit_20261026

export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export NATTEN_LOG_LEVEL=critical PYTHONWARNINGS=ignore
mkdir -p "$OUT"
cd /home/lurui/workspace/R4Det

if [[ ! -f $ARM/epoch_${EP}.pth ]]; then
    echo "missing arm checkpoint $ARM/epoch_${EP}.pth" >&2
    exit 2
fi

eval_one () {
    local TAG=$1 CKPT=$2
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) START eval $TAG"
    "$PY" -u "$SNAP/tools/test_vod.py" --config "$SNAP/$CFG" \
        --checkpoint "$CKPT" --eval bbox --gpu-id 0 --launcher none \
        --out "$OUT/${TAG}_pts_bbox.pkl" > "$OUT/${TAG}_eval.log" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DONE eval $TAG rc=$?"
}

audit_one () {
    local TAG=$1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) START audit $TAG"
    "$PY" -u tools/nearmiss_geometry_audit.py \
        --pred "$OUT/${TAG}_pts_bbox.pkl" --tag "$TAG" \
        > "$OUT/${TAG}_audit.log" 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DONE audit $TAG rc=$?"
}

eval_one arm_ep${EP} "$ARM/epoch_${EP}.pth"
if [[ $EP -eq 16 && -f $ARM1_OUT/base_ep16_pts_bbox.pkl ]]; then
    ln -sf "$ARM1_OUT/base_ep16_pts_bbox.pkl" "$OUT/base_ep${EP}_pts_bbox.pkl"
    echo "reused baseline ep16 pickle from Arm1 audit"
else
    eval_one base_ep${EP} "$BASE/epoch_${EP}.pth"
fi
audit_one arm_ep${EP}
audit_one base_ep${EP}

{
    echo "created_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "arm_run=$ARM"
    echo "base_run=$BASE"
    echo "epoch=$EP"
    echo "source_commit=$(git -C "$SNAP" rev-parse HEAD)"
    echo "config=$CFG"
    echo "note=A6a vs N3 BPTT0 postfix baseline, same epoch, inference only; "
    echo "note2=b403963 snapshot + baseline config, A6a delta is a training loss only"
    sha256sum "$ARM/epoch_${EP}.pth" "$BASE/epoch_${EP}.pth" \
        "$SNAP/$CFG" "$SNAP/tools/eval_tools/TJ4D-eval.py"
    for TAG in arm_ep${EP} base_ep${EP}; do
        sha256sum "$OUT/${TAG}_eval.log" "$OUT/${TAG}_pts_bbox.pkl"
    done
} > "$OUT/artifact_sha256.txt"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) SUPERVISOR_DONE"

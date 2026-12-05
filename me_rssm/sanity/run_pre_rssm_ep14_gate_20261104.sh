#!/usr/bin/env bash
# Read-only ep14 gate audit for the pre-RSSM geometry matched train.
# Uses one allowed physical project GPU (5/6/7), three shards concurrently.
set -euo pipefail

SNAP=/data/lurui/source/r4det_pre_rssm_matched24e_20261103
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
AUDIT_GPU=${AUDIT_GPU:-5}
OUT=${OUT:-/data/lurui/work_dirs/regression_pre_rssm_ep14_gate_20261104}
REF_CFG=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
REF_CKPT=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_14.pth
CAND_CFG=$SNAP/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_regression_pre_rssm_matched24e_gpu4_20261103.py
CAND_CKPT=/data/lurui/work_dirs/regression_pre_rssm_matched24e_gpu4_seed0_20261103/epoch_14.pth

case "$AUDIT_GPU" in 5|6|7) ;; *) echo "AUDIT_GPU must be one of 5/6/7" >&2; exit 2 ;; esac
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/controller.log"; }
trap 'rc=$?; log "EXIT rc=$rc"; exit $rc' EXIT
[[ $(( $(nvidia-smi -i "$AUDIT_GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') )) -lt 1000 ]] \
  || { log "ABORT GPU${AUDIT_GPU} busy"; exit 1; }

run_audit() {
  local arm=$1 audit=$2 cfg=$3 ckpt=$4 script
  case "$audit" in
    recall) script=audit_pre_nms_recall.py ;;
    match) script=audit_pre_nms_match_quality.py ;;
    *) log "invalid audit=$audit"; exit 2 ;;
  esac
  local root="$OUT/$arm/$audit"
  mkdir -p "$root"
  log "START arm=$arm audit=$audit"
  local pids=()
  for shard in 0 1 2; do
    CUDA_VISIBLE_DEVICES="$AUDIT_GPU" PYTHONPATH="$SNAP" PYTHONWARNINGS=ignore \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      NUMBA_CUDA_FORCE_PTX_VERSION=82 NATTEN_LOG_LEVEL=critical \
      "$PY" "$SNAP/tools/$script" --config "$cfg" --checkpoint "$ckpt" \
      --out-dir "$root/shard$shard" --gpu-id 0 --workers 2 \
      --shard-index "$shard" --num-shards 3 \
      > "$root/shard$shard.log" 2>&1 &
    pids+=("$!")
  done
  local rc=0
  for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
  [[ $rc -eq 0 ]] || { log "FAIL arm=$arm audit=$audit"; exit 64; }
  if [[ "$audit" == recall ]]; then
    "$PY" "$SNAP/tools/merge_pre_nms_audits.py" \
      --shards "$root/shard0/report.json" "$root/shard1/report.json" "$root/shard2/report.json" \
      --out-dir "$root/merged" > "$root/merge.log" 2>&1
  else
    "$PY" "$SNAP/tools/merge_pre_nms_match_quality.py" \
      --shards "$root/shard0/report.json" "$root/shard1/report.json" "$root/shard2/report.json" \
      --out-dir "$root/merged" > "$root/merge.log" 2>&1
  fi
  log "DONE arm=$arm audit=$audit"
}

run_audit ref recall "$REF_CFG" "$REF_CKPT"
run_audit cand recall "$CAND_CFG" "$CAND_CKPT"
run_audit ref match "$REF_CFG" "$REF_CKPT"
run_audit cand match "$CAND_CFG" "$CAND_CKPT"

"$PY" "$SNAP/tools/compare_regression_counterfactual.py" \
  --reference-report "$OUT/ref/recall/merged/report.json" \
  --candidate-report "$OUT/cand/recall/merged/report.json" \
  --reference-match "$OUT/ref/match/merged/report.json" \
  --candidate-match "$OUT/cand/match/merged/report.json" \
  --out "$OUT/compare.json" > "$OUT/compare.log" 2>&1
log "COMPARE done"

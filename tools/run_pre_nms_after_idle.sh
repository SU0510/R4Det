#!/usr/bin/env bash
# Fail closed, keep receipts OUTSIDE audit-owned output directories.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BASE=${PRENMS_BASE:-/data/lurui/work_dirs/pre_nms_candidate_audit_recovery_20261019}
PY=${PRENMS_PYTHON:-/home/lurui/envs/miniforge3/envs/r4det/bin/python}
CFG=/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py
CKPT=/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth
mkdir -p "$BASE"
exec 9>"$BASE/controller.lock"
flock -n 9 || exit 2
log() { printf '%s %s\n' "$(date -Is)" "$*"; }
trap 'rc=$?; printf "exit_code=%s\nfinished_at=%s\n" "$rc" "$(date -Is)" > "$BASE/exit_receipt.txt"; log "EXIT code=$rc"' EXIT
[[ ! -e "$BASE/smoke" && ! -e "$BASE/full" ]] || { log 'ABORT outputs already exist'; exit 2; }
free_count=0
while (( free_count < 2 )); do
  free=true
  for gpu in 5 6 7; do
    line=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    IFS=, read -r mem util <<< "$line"
    [[ $mem =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $util =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] || exit 2
    if (( mem > 200 || util > 5 )); then free=false; fi
  done
  if "$free"; then free_count=$((free_count + 1)); else free_count=0; fi
  log "GPU567 idle_checks=$free_count/2"
  if (( free_count < 2 )); then sleep 30; fi
done
# Snapshot committed source so unrelated concurrent workspace edits cannot leak in.
SNAPSHOT="$BASE/source"
mkdir "$SNAPSHOT"
git -C "$ROOT" rev-parse HEAD > "$BASE/source_commit.txt"
git -C "$ROOT" archive HEAD | tar -x -C "$SNAPSHOT"
for name in data checkpoints work_dirs; do
  if [[ ! -e "$SNAPSHOT/$name" && -e "$ROOT/$name" ]]; then ln -s "$ROOT/$name" "$SNAPSHOT/$name"; fi
done
export PYTHONPATH="$SNAPSHOT" CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CUDA_FORCE_PTX_VERSION=82 NATTEN_LOG_LEVEL=critical
cd "$SNAPSHOT"
for stage in smoke full; do
  extra=()
  if [[ "$stage" == smoke ]]; then extra=(--limit 32); fi
  printf 'started_at=%s\nphysical_gpu=6\nconfig=%s\ncheckpoint=%s\n' "$(date -Is)" "$CFG" "$CKPT" > "$BASE/${stage}_launch_receipt.txt"
  log "START $stage"
  timeout 14400 "$PY" "$SNAPSHOT/tools/audit_pre_nms_recall.py" --config "$CFG" --checkpoint "$CKPT" --out-dir "$BASE/$stage" --gpu-id 0 --workers 2 "${extra[@]}" > "$BASE/$stage.log" 2>&1
  "$PY" - "$BASE/$stage/report.json" "$stage" <<'PY'
import json, sys
r=json.load(open(sys.argv[1]))
expected=32 if sys.argv[2]=='smoke' else 2040
assert r['status']=='complete' and r['n_frames']==expected, (r['status'], r['n_frames'])
PY
  log "COMPLETE $stage"
done
log 'COMPLETE all; audit only, no automatic long training'

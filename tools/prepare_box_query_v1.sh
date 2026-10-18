#!/usr/bin/env bash
# PREPARATION ONLY. Never launches fit-screen/fit-cache/formal training.
# Physical card must be idle; existing jobs are never stopped or queued against.
set -euo pipefail
ROOT="$(rtk proxy dirname "$(rtk proxy dirname "$(rtk proxy realpath "$0")")")"
cd "$ROOT"
GPU="${1:-5}"
OUT="${2:-/data/lurui/work_dirs/box_query_v1_prepare}"
AUX_GPU="${3:-$GPU}"
PY="${PYTHON:-/home/lurui/envs/miniforge3/envs/r4det/bin/python}"
if [[ "$GPU" != 5 && "$GPU" != 6 && "$GPU" != 7 ]]; then
  printf "%s\n" "Only physical GPU 5/6/7 is permitted" >&2
  exit 2
fi
# Refuse the whole workflow before creating an output tree on an occupied card.
rtk proxy "$PY" -c "import runpy; runpy.run_path('tools/box_query.py')['gpu_guard']($GPU)"
if [[ "$AUX_GPU" != "$GPU" ]]; then
  rtk proxy "$PY" -c "import runpy; runpy.run_path('tools/box_query.py')['gpu_guard']($AUX_GPU)"
fi
if [[ -e "$OUT" ]]; then
  printf "%s\n" "Output exists: choose a new preparation directory; no overwrite" >&2
  exit 2
fi
rtk proxy mkdir -p "$OUT"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPU"
rtk proxy "$PY" tools/box_query.py preflight --build-source --production-shapes --out "$OUT/cpu.json"
# Cheap CPU-only full data-contract coverage before a long source forward.
rtk proxy "$PY" tools/box_query.py audit-gt --split all --out "$OUT/gt_audit.json"
if [[ "$AUX_GPU" == "$GPU" ]]; then
  rtk proxy "$PY" tools/box_query.py smoke --gpu "$GPU" --out "$OUT/smoke.json"
  rtk proxy "$PY" tools/box_query.py export --gpu "$GPU" --split val --kind predictions --out "$OUT/val_predictions"
else
  # Independent, new-plan evidence. No DDP/seed/budget change to screening.
  rtk proxy "$PY" tools/box_query.py smoke --gpu "$AUX_GPU" --out "$OUT/smoke.json" > "$OUT/smoke.log" 2>&1 &
  SMOKE_PID=$!
  rtk proxy "$PY" tools/box_query.py export --gpu "$GPU" --split val --kind predictions --out "$OUT/val_predictions" > "$OUT/export.log" 2>&1 &
  EXPORT_PID=$!
  RC=0
  wait "$SMOKE_PID" || RC=$?
  wait "$EXPORT_PID" || RC=$?
  if [[ "$RC" != 0 ]]; then
    printf '%s\n' "Parallel smoke/export failed; see $OUT/smoke.log and $OUT/export.log" >&2
    exit "$RC"
  fi
fi
rtk proxy "$PY" tools/box_query.py oracle --gpu "$GPU" --dump "$OUT/val_predictions" --out "$OUT/oracle.json"
rtk proxy "$PY" tools/box_query.py gate --smoke "$OUT/smoke.json" --oracle "$OUT/oracle.json" --out "$OUT/launch_gate.json"
printf "%s\n" "Preparation complete. No fitting/training started." "Gate: $OUT/launch_gate.json"

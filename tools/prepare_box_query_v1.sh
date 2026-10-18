#!/usr/bin/env bash
# PREPARATION ONLY. Never launches fit-screen/fit-cache/formal training.
# Physical card must be idle; existing jobs are never stopped or queued against.
set -euo pipefail
ROOT="$(rtk proxy dirname "$(rtk proxy dirname "$(rtk proxy realpath "$0")")")"
cd "$ROOT"
GPU="${1:-5}"
OUT="${2:-/data/lurui/work_dirs/box_query_v1_prepare}"
PY="${PYTHON:-/home/lurui/envs/miniforge3/envs/r4det/bin/python}"
if [[ "$GPU" != 5 && "$GPU" != 6 && "$GPU" != 7 ]]; then
  printf "%s\n" "Only physical GPU 5/6/7 is permitted" >&2
  exit 2
fi
# Refuse the whole workflow before creating an output tree on an occupied card.
rtk proxy "$PY" -c "import runpy; runpy.run_path('tools/box_query.py')['gpu_guard']($GPU)"
if [[ -e "$OUT" ]]; then
  printf "%s\n" "Output exists: choose a new preparation directory; no overwrite" >&2
  exit 2
fi
rtk proxy mkdir -p "$OUT"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPU"
rtk proxy "$PY" tools/box_query.py preflight --build-source --production-shapes --out "$OUT/cpu.json"
rtk proxy "$PY" tools/box_query.py smoke --gpu "$GPU" --out "$OUT/smoke.json"
rtk proxy "$PY" tools/box_query.py export --gpu "$GPU" --split val --kind predictions --out "$OUT/val_predictions"
rtk proxy "$PY" tools/box_query.py oracle --gpu "$GPU" --dump "$OUT/val_predictions" --out "$OUT/oracle.json"
rtk proxy "$PY" tools/box_query.py gate --smoke "$OUT/smoke.json" --oracle "$OUT/oracle.json" --out "$OUT/launch_gate.json"
printf "%s\n" "Preparation complete. No fitting/training started." "Gate: $OUT/launch_gate.json"

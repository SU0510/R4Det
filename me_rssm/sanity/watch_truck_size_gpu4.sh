#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lurui/workspace/R4Det"
OUT="${1:-/data/lurui/work_dirs/truck_size_repair_short_gpu4_20261020}"
LOG="${OUT}.watchdog.log"
LOCK="${OUT}.watchdog.lock"
PYTHON="/home/lurui/envs/miniforge3/envs/r4det/bin/python"
PLAN="$ROOT/me_rssm/box_query/experiment_truck_size_repair_20261020.json"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
POLL_SECONDS="${POLL_SECONDS:-30}"

mkdir -p "$(dirname "$OUT")"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "watchdog already owns $LOCK" >&2
  exit 0
fi
if pgrep -af "tools/train_truck_size_reader.py.*--out $OUT" >/dev/null; then
  echo "matching trainer is already running" >&2
  exit 0
fi
if [[ -e "$OUT" ]]; then
  echo "output already exists: $OUT" >&2
  exit 1
fi

started=$(date -u +%s)
echo "$(date -u +%FT%TZ) waiting for physical GPU4" | tee -a "$LOG"
while true; do
  read -r mem util < <(nvidia-smi --id=4 \
    --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  now=$(date -u +%s)
  if (( now - started > MAX_WAIT_SECONDS )); then
    echo "$(date -u +%FT%TZ) timeout waiting for GPU4" | tee -a "$LOG" >&2
    exit 2
  fi
  if (( mem <= 1024 && util <= 5 )); then
    echo "$(date -u +%FT%TZ) GPU4 idle (${mem} MiB, ${util}%); launching" | tee -a "$LOG"
    break
  fi
  echo "$(date -u +%FT%TZ) GPU4 busy (${mem} MiB, ${util}%); sleeping ${POLL_SECONDS}s" >> "$LOG"
  sleep "$POLL_SECONDS"
done

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=4
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export WANDB_MODE=disabled
exec "$PYTHON" tools/train_truck_size_reader.py \
  --plan "$PLAN" --out "$OUT" >> "$LOG" 2>&1

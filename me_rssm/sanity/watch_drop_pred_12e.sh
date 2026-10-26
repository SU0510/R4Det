#!/bin/bash
# Keep the drop-pred 12e single-GPU screen alive on GPU4 (prereg:
# docs/drop_pred_screen_prereg_20261025.md). Manages ONLY this work-dir
# and GPU4; never touches the N4 B1/B2 chain on GPU 5/6/7. Bounded
# restarts to avoid thrash (same contract as watch_balanced_pred_12e.sh).
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/drop_pred_12e_screen_seed0_20261025
CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
FINAL="$WD/epoch_12.pth"
MAX_RESTARTS=8
PATTERN="train_vod_runtime.py.*drop_pred"
restarts=0
cd "$REPO"
log() { echo "$(date '+%F %T') $*" >> "$WD/watchdog.log"; }
log "watchdog start (pid=$$) final=$FINAL"
while true; do
  [ -f "$FINAL" ] && { log "epoch_12.pth present -> screen complete, exiting"; break; }
  if pgrep -f "$PATTERN" >/dev/null 2>&1; then
    sleep 120; continue
  fi
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
    log "MAX_RESTARTS=$MAX_RESTARTS reached and training not alive -> give up"; break
  fi
  LATEST=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sed -E 's/.*epoch_([0-9]+)\.pth/\1/;t;d' | sort -n | tail -1)
  restarts=$((restarts+1))
  RES=()
  [ -n "$LATEST" ] && RES=(--resume-from "$WD/epoch_$LATEST.pth")
  log "restart #$restarts resume=${LATEST:-none} (no live proc, $FINAL absent)"
  CUDA_VISIBLE_DEVICES=4 setsid nohup "$PY" tools/train_vod_runtime.py \
    --config "$CFG" --work-dir "$WD" --seed 0 --deterministic --detect-anomaly off \
    --cfg-options data.workers_per_gpu=1 "${RES[@]}" \
    >> "$WD/restart_w${restarts}.log" 2>&1 &
  log "relaunched pid=$!"
  sleep 180
done
log "watchdog exit"

#!/bin/bash
# Keep the Predictive Prior Readout 12e single-GPU screen alive on GPU4.
# Preregistration: docs/predictive_prior_readout_prereg_20261027.md.
# Manages ONLY this work-dir and GPU4; never touches the independent 5/6/7 run.
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/prior_readout_12e_screen_seed0_20261027
CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
FINAL="$WD/epoch_12.pth"
MAX_RESTARTS=8
PATTERN="train_vod_runtime.py.*prior_readout"
restarts=0
cd "$REPO" || exit 1
mkdir -p "$WD"
log() { echo "$(date '+%F %T') $*" >> "$WD/watchdog.log"; }
CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
log "watchdog start (pid=$$) final=$FINAL cfg_sha256=$CFG_SHA"
while true; do
  if [ -f "$FINAL" ]; then
    log "epoch_12.pth present -> screen complete, exiting"
    break
  fi
  if pgrep -f "$PATTERN" >/dev/null 2>&1; then
    sleep 120
    continue
  fi
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
    log "MAX_RESTARTS=$MAX_RESTARTS reached and training not alive -> give up"
    break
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

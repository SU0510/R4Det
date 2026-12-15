#!/bin/bash
# Keep the posterior-delta-readout 12e screen alive on GPU4 only.
# Preregistration: docs/posterior_delta_readout_prereg_20261031.md
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/posterior_delta_readout_12e_screen_seed0_20261031
CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_posterior_delta_readout_20261031.py
MODEL=me_rssm/posterior_delta_readout_rssm.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
FINAL="$WD/epoch_12.pth"
MAX_RESTARTS=8
PATTERN="train_vod_runtime.py.*posterior_delta_readout_12e_screen_seed0_20261031"
EXPECTED_CFG_SHA=518594c5b7767e7404dd6221b9aeccc21f2d541637c8d505f80eb2e4f4954110
EXPECTED_MODEL_SHA=92f55887e97f4ca7ce020103c4760a22070c5db4d470c98a7adefdd2ac268a46
restarts=0
cd "$REPO" || exit 1
mkdir -p "$WD"
log() { echo "$(date '+%F %T') $*" >> "$WD/watchdog.log"; }

CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
MODEL_SHA=$(sha256sum "$MODEL" | awk '{print $1}')
log "watchdog start pid=$$ cfg_sha256=$CFG_SHA model_sha256=$MODEL_SHA"
if [ "$CFG_SHA" != "$EXPECTED_CFG_SHA" ] || \
   [ "$MODEL_SHA" != "$EXPECTED_MODEL_SHA" ]; then
  log "FROZEN SHA MISMATCH -> refusing launch"
  exit 2
fi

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
  restarts=$((restarts + 1))
  RES=()
  [ -n "$LATEST" ] && RES=(--resume-from "$WD/epoch_$LATEST.pth")
  log "restart #$restarts resume=${LATEST:-none} (no live proc, final absent)"
  CUDA_VISIBLE_DEVICES=4 setsid nohup "$PY" tools/train_vod_runtime.py \
    --config "$CFG" --work-dir "$WD" --seed 0 --deterministic \
    --detect-anomaly off --cfg-options data.workers_per_gpu=1 "${RES[@]}" \
    >> "$WD/restart_w${restarts}.log" 2>&1 &
  log "relaunched pid=$!"
  sleep 180
done
log "watchdog exit"

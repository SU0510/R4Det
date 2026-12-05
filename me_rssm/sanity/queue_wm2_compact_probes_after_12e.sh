#!/bin/bash
# Run the preregistered WM-2 latent-only probes after the 12e screen exits.
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/wm2_compact_action_12e_seed0_20261102
CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_wm2_compact_action_20261102.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
QDIR=/data/lurui/work_dirs/wm2_compact_probe_queue_20261102
QLOG="$QDIR/queue.log"
mkdir -p "$QDIR"
cd "$REPO" || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }

log "queue start (pid=$$); waiting for $WD/epoch_12.pth and trainer exit"
WAITED=0
while true; do
  if [ -f "$WD/epoch_12.pth" ] && ! pgrep -f "train_vod_runtime.py.*wm2_compact_action_20261102" >/dev/null 2>&1; then
    log "12e checkpoint present and trainer exited"
    break
  fi
  WAITED=$((WAITED + 1))
  if [ "$WAITED" -gt 1440 ]; then
    log "ABORT: 12e not complete after ~48 h"
    exit 1
  fi
  sleep 120
done

for epoch in 4 8 12; do
  CKPT="$WD/epoch_${epoch}.pth"
  OUT="docs/evidence/wm2_compact_world_prediction_ep${epoch}_20261102.json"
  if [ ! -f "$CKPT" ]; then
    log "ABORT: missing $CKPT"
    exit 1
  fi
  log "running compact latent probe ep${epoch}"
  CUDA_VISIBLE_DEVICES=4 timeout 3600 "$PY" me_rssm/sanity/probe_compact_world_prediction.py \
    --config "$CFG" --checkpoint "$CKPT" --out "$OUT" \
    --num-samples 128 --calibration-count 64 --workers 1 \
    > "$QDIR/ep${epoch}_probe.log" 2>&1
  RC=$?
  log "ep${epoch} probe exit=$RC out=$OUT"
done
log "queue done"


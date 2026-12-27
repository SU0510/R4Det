#!/usr/bin/env bash
# Keep the A8 24e seed0 geometry run alive on GPU5/6/7 only.
# Prereg: docs/geometry_arm_a8_code_weight_z_h_prereg_20261101.md
set -u
REPO=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_a8_e3263f3_20261101
CFG_REL=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_code_weight_z_h_20261101.py
WD=/data/lurui/work_dirs/a8_code_weight_z_h_seed0_20261101
CFG=$SNAP/$CFG_REL
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
FINAL="$WD/epoch_24.pth"
MAX_RESTARTS=5
PATTERN="train_vod_runtime.py.*a8_code_weight_z_h_seed0_20261101"
EXPECTED_COMMIT=e3263f3097228fca5ab50e4ef31a685116320e60
EXPECTED_CFG_SHA=ffccedce04b2211843d9340b7499585efa8fb0e8ebe1472ea9595dff4dca2641
restarts=0
cd "$SNAP" || exit 1
mkdir -p "$WD"
log() { echo "$(date -u '+%F %T') $*" >> "$WD/watchdog.log"; }

CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
if [ "$(git rev-parse HEAD 2>/dev/null || true)" != "$EXPECTED_COMMIT" ] || \
   [ "$CFG_SHA" != "$EXPECTED_CFG_SHA" ]; then
  log "FROZEN COMMIT/SHA MISMATCH -> refusing launch"
  exit 2
fi
log "watchdog start pid=$$ cfg_sha256=$CFG_SHA"

while true; do
  if [ -f "$FINAL" ]; then
    log "epoch_24.pth present -> run complete, exiting"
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
  CUDA_VISIBLE_DEVICES=5,6,7 SEED=0 PORT=$((27416 + restarts)) setsid nohup \
    bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off \
    --deterministic --work-dir "$WD" "${RES[@]}" \
    >> "$WD/watchdog_restart_w${restarts}.log" 2>&1 < /dev/null &
  log "relaunched pid=$!"
  sleep 180
done
log "watchdog exit"

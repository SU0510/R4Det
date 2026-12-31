#!/bin/bash
# Keep the WM-1 strict-causal-prior 12e screen alive on GPU4 only.
# Preregistration: docs/wm1_strict_prior_prereg_20261101.md
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/wm1_strict_prior_readout_12e_seed0_20261101
CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_strict_prior_readout_20261101.py
MODEL=me_rssm/strict_prior_readout_rssm.py
SMOKE_CFG=me_rssm/sanity/strict_prior_readout_smoke_100iter.py
SMOKE_REPORT=docs/evidence/wm1_strict_prior_smoke_20261101.json
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
FINAL="$WD/epoch_12.pth"
MAX_RESTARTS=8
PATTERN="train_vod_runtime.py.*wm1_strict_prior_readout_12e_seed0_20261101"
EXPECTED_CFG_SHA=9644d360cef0e65a497757cddbec7373b7c61f22bc40a434a80890d7b563be72
EXPECTED_MODEL_SHA=43c1f47efe3e3203569ed7d5fec183434d738ca5f7fe72d8e805036f2fb45c96
EXPECTED_SMOKE_SHA=22fb75fa813746c8a7a562e8c8a65724c0b3a1c15a98aff4b6514cede133736a
restarts=0
cd "$REPO" || exit 1
mkdir -p "$WD"
exec 9>"$WD/watchdog.lock"
flock -n 9 || exit 0
log() { echo "$(date '+%F %T') $*" >> "$WD/watchdog.log"; }

CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
MODEL_SHA=$(sha256sum "$MODEL" | awk '{print $1}')
SMOKE_SHA=$(sha256sum "$SMOKE_CFG" | awk '{print $1}')
log "watchdog start pid=$$ cfg_sha256=$CFG_SHA model_sha256=$MODEL_SHA smoke_sha256=$SMOKE_SHA"
if [ "$CFG_SHA" != "$EXPECTED_CFG_SHA" ] || \
   [ "$MODEL_SHA" != "$EXPECTED_MODEL_SHA" ] || \
   [ "$SMOKE_SHA" != "$EXPECTED_SMOKE_SHA" ]; then
  log "FROZEN SHA MISMATCH -> refusing launch"
  exit 2
fi
if ! "$PY" - "$SMOKE_REPORT" "$EXPECTED_SMOKE_SHA" <<'PY'
import json
import sys
path, expected_sha = sys.argv[1:]
with open(path) as f:
    report = json.load(f)
ok = (report.get('verdict') == 'S0_PASS' and
      report.get('config_sha256') == expected_sha)
raise SystemExit(0 if ok else 1)
PY
then
  log "S0 smoke gate missing or failed -> refusing launch"
  exit 3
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
  GPU4_USED=$(nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  if [ "${GPU4_USED:-99999}" -ge 2000 ]; then
    log "GPU4 busy before restart (${GPU4_USED:-unknown} MiB); wait"
    sleep 120
    continue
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

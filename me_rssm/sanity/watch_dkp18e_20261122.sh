#!/usr/bin/env bash
# S230 watchdog v2: decoded-kp FRESH 18e arm (GPU7, port 27576).
# Template: me_rssm/sanity/watch_gpu1sgcb_v2_20261117.sh (adopt-if-alive +
# grace re-check). Resume budget 8 per task order; completes at epoch_18.pth.
# GPU isolation: CUDA_VISIBLE_DEVICES=7 only; GPU4/5/6 untouched.
# Supersedes watch_dkp_ws6e_20261122.sh (6e warm-start design rejected).
set -uo pipefail
REPO=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122
PORT=27576
MAX_RESUME=8
FINAL_CKPT=epoch_18.pth

mkdir -p "$RUN_WD"
LOG="$RUN_WD/watchdog.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

launch() {
  cd "$REPO"
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
  CUDA_VISIBLE_DEVICES=7 setsid nohup "$PY" -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=$PORT \
    --nproc_per_node=1 tools/train_vod_runtime.py --launcher pytorch \
    --config "$CFG" --work-dir "$RUN_WD" --seed 0 --detect-anomaly off \
    "$@" >> "$RUN_WD/launch.log" 2>&1 &
  echo $! > "$RUN_WD/launcher.pid"
  log "LAUNCHED launcher_pid=$(cat "$RUN_WD/launcher.pid") args=$*"
}

log "START dkp18e watchdog (max_resume=$MAX_RESUME, adopt-if-alive, port=$PORT)"
pid=$(cat "$RUN_WD/launcher.pid" 2>/dev/null || echo 0)
# adopt only a POSITIVE live pid: kill -0 0 targets our own process group
# and would always succeed (first-launch trap, fixed vs the template).
if [[ "$pid" -gt 0 ]] && kill -0 "$pid" 2>/dev/null; then
  log "ADOPTED live launcher pid=$pid (no double launch)"
else
  if [[ -s "$RUN_WD/latest.pth" ]]; then
    launch --resume-from "$RUN_WD/latest.pth"
  else
    launch
  fi
fi
n=0
while :; do
  sleep 300
  if [[ -s "$RUN_WD/$FINAL_CKPT" ]]; then
    log "COMPLETE $FINAL_CKPT on disk"
    exit 0
  fi
  pid=$(cat "$RUN_WD/launcher.pid" 2>/dev/null || echo 0)
  if [[ "$pid" -gt 0 ]] && kill -0 "$pid" 2>/dev/null; then
    continue
  fi
  sleep 60
  if [[ -s "$RUN_WD/$FINAL_CKPT" ]]; then
    log "COMPLETE $FINAL_CKPT on disk (post-grace)"
    exit 0
  fi
  if (( n >= MAX_RESUME )); then
    log "ABORT resume budget exhausted ($n/$MAX_RESUME)"
    exit 61
  fi
  n=$((n + 1))
  if [[ -s "$RUN_WD/latest.pth" ]]; then
    log "DEATH detected (pid=$pid); resume #$n from latest.pth"
    launch --resume-from "$RUN_WD/latest.pth"
  else
    log "DEATH detected (pid=$pid) with no checkpoint; fresh restart #$n"
    launch
  fi
done

#!/usr/bin/env bash
# v2 watchdog for gpu1sgcb (GPU7, port 27572): adopt-if-alive + resume budget 30.
# v1 lost 4/8 resumes to epoch-boundary SIGKILLs (RAM-pressure OOM killer
# pattern, machine at 203/247 GB). This version: (1) adopts a live launcher
# instead of double-launching, (2) MAX_RESUME=30, (3) same 300 s discipline.
set -uo pipefail
REPO=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu1sgcb.py
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_gpu4_seed0_20261116
PORT=27568
MAX_RESUME=30

mkdir -p "$RUN_WD"
LOG="$RUN_WD/watchdog.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

launch() {
  cd "$REPO"
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
  CUDA_VISIBLE_DEVICES=4 setsid nohup "$PY" -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=$PORT \
    --nproc_per_node=1 tools/train_vod_runtime.py --launcher pytorch \
    --config "$CFG" --work-dir "$RUN_WD" --seed 0 --detect-anomaly off \
    "$@" >> "$RUN_WD/launch.log" 2>&1 &
  echo $! > "$RUN_WD/launcher.pid"
  log "LAUNCHED launcher_pid=$(cat "$RUN_WD/launcher.pid") args=$*"
}

log "START v2 watchdog (max_resume=$MAX_RESUME, adopt-if-alive)"
pid=$(cat "$RUN_WD/launcher.pid" 2>/dev/null || echo 0)
if kill -0 "$pid" 2>/dev/null; then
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
  if [[ -s "$RUN_WD/epoch_18.pth" ]]; then
    log "COMPLETE epoch_18.pth on disk"
    exit 0
  fi
  pid=$(cat "$RUN_WD/launcher.pid" 2>/dev/null || echo 0)
  if kill -0 "$pid" 2>/dev/null; then
    continue
  fi
  sleep 60
  if [[ -s "$RUN_WD/epoch_18.pth" ]]; then
    log "COMPLETE epoch_18.pth on disk (post-grace)"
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

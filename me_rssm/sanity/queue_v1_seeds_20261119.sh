#!/usr/bin/env bash
# v1 (LACA+SGCB, single-GPU GA6, 18e) multi-seed replication queue on GPU5.
# Waits for the in-flight seed0 repro (sgcbv1_repro18e_gpu5_20261116,
# another session, ~ep17 on 2026-11-19) to finish, then runs seeds
# 3407 / 42 / 1234 / 2026 sequentially. Per-seed: babysit with resume
# (budget 10), next seed only after epoch_18.pth is on disk.
set -uo pipefail
REPO=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py
PORT=27574
WAIT_WD=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116
LOG=/data/lurui/work_dirs/queue_v1_seeds_20261119.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

launch() {  # $1 = seed, $2 = work_dir, $3... = extra args
  local SEED=$1; local WD=$2; shift 2
  cd "$REPO"
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
  CUDA_VISIBLE_DEVICES=5 setsid nohup "$PY" -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=$PORT \
    --nproc_per_node=1 tools/train_vod_runtime.py --launcher pytorch \
    --config "$CFG" --work-dir "$WD" --seed "$SEED" --detect-anomaly off \
    "$@" >> "$WD/launch.log" 2>&1 &
  echo $! > "$WD/launcher.pid"
  log "LAUNCHED seed=$SEED pid=$(cat "$WD/launcher.pid") args=$*"
}

log "QUEUE START: waiting for $WAIT_WD/epoch_18.pth"
while [[ ! -s "$WAIT_WD/epoch_18.pth" ]]; do sleep 300; done
log "seed0 repro complete; starting seed queue"

for SEED in 3407 42 1234 2026; do
  WD=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_seed${SEED}_20261119
  mkdir -p "$WD"
  n=0
  if [[ -s "$WD/epoch_18.pth" ]]; then log "seed=$SEED already complete"; continue; fi
  if [[ -s "$WD/latest.pth" ]]; then launch "$SEED" "$WD" --resume-from "$WD/latest.pth"; else launch "$SEED" "$WD"; fi
  while :; do
    sleep 300
    [[ -s "$WD/epoch_18.pth" ]] && { log "seed=$SEED COMPLETE"; break; }
    pid=$(cat "$WD/launcher.pid" 2>/dev/null || echo 0)
    kill -0 "$pid" 2>/dev/null && continue
    sleep 60
    [[ -s "$WD/epoch_18.pth" ]] && { log "seed=$SEED COMPLETE (post-grace)"; break; }
    if (( n >= 10 )); then log "seed=$SEED ABORT budget exhausted"; break 2; fi
    n=$((n + 1))
    if [[ -s "$WD/latest.pth" ]]; then log "seed=$SEED death; resume #$n"; launch "$SEED" "$WD" --resume-from "$WD/latest.pth"; else log "seed=$SEED death; fresh #$n"; launch "$SEED" "$WD"; fi
  done
done
log "QUEUE DONE"

#!/bin/bash
# Watchdog for MCI-Pred arm (MCI-v2 + next_frame_predictor, Dreamer-style
# LR warmup 1000 iters + KL constant-full from ep0). 24e on GPU 5/6/7.
#
# Single-variable test: base = MCI-v2 (..._mci.py, Xavier-init fix already
# in mci_rssm.py:390). Only adds use_next_frame_predictor=True + pred_weight=3.
# G2 gate (§107 probe at ep8/ep16): next_frame prior cal_r2 >= 0.70.
#
# Accelerations from docs/todo.md:
#   - anomaly off (mandatory, §109.5)
#   - workers_per_gpu 2->4 (safe)
#   - drop --deterministic (~3-8%, gives up bitwise reproducibility)
# find_unused_parameters already False in base; NCCL_P2P/IB kept (needs A/B).
#
# GPU gate: waits for GPU 5/6/7 to be free (< 1GB used each) before launching.
# changchen's gs_window.py occupied 5/6/7 at launch attempt time; this gate
# auto-starts training when those GPUs are released.
set -u
REPO=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/mci_pred_24e_seed0
CFG=me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_mci_pred.py
PYBIN=/home/lurui/envs/miniforge3/envs/r4det/bin
export PATH="$PYBIN:$PATH"
FINAL="$WD/epoch_24.pth"
MAX_RESTARTS=8
PATTERN="train_vod_runtime.py.*mci_pred"
GPU_IDS="5 6 7"
GPU_FREE_THRESH=1024  # MiB; below this = free
restarts=0
cd "$REPO"
log() { echo "$(date '+%F %T') $*" >> "$WD/watchdog.log"; }

gpus_free() {
  for id in $GPU_IDS; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$id" 2>/dev/null | tr -d ' ')
    [ -z "$used" ] && used=99999
    [ "$used" -ge "$GPU_FREE_THRESH" ] && return 1
  done
  return 0
}

log "watchdog start (pid=$$) final=$FINAL"
log "waiting for GPU 5/6/7 to be free (< ${GPU_FREE_THRESH} MiB each)"
gpu_wait_rounds=0
while true; do
  [ -f "$FINAL" ] && { log "epoch_24.pth present -> complete, exiting"; break; }
  if ! gpus_free; then
    gpu_wait_rounds=$((gpu_wait_rounds+1))
    [ $((gpu_wait_rounds % 10)) -eq 1 ] && log "GPU 5/6/7 still busy (round $gpu_wait_rounds)"
    sleep 300
    continue
  fi
  if pgrep -f "$PATTERN" >/dev/null 2>&1; then
    sleep 120; continue
  fi
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
    log "MAX_RESTARTS=$MAX_RESTARTS reached -> give up"; break
  fi
  LATEST=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sed -E 's/.*epoch_([0-9]+)\.pth/\1/;t;d' | sort -n | tail -1)
  restarts=$((restarts+1))
  RES=()
  [ -n "$LATEST" ] && RES=(--resume-from "$WD/epoch_$LATEST.pth")
  log "GPU 5/6/7 free; restart #$restarts resume=${LATEST:-none}"
  CUDA_VISIBLE_DEVICES=5,6,7 setsid nohup bash "$REPO/tools/dist_train_runtime.sh" \
    "$CFG" 3 --detect-anomaly off --work-dir "$WD" \
    --cfg-options data.workers_per_gpu=4 "${RES[@]}" \
    >> "$WD/restart_w${restarts}.log" 2>&1 &
  log "relaunched pid=$!"
  sleep 180
done
log "watchdog exit"

#!/usr/bin/env bash
# Babysit watchdog for the CBM-deadlock-fix 18e run (GPU 5/6/7, port 27562).
# Supersedes watch_cbm_20261109.sh: the 2026-11-09 run was killed at ep6
# after probe5 proved CBM contributed +0.05 (noise) because emb_proj <->
# ctx_proj were mutually deadlocked at zero init. Code fix: commit ba68018
# (tiny nonzero ctx_proj emb-column init; T12 regression; suite 11/11).
# Same config/protocol/topology as the killed run (bs2 x GA2 x 3 GPUs,
# effective batch 12, N3/BPTT0, 18e cosine, seed0, freeze package +
# sample_norecompute all zero-semantics and already validated in-run).
# - polls every 300 s (low-frequency discipline)
# - resume-on-death from latest.pth, max 8 resumes
# - completion = epoch_18.pth on disk (interval=2, even-epoch protocol)
# - kill/monitor by launcher PID file (212.3 lesson)
set -uo pipefail
REPO=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card.py
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112
PORT=27566
MAX_RESUME=8

mkdir -p "$RUN_WD"
LOG="$RUN_WD/watchdog.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

launch() {
  cd "$REPO"
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
  CUDA_VISIBLE_DEVICES=5,6,7 setsid nohup "$PY" -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=$PORT \
    --nproc_per_node=3 tools/train_vod_runtime.py --launcher pytorch \
    --config "$CFG" --work-dir "$RUN_WD" --seed 0 --detect-anomaly off \
    "$@" >> "$RUN_WD/launch.log" 2>&1 &
  echo $! > "$RUN_WD/launcher.pid"
  log "LAUNCHED launcher_pid=$(cat "$RUN_WD/launcher.pid") args=$*"
}

log "START watchdog (max_resume=$MAX_RESUME, port=$PORT, deadlock-fix build ba68018)"
if [[ -s "$RUN_WD/latest.pth" ]]; then
  launch --resume-from "$RUN_WD/latest.pth"   # restart-survivor path (2026-11-11)
else
  launch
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
  sleep 60  # grace: let a dying process flush / a finishing one write ckpt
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

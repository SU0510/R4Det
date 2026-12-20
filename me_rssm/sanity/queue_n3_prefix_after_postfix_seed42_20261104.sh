#!/usr/bin/env bash
# Wait for the running post-fix mainline seed-42 replicate to complete, then
# launch the matched pre-fix (e6e147a) mainline replicates for seeds 3407/42.
set -euo pipefail

REPO=${REPO:-/home/lurui/workspace/R4Det}
CURRENT_SUPERVISOR_PID_FILE=${CURRENT_SUPERVISOR_PID_FILE:-/data/lurui/work_dirs/n3_bptt0_seed42_workers4_20261104/supervisor.pid}
CURRENT_WD=${CURRENT_WD:-/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed42_20261103}
QUEUE_WD=${QUEUE_WD:-/home/lurui/work_dirs/queue_n3_prefix_after_postfix_seed42_20261104}
PREFIX_SNAP=${PREFIX_SNAP:-/home/lurui/source/r4det_e6e147a_20261104}
PREFIX_CFG=${PREFIX_CFG:-$REPO/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_prefix_workers4.py}
PREFIX_SUPERVISOR_WD=${PREFIX_SUPERVISOR_WD:-/home/lurui/work_dirs/n3_prefix_serial_seed3407_42_workers4_20261104}
PREFIX_RUN_ROOT=${PREFIX_RUN_ROOT:-/home/lurui/work_dirs}
PREFIX_RUN_TAG=${PREFIX_RUN_TAG:-prefix_matched24e}
PREFIX_RUN_DATE=${PREFIX_RUN_DATE:-20261104}

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
trap 'rc=$?; log "QUEUE_EXIT rc=$rc"; exit $rc' EXIT

[[ -s "$CURRENT_SUPERVISOR_PID_FILE" ]] || { log "ABORT missing supervisor pid file: $CURRENT_SUPERVISOR_PID_FILE"; exit 1; }
current_pid=$(cat "$CURRENT_SUPERVISOR_PID_FILE")
log "WAIT postfix_seed42_supervisor_pid=$current_pid work_dir=$CURRENT_WD"

while kill -0 "$current_pid" 2>/dev/null; do
  current_cmd=$(ps -p "$current_pid" -o args= 2>/dev/null || true)
  [[ "$current_cmd" == *run_n3_bptt0_seed3407_42_serial_24e_20261103.sh* ]] || break
  sleep 60
done

sleep 20
[[ -s "$CURRENT_WD/epoch_24.pth" ]] || { log "ABORT post-fix seed42 did not produce epoch_24.pth"; exit 64; }
[[ "$(readlink -f "$CURRENT_WD/latest.pth" 2>/dev/null || true)" == "$(readlink -f "$CURRENT_WD/epoch_24.pth")" ]] \
  || { log "ABORT post-fix seed42 latest.pth is not epoch_24.pth"; exit 64; }
log "POSTFIX_SEED42_COMPLETE starting_prefix_seeds=3407,42"

export REPO SNAP="$PREFIX_SNAP" CFG="$PREFIX_CFG"
export SUPERVISOR_WD="$PREFIX_SUPERVISOR_WD"
export WD_ROOT="$PREFIX_RUN_ROOT" RUN_TAG="$PREFIX_RUN_TAG" RUN_DATE="$PREFIX_RUN_DATE"
export SOURCE_COMMIT=e6e147a55f49ce53802b8612086c751dea07a0ba
export SOURCE_TREE=84cd89b01101c1db626c6ace4a7f7214818b6618
export SEED_LIST="3407 42" PORT_LIST="27441 27442"

mkdir -p "$PREFIX_SUPERVISOR_WD"
log "LAUNCH prefix_snap=$PREFIX_SNAP config=$PREFIX_CFG supervisor_wd=$PREFIX_SUPERVISOR_WD"
exec bash "$REPO/me_rssm/sanity/run_n3_bptt0_seed3407_42_serial_24e_20261103.sh" >> "$QUEUE_WD/prefix_bootstrap.log" 2>&1

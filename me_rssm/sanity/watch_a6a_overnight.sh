#!/usr/bin/env bash
# Overnight A6a monitor, driven by system cron so it does not depend on the
# desktop app being awake. One snapshot line per invocation; the raw numbers and
# the frozen-criterion verdict live in the ledger next to the run.
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
cd "$(dirname "$0")/../.." || exit 0

LEDGER=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026/overnight_monitor_20261026.md
# Once the run is settled there is nothing left to watch.
if [[ -f $LEDGER ]] && grep -q '^- FINAL ' "$LEDGER"; then
    exit 0
fi
exec python me_rssm/sanity/a6a_clsw_verdict.py --append-ledger --record-docs

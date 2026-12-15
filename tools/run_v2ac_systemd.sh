#!/usr/bin/env bash
# Non-distributed resume-aware launcher for the v2ac arm (protocol aligned
# with the v1 baseline: receipt argv has no --launcher pytorch and the v1
# log records "Distributed training: False").  The v1-inherited future-write
# structure (reentrant _FutureStateCheckpoint.backward + current-frame graph
# touching the same fusion params) is incompatible with the DDP reducer
# ("marked ready twice", index 649 = temporal_fusion.posterior_logstd.weight;
# the v1 config crashes identically under DDP) -- see
# docs/v2ac_prereg_20261203.md section 0.2.  Do NOT add --launcher pytorch.
#
# Usage: run_v2ac_systemd.sh CONFIG WORK_DIR
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 CONFIG WORK_DIR" >&2
    exit 2
fi
config=$1
work_dir=$2
repo=$(cd "$(dirname "$0")/.." && pwd)
py=/home/lurui/envs/miniforge3/envs/r4det/bin/python
mkdir -p "$work_dir"
args=(--config "$config" --seed 0 --deterministic
      --detect-anomaly off --work-dir "$work_dir")
if [ -e "$work_dir/latest.pth" ]; then
    echo "run_v2ac_systemd: resuming from $work_dir/latest.pth"
    args+=(--resume-from "$work_dir/latest.pth")
else
    echo "run_v2ac_systemd: fresh start in $work_dir"
fi
exec "$py" "$repo/tools/train_vod_runtime.py" "${args[@]}"

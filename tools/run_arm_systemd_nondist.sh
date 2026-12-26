#!/usr/bin/env bash
# snapshot-authoritative module resolution (egg-link would otherwise
# resolve mmdet3d to the workspace; fixed 2026-12-15)
export PYTHONPATH=/data/lurui/source/r4det_fwfreeze_20261215
# Non-distributed single-process launcher for systemd user units.
# Protocol of the v1/n3/n3v3 future-write arms (prereg
# docs/n3v3_prereg_20261204.md section 2: non-distributed launch, sec 266
# DDP lesson). No torch.distributed.launch, no --launcher pytorch.
# Usage: run_arm_systemd_nondist.sh CONFIG WORK_DIR
# A failed unit is restarted by systemd; this script resumes from
# WORK_DIR/latest.pth when present so a restart never retrains from epoch 0.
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
    echo "run_arm_systemd_nondist: resuming from $work_dir/latest.pth"
    args+=(--resume-from "$work_dir/latest.pth")
else
    echo "run_arm_systemd_nondist: fresh start in $work_dir"
fi
exec "$py" "$repo/tools/train_vod_runtime.py" "${args[@]}"

#!/usr/bin/env bash
# Resume-aware single-arm launcher for systemd user units.
# Usage: run_arm_systemd.sh CONFIG WORK_DIR MASTER_PORT
# A failed unit is restarted by systemd; this script resumes from
# WORK_DIR/latest.pth when present so a restart never retrains from epoch 0.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 CONFIG WORK_DIR MASTER_PORT" >&2
    exit 2
fi
config=$1
work_dir=$2
master_port=$3
repo=$(cd "$(dirname "$0")/.." && pwd)
py=/home/lurui/envs/miniforge3/envs/r4det/bin/python
mkdir -p "$work_dir"
args=(--config "$config" --seed 0 --launcher pytorch --deterministic
      --detect-anomaly off --work-dir "$work_dir")
if [ -e "$work_dir/latest.pth" ]; then
    echo "run_arm_systemd: resuming from $work_dir/latest.pth"
    args+=(--resume-from "$work_dir/latest.pth")
else
    echo "run_arm_systemd: fresh start in $work_dir"
fi
exec "$py" -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
    --nproc_per_node=1 --master_port="$master_port" \
    "$repo/tools/train_vod_runtime.py" "${args[@]}"

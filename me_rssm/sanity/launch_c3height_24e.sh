#!/usr/bin/env bash
# Launch the C3 formal 24e run (prereg: docs/c3_height_binning_prereg_20261026.md).
#
# Only GPUs 5/6/7 (enforced by tools/dist_train_runtime.sh).  Refuses to start if
# the run is already alive, if the GPUs are occupied, or if the work dir already
# holds checkpoints but no --resume-from was given (prevents an accidental
# restart from scratch mid-arm).
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH

ROOT=/home/lurui/workspace/R4Det
WD=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_c3height24e_seed0_20261026
CFG=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_c3height_20261026.py
TAG=$(basename "$WD")
# Match the config name, not the work dir: the watchdog's own command line
# carries the work-dir path in its log redirect.
PROC=c3height_20261026.py

cd "$ROOT" || exit 2
mkdir -p "$WD"

resume_from=""
for arg in "$@"; do
    case $arg in
        --resume-from=*) resume_from=${arg#--resume-from=} ;;
    esac
done

if pgrep -af "$PROC" | grep -v -e c3height_watch.py -e watch_c3_run.sh -e pgrep \
        | grep -q .; then
    echo "refuse: $TAG already running" >&2
    exit 3
fi

if [[ -z $resume_from ]] && compgen -G "$WD/epoch_*.pth" > /dev/null; then
    echo "refuse: $WD already has checkpoints; pass --resume-from" >&2
    exit 3
fi

busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
       | awk -F', ' '$1>=5 && $1<=7 && $2+0 > 2000 {print $1}')
if [[ -n $busy ]]; then
    echo "refuse: GPUs $busy still hold >2 GB" >&2
    exit 4
fi

if [[ -n $resume_from && ! -e $resume_from ]]; then
    echo "refuse: resume checkpoint $resume_from missing" >&2
    exit 5
fi

echo "launch: $TAG resume_from=${resume_from:-none} at $(date -u +%FT%TZ)"
:
> "$WD/LAUNCHED"
exec tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off --deterministic \
    --work-dir "$WD" ${resume_from:+--resume-from "$resume_from"}

#!/usr/bin/env bash
# Start the pre-registered OCGR v1 24e run after the GPU567 preflight.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

CFG=${CFG:-configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_ocgr.py}
WD=${WD:-/data/lurui/work_dirs/ocgr_v1_dense_seed0}
PORT=${PORT:-26501}

if find "$WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  echo "ABORT: work dir is not clean: $WD" >&2
  exit 1
fi
mkdir -p "$WD"

CFG="$CFG" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
assert cfg.runner.max_epochs == 24, cfg.runner.max_epochs
assert cfg.checkpoint_config.interval == 2, cfg.checkpoint_config.interval
assert cfg.model.pts_bbox_head.ocgr_refine is True
assert tuple(cfg.model.pts_bbox_head.ocgr_dims) == (2, 3, 4, 5, 6)
assert cfg.load_from and str(cfg.load_from).endswith('checkpoints/pretrained_tj4d.pth')
assert cfg.get('resume_from') is None
print('OCGR contract PASS: 24e, pretrained, interval=2, geometry dims 2..6')
PY

git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  mmdet3d/models/dense_heads/anchor3d_head.py "$CFG" > "$WD/runtime_source.sha256"

SEED=${SEED:-0} PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
PID=$!
echo "$PID" > "$WD/launcher.pid"
echo "STARTED OCGR v1: pid=$PID config=$CFG work_dir=$WD cuda=$CUDA_VISIBLE_DEVICES"

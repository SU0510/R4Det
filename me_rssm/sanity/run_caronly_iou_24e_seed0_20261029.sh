#!/usr/bin/env bash
# Geometry arm A11: Car-only additive rotated-3D IoU loss.
# Prereg: docs/nearmiss_geometry_arm11_caronly_prereg_20261029.md
set -euo pipefail

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_caronly_4aadf64_20261029
CFG_REL=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_iou3d_caronly_20261029.py
WD=${WD:-/data/lurui/work_dirs/iou3d_caronly_seed0_20261029}
TAG=${TAG:-iou3d_caronly_seed0}
SEED=${SEED:-0}
PORT=${PORT:-27414}
CFG=$SNAP/$CFG_REL
EXPECTED_COMMIT=4aadf64fa80cd5629256492c3a9c4402c71248ed
EXPECTED_CFG_SHA=e65b70ec083291bec3d79056ca85291b1be31fc629fd638be6167865a43b387a

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

mkdir -p "$WD"
LOG="$WD/controller.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

RESUME_ARGS=()
if [[ ${1:-} == --resume-from ]]; then
  [[ -s ${2:-} ]] || { log "ABORT resume checkpoint missing: ${2:-}"; exit 1; }
  RESUME_ARGS=(--resume-from "$2")
fi

[[ -f "$CFG" ]] || { log "ABORT config missing: $CFG"; exit 1; }
[[ "$(git -C "$SNAP" rev-parse HEAD 2>/dev/null || true)" == "$EXPECTED_COMMIT" ]] \
  || { log "ABORT source snapshot commit mismatch"; exit 1; }
[[ "$(sha256sum "$CFG" | cut -d' ' -f1)" == "$EXPECTED_CFG_SHA" ]] \
  || { log "ABORT config hash mismatch"; exit 1; }

if (( ${#RESUME_ARGS[@]} == 0 )); then
  if find "$WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
    log "ABORT work dir not clean: $WD"
    exit 1
  fi
fi

cd "$SNAP"
CFG="$CFG" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
assert cfg.model.RCFusion.type == 'ConcatConvFusion', cfg.model.RCFusion.type
assert cfg.model.img_rpn_head is None and cfg.model.img_roi_head is None
assert int(cfg.model.rssm_bptt_steps) == 0, cfg.model.rssm_bptt_steps
assert int(cfg.model.seq_len) == 3, cfg.model.seq_len
assert int(cfg.data.train.dataset.seq_len) == 3
assert int(cfg.data.val.seq_len) == 3
assert int(cfg.data.test.seq_len) == 3
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.data.val.samples_per_gpu == 4, cfg.data.val.samples_per_gpu
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.checkpoint_config.interval == 2, cfg.checkpoint_config.interval
assert str(cfg.load_from).endswith('checkpoints/pretrained_tj4d.pth')
assert cfg.runner.max_epochs == 24
loss = cfg.model.pts_bbox_head.loss_bbox3d
assert loss.type == 'RotatedIoU3DLossLidar', loss.type
assert float(loss.loss_weight) == 1.0
assert [float(x) for x in loss.class_weights] == [0.0, 0.0, 1.0, 0.0]
assert not bool(getattr(cfg.model, 'quality_head_only', False))
assert not bool(getattr(cfg.model, 'dense_head_only', False))
print('contract PASS: Car-only rotated IoU, N3/BPTT0, bs2+GA2, 24e, weights [0,0,1,0]')
PY

grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log 'ABORT runtime entrypoint lacks legacy flag fix'; exit 1; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log 'ABORT numba-jit evaluator missing'; exit 1; }

for _ in $(seq 1 300); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

printf '%s\n' "$EXPECTED_COMMIT" > "$WD/source_commit.txt"
printf '%s\n' "$(git rev-parse HEAD^{tree})" > "$WD/source_tree.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" > "$WD/runtime_source.sha256"
cp "$CFG" "$WD/$(basename "$CFG")"
: > "$WD/LAUNCHED"
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=off,jit-eval) source=$EXPECTED_COMMIT config=$CFG_REL seed=$SEED work_dir=$WD resume=${RESUME_ARGS[*]:-none}"

set +e
SEED="$SEED" PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" "${RESUME_ARGS[@]}" \
  < /dev/null > "${RESUME_LOG:-$WD/train.log}" 2>&1
rc=$?
set -e
log "END tag=$TAG exit_code=$rc epoch24_present=$([ -s "$WD/epoch_24.pth" ] && echo yes || echo no)"
exit "$rc"

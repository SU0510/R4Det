#!/usr/bin/env bash
# Full-detector Q integration, matched 24e, seed0, GPU 5/6/7.
# Prereg: docs/q_integration_matched24e_prereg_20261028.md
set -euo pipefail

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_q24e_guard_20261029
CFG_REL=configs/r4det/TJ4D-R4Det_q_integration_matched24e_n3_bptt0_seed0_20261028.py
WD=${WD:-/data/lurui/work_dirs/q_integration_matched24e_n3_bptt0_seed0_20261029_r2}
TAG=${TAG:-q_integration_matched24e_seed0}
SEED=${SEED:-0}
PORT=${PORT:-27413}
CFG=$SNAP/$CFG_REL
EXPECTED_COMMIT=78b678dfa5815b403ba8ccb57b236928f1c7af60
EXPECTED_TREE=$(git -C "$SNAP" rev-parse "$EXPECTED_COMMIT^{tree}" 2>/dev/null || true)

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
[[ -n "$EXPECTED_TREE" ]] || { log "ABORT source tree unavailable"; exit 1; }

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
assert cfg.runner.type == 'EpochBasedRunner' and cfg.runner.max_epochs == 24
assert bool(getattr(cfg.model, 'quality_head_only', False)) is False
assert bool(getattr(cfg.model, 'dense_head_only', False)) is False
head = cfg.model.pts_bbox_head
assert bool(head.use_iou_branch) is True
assert head.iou_target_type == 'aligned_iou3d'
assert bool(head.iou_per_class) is True
assert int(head.iou_negative_samples) == 32
assert int(head.iou_geometry_samples) == 2048
assert bool(head.iou_score_fusion) is True
assert list(head.iou_score_classes) == [2, 3]
assert not bool(cfg.model.get('temporal_fusion', {}).get('use_doppler_action', False))
print('contract PASS: Q integrated full detector, N3/BPTT0, bs2+GA2, 24e, Q classes [2,3]')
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
printf '%s\n' "$EXPECTED_TREE" > "$WD/source_tree.txt"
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

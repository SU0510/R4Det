#!/usr/bin/env bash
# Doppler-action 6-epoch observation gate on the matched N3/BPTT0 baseline.
# Keep the inherited 24e cosine schedule; stop after ep6.
set -euo pipefail

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_doppler_cbf212e_20261030
CFG_REL=configs/r4det/TJ4D-R4Det_motion_doppler_action_N3_bptt0_6e_gate_20261028.py
WD=${WD:-/data/lurui/work_dirs/motion_doppler_action_6e_gate_20261030}
TAG=${TAG:-motion_doppler_action_6e_gate_20261030}
SEED=${SEED:-0}
PORT=${PORT:-27416}
CFG=$SNAP/$CFG_REL
EXPECTED_COMMIT=cbf212ec86372a7c3b5adbd479215fdd413d50b2
EXPECTED_TREE=65a62ef50537a04e75f133d3209e1bc866443394
EXPECTED_CFG_SHA=d2ba751d67b46ba415b557fed981a010936e847eb2a80e6f8cc57a6cf067ab85
EXPECTED_CKPT_SHA=5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

mkdir -p "$WD"
printf '%s\n' $$ > "$WD/supervisor.pid"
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
[[ "$(git -C "$SNAP" rev-parse HEAD^{tree} 2>/dev/null || true)" == "$EXPECTED_TREE" ]] \
  || { log "ABORT source snapshot tree mismatch"; exit 1; }
[[ "$(sha256sum "$CFG" | cut -d' ' -f1)" == "$EXPECTED_CFG_SHA" ]] \
  || { log "ABORT config hash mismatch"; exit 1; }
[[ "$(sha256sum "$SNAP/checkpoints/pretrained_tj4d.pth" | cut -d' ' -f1)" == "$EXPECTED_CKPT_SHA" ]] \
  || { log "ABORT source checkpoint hash mismatch"; exit 1; }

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
assert cfg.runner.max_epochs == 24, cfg.runner.max_epochs
assert cfg.checkpoint_config.interval == 1, cfg.checkpoint_config.interval
assert str(cfg.load_from).endswith('checkpoints/pretrained_tj4d.pth')
assert cfg.model.pts_voxel_encoder.type == 'RadarPillarFeatureNetMotion'
assert cfg.model.pts_middle_encoder.type == 'PointPillarsScatterMotion'
fusion = cfg.model.temporal_fusion
assert fusion.type == 'MotionAlignedRSSMFusion', fusion.type
assert bool(fusion.use_doppler_action)
assert int(fusion.action_dim) == 2
assert int(fusion.doppler_channels) == 7
print('contract PASS: Doppler action gate, N3/BPTT0, 24e cosine, ckpt1, 7->2 action')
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
  tools/eval_tools/TJ4D-eval.py me_rssm/radar_motion_chain.py \
  mmdet3d/models/fusion_layers/rssm_fusion.py "$CFG" > "$WD/runtime_source.sha256"
cp "$CFG" "$WD/$(basename "$CFG")"
: > "$WD/LAUNCHED"
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=off,jit-eval) source=$EXPECTED_COMMIT config=$CFG_REL seed=$SEED work_dir=$WD resume=${RESUME_ARGS[*]:-none}"

set +e
SEED="$SEED" PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" "${RESUME_ARGS[@]}" \
  < /dev/null > "${RESUME_LOG:-$WD/train.log}" 2>&1
rc=$?
set -e
log "END tag=$TAG exit_code=$rc epoch6_present=$([ -s "$WD/epoch_6.pth" ] && echo yes || echo no) epoch24_present=$([ -s "$WD/epoch_24.pth" ] && echo yes || echo no)"
exit "$rc"

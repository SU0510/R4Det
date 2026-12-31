#!/usr/bin/env bash
# Geometry arm A8: z/height-targeted encoded-box SmoothL1 weights.
# Prereg: docs/geometry_arm_a8_code_weight_z_h_prereg_20261101.md
set -euo pipefail

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_a8_e3263f3_20261101
CFG_REL=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_code_weight_z_h_20261101.py
WD=${WD:-/data/lurui/work_dirs/a8_code_weight_z_h_seed0_20261101}
TAG=${TAG:-a8_code_weight_z_h_seed0}
SEED=${SEED:-0}
PORT=${PORT:-27416}
CFG=$SNAP/$CFG_REL
EXPECTED_COMMIT=e3263f3
EXPECTED_TREE=094e34bab3df5d9cf733ad4074b9fc82bb176ded
EXPECTED_CFG_SHA=ffccedce04b2211843d9340b7499585efa8fb0e8ebe1472ea9595dff4dca2641

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

mkdir -p "$WD"
LOG="$WD/controller.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

[[ -f "$CFG" ]] || { log "ABORT config missing: $CFG"; exit 1; }
[[ -d "$SNAP/data/TJ4D" ]] || { log "ABORT data symlink target missing"; exit 1; }
[[ -d "$SNAP/checkpoints" ]] || { log "ABORT checkpoints symlink target missing"; exit 1; }
[[ "$(git -C "$SNAP" rev-parse HEAD 2>/dev/null || true)" == "$(git -C "$ROOT" rev-parse "$EXPECTED_COMMIT")" ]] \
  || { log "ABORT source snapshot commit mismatch"; exit 1; }
[[ "$(git -C "$SNAP" rev-parse HEAD^{tree} 2>/dev/null || true)" == "$EXPECTED_TREE" ]] \
  || { log "ABORT source snapshot tree mismatch"; exit 1; }
[[ "$(sha256sum "$CFG" | cut -d' ' -f1)" == "$EXPECTED_CFG_SHA" ]] \
  || { log "ABORT config hash mismatch"; exit 1; }

if find "$WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $WD"
  exit 1
fi

cd "$SNAP"
CFG="$CFG" python - <<'PY'
import os
from mmcv import Config

base_path = os.path.join(
    os.path.dirname(os.environ['CFG']),
    'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py')
base = Config.fromfile(base_path)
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
assert not bool(getattr(cfg.model, 'quality_head_only', False))
assert not bool(getattr(cfg.model, 'dense_head_only', False))
assert not bool(cfg.model.get('temporal_fusion', {}).get('use_doppler_action', False))

from mmdet3d.core.bbox.coders.delta_xyzwhlr_bbox_coder import (
    DeltaXYZWLHRBBoxCoder,
)
expected = [2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0]
assert DeltaXYZWLHRBBoxCoder().code_size == 7
assert [float(x) for x in cfg.model.train_cfg.pts.code_weight] == expected
assert [float(x) for x in cfg.get('code_weights')] == [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# The only resolved-config leaf change must be the active code_weight vector.
def flatten(x, prefix=''):
    out = {}
    if hasattr(x, 'items'):
        for k, v in x.items():
            if str(k).startswith('_'):
                continue
            out.update(flatten(v, f'{prefix}.{k}' if prefix else str(k)))
    elif isinstance(x, (list, tuple)):
        out[prefix] = tuple(x)
    else:
        out[prefix] = x
    return out

b = flatten(base._cfg_dict)
c = flatten(cfg._cfg_dict)
diff = [(k, b.get(k, '<MISSING>'), c.get(k, '<MISSING>'))
        for k in sorted(set(b) | set(c))
        if b.get(k, '<MISSING>') != c.get(k, '<MISSING>')]
assert len(diff) == 1, diff
assert diff[0][0] == 'model.train_cfg.pts.code_weight', diff
assert tuple(diff[0][2]) == tuple(expected), diff
print('contract PASS: A8 z/h code_weight only, N3/BPTT0, bs2+GA2, 24e')
PY

grep -q "self.train_cfg.get('code_weight', None)" mmdet3d/models/dense_heads/anchor3d_head.py \
  || { log 'ABORT active code_weight loss path missing'; exit 1; }
grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log 'ABORT runtime entrypoint lacks legacy flag fix'; exit 1; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log 'ABORT numba-jit evaluator missing'; exit 1; }

if [[ ${CONTRACT_ONLY:-0} == 1 ]]; then
  echo 'A8 contract-only check PASS'
  exit 0
fi

for _ in $(seq 1 300); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

printf '%s\n' "$(git rev-parse HEAD)" > "$WD/source_commit.txt"
printf '%s\n' "$EXPECTED_TREE" > "$WD/source_tree.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" > "$WD/runtime_source.sha256"
cp "$CFG" "$WD/$(basename "$CFG")"
: > "$WD/LAUNCHED"
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=off,jit-eval) source=$(git rev-parse HEAD) config=$CFG_REL seed=$SEED work_dir=$WD"

set +e
SEED="$SEED" PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1
rc=$?
set -e
log "END tag=$TAG exit_code=$rc epoch24_present=$([ -s "$WD/epoch_24.pth" ] && echo yes || echo no)"
exit "$rc"

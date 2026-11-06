#!/usr/bin/env bash
# Queue BalancedPredictiveRSSMFusion v1 + LACA after the mask-v2
# official-parity control finishes. The queue merges official LACA weights into
# the control's epoch_18.pth, then starts a new 18e run with a fresh optimizer.
set -euo pipefail

REPO=/home/lurui/source/r4det_officialized_bundle_20261104
CURRENT_PID=${CURRENT_PID:-3481514}
SOURCE_WD=${SOURCE_WD:-/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105}
SOURCE_CKPT=${SOURCE_CKPT:-$SOURCE_WD/epoch_18.pth}
SOURCE_LOG=${SOURCE_LOG:-$SOURCE_WD/train.log}
CFG=${CFG:-$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_laca.py}
RUN_WD=${RUN_WD:-/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_laca_from_maskv2_ep18_seed0_20261105}
QUEUE_WD=${QUEUE_WD:-/data/lurui/work_dirs/queue_balancev1_after_official_parity_20261105}
PRETRAIN_CKPT=${PRETRAIN_CKPT:-$REPO/checkpoints/pretrained_tj4d.pth}
MERGED_CKPT=${MERGED_CKPT:-$QUEUE_WD/init_balancev1_laca_from_source18.pth}
GPU_IDLE_WAIT_TRIES=${GPU_IDLE_WAIT_TRIES:-900}
PORT=${PORT:-27465}

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
trap 'rc=$?; log "QUEUE_EXIT rc=$rc"; exit $rc' EXIT

[[ -s "$CFG" ]] || { log "ABORT missing config: $CFG"; exit 1; }
[[ -s "$SOURCE_LOG" ]] || { log "ABORT missing source log: $SOURCE_LOG"; exit 1; }

log "WAIT source_pid=$CURRENT_PID source_wd=$SOURCE_WD"
while kill -0 "$CURRENT_PID" 2>/dev/null; do
  sleep 60
done
sleep 30

[[ -s "$SOURCE_CKPT" ]] || { log "ABORT source run did not produce epoch_18.pth"; exit 64; }
if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$SOURCE_LOG"; then
  log "ABORT source log contains a fatal signature"
  exit 64
fi
log "SOURCE_COMPLETE checkpoint=$SOURCE_CKPT bytes=$(stat -c %s "$SOURCE_CKPT")"

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
cd "$REPO"

SOURCE_CKPT="$SOURCE_CKPT" PRETRAIN_CKPT="$PRETRAIN_CKPT" MERGED_CKPT="$MERGED_CKPT" python - <<'PYMERGE'
import os
import torch

source_path = os.environ['SOURCE_CKPT']
pretrain_path = os.environ['PRETRAIN_CKPT']
out_path = os.environ['MERGED_CKPT']
source = torch.load(source_path, map_location='cpu')
pretrain = torch.load(pretrain_path, map_location='cpu')
source_state = source['state_dict']
pretrain_state = pretrain['state_dict']
prefixes = ('backward_projection.', 'proposal_layer_latter.')
added = {k: v for k, v in pretrain_state.items() if k.startswith(prefixes)}
added.pop('proposal_layer_latter.ce_loss.pos_weight', None)
assert added, 'official checkpoint has no LACA weights'
assert any(k.startswith('backward_projection.') for k in added)
assert any(k.startswith('proposal_layer_latter.') for k in added)
source_state.update(added)
torch.save(dict(meta=source.get('meta', {}), state_dict=source_state), out_path)
print(f'LACA MERGE PASS keys={len(added)} out={out_path}')
PYMERGE

CFG="$CFG" MERGED_CKPT="$MERGED_CKPT" python - <<'PYCONTRACT'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
m = cfg.model
tf = m.temporal_fusion
assert cfg.load_from == os.environ['MERGED_CKPT'], cfg.load_from
assert tf.type == 'BalancedPredictiveRSSMFusion', tf.type
assert int(tf.latent_dim) == 256 and int(tf.hidden_dim) == 128
assert float(tf.beta_dyn) == 1.0 and float(tf.beta_rep) == 0.1
assert float(tf.free_nats_per_cell) == 1.0
assert float(tf.pred_weight) == 1.0
assert int(m.seq_len) == 3 and int(m.rssm_bptt_steps) == 0
assert m.use_backward_projection is True and m.use_igdr is False
assert m.get('backward_projection') is not None
assert m.backward_projection.with_cp is False
assert m.backward_projection.freeze_cross is True
assert m.backward_projection.freeze_self is True
assert m.get('proposal_layer') is not None
for key in ('use_depth_supervision', 'use_props_supervision', 'use_msk2d_supervision'):
    assert getattr(m, key) is True, key
assert m.depth_net.use_radar_depth is True and m.use_sa_radarnet is True
assert m.img_roi_head.mask_head is not None
assert 'LoadVLSAMAnnotations' in [x['type'] for x in cfg.data.train.dataset.pipeline]
assert int(cfg.data.samples_per_gpu) == 2
assert int(cfg.data.workers_per_gpu) == 2
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert int(cfg.optimizer_config.cumulative_iters) == 2
assert cfg.optimizer.type == 'AdamW' and float(cfg.optimizer.lr) == 2e-4
assert cfg.lr_config.policy == 'CosineAnnealing' and cfg.lr_config.warmup is None
assert int(cfg.runner.max_epochs) == 18
assert int(cfg.checkpoint_config.interval) == 2
assert len(cfg.custom_hooks) == 1 and cfg.custom_hooks[0].type == 'KLScaleSchedulerHook'
assert int(cfg.custom_hooks[0].end_epoch) == 8
assert float(cfg.custom_hooks[0].end_value) == 1.0
compile(cfg.pretty_text, '<balancev1-laca-18e-pretty-text>', 'exec')
print('CONTRACT PASS: current parity recipe + balancev1 + LACA; N3/BPTT0; 18e; mask stack retained')
PYCONTRACT

for _ in $(seq 1 "$GPU_IDLE_WAIT_TRIES"); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done
MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)"
MEMORY="$MEMORY" python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' \
  || { log "ABORT GPU 5/6/7 not idle: $MEMORY MiB"; exit 65; }
log "GPU_IDLE memory=$MEMORY"

printf '%s\n' "$(git rev-parse HEAD)" > "$QUEUE_WD/source_commit.txt"
printf '%s\n' "$(git rev-parse HEAD^{tree})" > "$QUEUE_WD/source_tree.txt"
sha256sum "$CFG" > "$QUEUE_WD/launch_config.sha256"

smoke_log="$QUEUE_WD/smoke.log"
if [[ ! -s "$QUEUE_WD/smoke.pass" ]]; then
  log "SMOKE start gpu=5 checkpoint=$MERGED_CKPT"
  CUDA_VISIBLE_DEVICES=5 SMOKE_CHECKPOINT="$MERGED_CKPT" \
    python me_rssm/sanity/smoke_fgfull_gpu.py 2 "$CFG" \
    > "$smoke_log" 2>&1 || { log "ABORT smoke failed; see $smoke_log"; exit 66; }
  grep -q '==== SMOKE: ALL OK ====' "$smoke_log" \
    || { log "ABORT smoke missing ALL OK"; exit 66; }
  grep -Fq "SMOKE CHECKPOINT: $MERGED_CKPT" "$smoke_log" \
    || { log "ABORT smoke did not load the merged checkpoint"; exit 66; }
  date -u +%FT%TZ > "$QUEUE_WD/smoke.pass"
  log "SMOKE PASS"
fi

if [[ -s "$RUN_WD/epoch_18.pth" ]]; then
  log "SKIP completed epoch18 already present: $RUN_WD"
  exit 0
fi
if [[ -d "$RUN_WD" ]] && find "$RUN_WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir is not clean: $RUN_WD"
  exit 67
fi
mkdir -p "$RUN_WD"
cp "$CFG" "$RUN_WD/launch_config.py"
printf '%s\n' "$(git rev-parse HEAD)" > "$RUN_WD/source_commit.txt"
printf '%s\n' "$(git rev-parse HEAD^{tree})" > "$RUN_WD/source_tree.txt"
printf '%s\n' "$MERGED_CKPT" > "$RUN_WD/init_checkpoint.txt"
printf '%s\n' "$SOURCE_CKPT" > "$RUN_WD/source_control_checkpoint.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" "$MERGED_CKPT" > "$RUN_WD/runtime_source.sha256"

SEED=0 PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --seed 0 --work-dir "$RUN_WD" \
  < /dev/null > "$RUN_WD/train.log" 2>&1 &
child=$!
echo "$child" > "$RUN_WD/launcher.pid"
echo "$child" > "$QUEUE_WD/current_launcher.pid"
log "START seed=0 gpu=5,6,7 config=$(basename "$CFG") init=$MERGED_CKPT work_dir=$RUN_WD pgid=$child port=$PORT"

reason=""
while kill -0 "$child" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$RUN_WD/train.log"; then
    reason=exception
    break
  fi
  sleep 30
done

if [[ -n "$reason" ]]; then
  log "STOP reason=$reason own_process_group_only=true"
  kill -TERM -- "-$child" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$child" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$child" 2>/dev/null || true
fi

rc=0
wait "$child" 2>/dev/null || rc=$?
[[ -z "$reason" ]] || rc=1
if [[ $rc -eq 0 && -s "$RUN_WD/epoch_18.pth" ]]; then
  log "END reason=completed rc=0 epoch18_present=yes"
else
  log "END reason=failed rc=$rc epoch18_present=$([[ -s "$RUN_WD/epoch_18.pth" ]] && echo yes || echo no)"
  exit 68
fi

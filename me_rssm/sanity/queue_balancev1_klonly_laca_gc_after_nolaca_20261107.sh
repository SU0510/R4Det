#!/usr/bin/env bash
# Queue full-trainable LACA + KL-only Balance-v1 + activation checkpointing
# from the completed no-LACA 18e control. The source checkpoint supplies every
# shared weight; the official pretrained checkpoint supplies backward_projection
# and latter FRPN. Predictor parameters are intentionally absent.
set -euo pipefail

REPO=/home/lurui/source/r4det_officialized_bundle_20261104
CURRENT_PID=${CURRENT_PID:-}
SOURCE_WD=${SOURCE_WD:-/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106}
SOURCE_CKPT=${SOURCE_CKPT:-$SOURCE_WD/epoch_18.pth}
SOURCE_LOG=${SOURCE_LOG:-$SOURCE_WD/train.log}
PRETRAIN_CKPT=${PRETRAIN_CKPT:-$REPO/checkpoints/pretrained_tj4d.pth}
CFG=${CFG:-$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc.py}
SMOKE_CFG=${SMOKE_CFG:-$REPO/me_rssm/sanity/TJ4D-R4Det_balancev1_klonly_laca_gc_ddp_smoke_2iter.py}
RUN_WD=${RUN_WD:-/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_from_nolaca_ep18_seed0_20261107}
QUEUE_WD=${QUEUE_WD:-/data/lurui/work_dirs/queue_balancev1_klonly_laca_gc_after_nolaca_20261107}
MERGED_CKPT=${MERGED_CKPT:-$QUEUE_WD/init_balancev1_klonly_laca_gc_from_nolaca_ep18.pth}
GPU_IDLE_WAIT_TRIES=${GPU_IDLE_WAIT_TRIES:-900}
PORT=${PORT:-27468}
SMOKE_PORT=${SMOKE_PORT:-27469}

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
trap 'rc=$?; log "QUEUE_EXIT rc=$rc"; exit $rc' EXIT

[[ -s "$CFG" ]] || { log "ABORT missing config: $CFG"; exit 1; }
[[ -s "$SMOKE_CFG" ]] || { log "ABORT missing smoke config: $SMOKE_CFG"; exit 1; }
[[ -s "$PRETRAIN_CKPT" ]] || { log "ABORT missing pretrained checkpoint: $PRETRAIN_CKPT"; exit 64; }

if [[ -n "$CURRENT_PID" ]]; then
  log "WAIT source_pid=$CURRENT_PID source_wd=$SOURCE_WD"
  while kill -0 "$CURRENT_PID" 2>/dev/null; do
    sleep 60
  done
  sleep 30
else
  log "SOURCE_PID none; using completed source checkpoint=$SOURCE_CKPT"
fi

[[ -s "$SOURCE_CKPT" ]] || { log "ABORT source epoch_18.pth missing"; exit 64; }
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
source = torch.load(os.environ['SOURCE_CKPT'], map_location='cpu')
pretrain = torch.load(os.environ['PRETRAIN_CKPT'], map_location='cpu')
state = source['state_dict']
prefixes = ('backward_projection.', 'proposal_layer_latter.')
added = {k: v for k, v in pretrain['state_dict'].items() if k.startswith(prefixes)}
added.pop('proposal_layer_latter.ce_loss.pos_weight', None)
assert added
assert any(k.startswith('backward_projection.') for k in added)
assert any(k.startswith('proposal_layer_latter.') for k in added)
state.update(added)
torch.save(dict(meta=source.get('meta', {}), state_dict=state), os.environ['MERGED_CKPT'])
print(f'LACA MERGE PASS keys={len(added)} out={os.environ["MERGED_CKPT"]}')
PYMERGE

CFG="$CFG" MERGED_CKPT="$MERGED_CKPT" python - <<'PYCONTRACT'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
m = cfg.model
tf = m.temporal_fusion
bp = m.backward_projection
assert cfg.load_from == os.environ['MERGED_CKPT'], cfg.load_from
assert m.use_backward_projection is True and m.use_igdr is False
assert bp.gradient_checkpointing is True
assert bp.with_cp is False
assert bp.freeze_cross is False and bp.freeze_self is False
assert tf.type == 'BalancedPredictiveRSSMFusion'
assert float(tf.beta_dyn) == 1.0 and float(tf.beta_rep) == 0.1
assert float(tf.free_nats_per_cell) == 1.0
assert tf.build_predictor is False and float(tf.pred_weight) == 0.0
assert int(m.seq_len) == 3 and int(m.rssm_bptt_steps) == 0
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
print('CONTRACT PASS: full-trainable LACA + gradient checkpointing + KL-only Balance-v1; 18e')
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
sha256sum "$CFG" "$SMOKE_CFG" > "$QUEUE_WD/launch_config.sha256"

smoke_log="$QUEUE_WD/smoke.log"
if [[ ! -s "$QUEUE_WD/smoke.pass" ]]; then
  log "SMOKE_DP start gpu=5 checkpoint=$MERGED_CKPT"
  CUDA_VISIBLE_DEVICES=5 SMOKE_CHECKPOINT="$MERGED_CKPT" \
    python me_rssm/sanity/smoke_fgfull_gpu.py 2 "$CFG" \
    > "$smoke_log" 2>&1 || { log "ABORT DP smoke failed; see $smoke_log"; exit 66; }
  grep -q '==== SMOKE: ALL OK ====' "$smoke_log" \
    || { log "ABORT DP smoke missing ALL OK"; exit 66; }
  date -u +%FT%TZ > "$QUEUE_WD/smoke.pass"
  log "SMOKE_DP PASS"
fi

ddp_smoke_log="$QUEUE_WD/smoke_ddp.log"
if [[ ! -s "$QUEUE_WD/smoke_ddp.pass" ]]; then
  smoke_wd="$QUEUE_WD/smoke_ddp_2iter_$(date -u +%Y%m%dT%H%M%SZ)"
  log "SMOKE_DDP start gpu=5,6,7 checkpoint=$MERGED_CKPT work_dir=$smoke_wd"
  if ! SEED=0 PORT="$SMOKE_PORT" bash tools/dist_train_runtime.sh "$SMOKE_CFG" 3 \
      --detect-anomaly off --deterministic --seed 0 --work-dir "$smoke_wd" \
      > "$ddp_smoke_log" 2>&1; then
    log "ABORT DDP smoke failed; see $ddp_smoke_log"
    exit 67
  fi
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$ddp_smoke_log"; then
    log "ABORT DDP smoke log contains a fatal signature"
    exit 67
  fi
  grep -q 'Iter \[2/2\]' "$ddp_smoke_log" \
    || { log "ABORT DDP smoke did not reach Iter [2/2]"; exit 67; }
  date -u +%FT%TZ > "$QUEUE_WD/smoke_ddp.pass"
  log "SMOKE_DDP PASS"
fi

if [[ -s "$RUN_WD/epoch_18.pth" ]]; then
  log "SKIP completed epoch18 already present: $RUN_WD"
  exit 0
fi
if [[ -d "$RUN_WD" ]] && find "$RUN_WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir is not clean: $RUN_WD"
  exit 68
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
  exit 69
fi

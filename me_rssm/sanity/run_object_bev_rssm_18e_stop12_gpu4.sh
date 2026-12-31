#!/usr/bin/env bash
# Audited ObjectBEV RSSM seed0 run: full 18e horizon, stop after ep12, GPU4.
set -euo pipefail

ROOT=/home/lurui/workspace/R4Det
cd "$ROOT"
source .envrc >/dev/null 2>&1

CFG="$ROOT/me_rssm/configs/TJ4D-R4Det_object_bev_rssm_18e_stop12.py"
WD=/data/lurui/work_dirs/object_bev_rssm_18e_stop12_gpu4_seed0_20261104
SEED=0
PORT=${PORT:-28641}

export CUDA_VISIBLE_DEVICES=4
export NUMBA_CUDA_FORCE_PTX_VERSION=82
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONFAULTHANDLER=1
export PYTHONWARNINGS=ignore
export NATTEN_LOG_LEVEL=critical
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

if [[ "$CUDA_VISIBLE_DEVICES" != "4" ]]; then
  echo "This launcher is restricted to the explicitly approved GPU4" >&2
  exit 2
fi
if [[ -d "$WD" ]] && find "$WD" -maxdepth 1 \( -name 'epoch_*.pth' -o -name '*.log.json' \) -print -quit | grep -q .; then
  echo "Refusing non-clean work dir: $WD" >&2
  exit 2
fi
if ! nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | awk '{exit !($1 < 1000)}'; then
  echo "GPU4 is not idle by the one-shot launch safety check" >&2
  exit 2
fi

git rev-parse HEAD > /tmp/object_bev_rssm_launch_commit.txt
mkdir -p "$WD"

CFG="$CFG" python - <<'PY'
import os
from mmcv import Config

cfg = Config.fromfile(os.environ['CFG'])
assert cfg.runner == dict(type='EpochBasedRunner', max_epochs=18), cfg.runner
assert cfg.lr_config.policy == 'CosineAnnealing'
assert cfg.lr_config.warmup is None
assert float(cfg.lr_config.min_lr_ratio) == 1e-5
assert cfg.optimizer.type == 'AdamW'
assert float(cfg.optimizer.lr) == 1.5e-4
assert cfg.optimizer.betas == (0.95, 0.99)
assert float(cfg.optimizer.weight_decay) == 0.01
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert int(cfg.optimizer_config.cumulative_iters) == 2
assert float(cfg.optimizer_config.grad_clip.max_norm) == 35.0
assert cfg.get('fp16') is None
assert cfg.checkpoint_config.interval == 2
assert cfg.evaluation.interval == 1
assert cfg.data.samples_per_gpu == 2
assert cfg.data.val.samples_per_gpu == 4
assert cfg.data.workers_per_gpu == 4
assert cfg.seed == 0
assert cfg.load_from is None and cfg.resume_from is None
assert cfg.model.type == 'ObjectBEVR4Det'
assert cfg.model.temporal_fusion is None
assert cfg.model.freeze_images is False
assert cfg.model.freeze_depths is False
assert cfg.model.freeze_radars is False
assert cfg.model.use_history is True
assert cfg.model.object_bev_bank.state_mode == 'rssm'
assert float(cfg.model.object_bev_bank.kl_weight) == 0.001
assert int(cfg.model.seq_len) == 3
assert int(cfg.data.train.dataset.seq_len) == 3
assert int(cfg.data.val.seq_len) == 3
assert [h.type for h in cfg.custom_hooks] == [
    'ObjectBEVKLWeightHook', 'StopAfterEpochHook']
assert cfg.custom_hooks[0].start_epoch == 0
assert cfg.custom_hooks[0].end_epoch == 1
assert float(cfg.custom_hooks[0].start_value) == 0.001
assert float(cfg.custom_hooks[0].end_value) == 0.001
assert cfg.custom_hooks[1].stop_epoch == 12
assert cfg.custom_hooks[1].priority == 'HIGH'
pre = cfg.model.frontend_checkpoint
assert os.path.isfile(pre), pre
assert pre.endswith('epoch_24.pth')
print('contract PASS: full-18e, stop-after-12, B2+GA2, full-val, GPU4, seed0')
PY

sha256sum "$CFG" "$ROOT/me_rssm/object_bev/short_run_hooks.py" \
  "$ROOT/tools/train_vod_runtime.py" "$ROOT/tools/train_vod.py" \
  "$ROOT/tools/eval_tools/TJ4D-eval.py" > "$WD/runtime_source.sha256"
cp /tmp/object_bev_rssm_launch_commit.txt "$WD/source_commit.txt"

echo "$(date -u +%FT%TZ) START cfg=$CFG seed=$SEED work_dir=$WD gpu=4" \
  >> "$WD/controller.log"
setsid python -m torch.distributed.launch \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=1 --master_port="$PORT" \
  "$ROOT/tools/train_vod_runtime.py" \
  --config "$CFG" --detect-anomaly off --seed "$SEED" \
  --launcher pytorch --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
echo "$CHILD" > "$WD/launcher.pid"
echo "$(date -u +%FT%TZ) LAUNCHED pid=$CHILD port=$PORT" \
  >> "$WD/controller.log"
echo "launched pid=$CHILD work_dir=$WD"

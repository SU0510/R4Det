#!/usr/bin/env bash
# noIGDR baseline: N=3 + BPTT1, GPU 5/6/7, 24 epochs.
#
# Speed settings retained from the audited runtime protocol:
#   * fixed tools/train_vod_runtime.py entrypoint with anomaly detection OFF;
#   * numba-jit TJ4D evaluator (code-level, inherited by every val);
#   * val batch size 4 and checkpoint interval 2, inherited from the baseline;
#   * DDP on exactly GPU 5/6/7.
# Deterministic execution stays ON so this run remains comparable to the
# existing seeded baselines.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

CFG=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py
WD=${WD:-/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_2x4_24e_seed0}
TAG=${TAG:-noigdr_n3_bptt1_24e_seed0}
SEED=${SEED:-0}
PORT=${PORT:-26732}
LOG="$WD/controller.log"

mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

if find "$WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $WD"; exit 1
fi

CFG="$CFG" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
assert cfg.model.RCFusion.type == 'ConcatConvFusion', cfg.model.RCFusion.type
assert cfg.model.img_rpn_head is None and cfg.model.img_roi_head is None
assert 'rssm_bptt_steps' in cfg.model, 'BPTT must be explicit'
assert int(cfg.model.rssm_bptt_steps) == 1, cfg.model.rssm_bptt_steps
assert int(cfg.model.seq_len) == 3, cfg.model.seq_len
assert int(cfg.data.train.dataset.seq_len) == 3
assert int(cfg.data.val.seq_len) == 3
assert int(cfg.data.test.seq_len) == 3
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.data.val.samples_per_gpu == 4, cfg.data.val.samples_per_gpu
assert cfg.checkpoint_config.interval == 2, cfg.checkpoint_config.interval
assert str(cfg.load_from).endswith('checkpoints/pretrained_tj4d.pth')
assert cfg.get('resume_from') is None
assert cfg.runner.max_epochs == 24
print('contract PASS: noIGDR N=3 BPTT1, ConcatConv, bs2+GA2, val-bs4, ckpt2, pretrained/24e')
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

git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" > "$WD/runtime_source.sha256"

SEED="$SEED" PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
echo "$CHILD" > "$WD/launcher.pid"
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=off,jit-eval) bptt=1 seq_len=3 seed=$SEED config=$CFG work_dir=$WD pgid=$CHILD port=$PORT"

reason=""
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$WD/train.log"; then
    reason=exception
    break
  fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv,noheader -i 5,6,7 >> "$WD/gpu_telemetry.csv"
  sleep 30
done

if [ -n "$reason" ]; then
  log "STOP tag=$TAG reason=$reason (own process group only)"
  kill -TERM -- "-$CHILD" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$CHILD" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$CHILD" 2>/dev/null || true
fi
wait "$CHILD" 2>/dev/null || true
[ -n "$reason" ] || reason=finished
log "END tag=$TAG reason=$reason epoch24_present=$([ -s "$WD/epoch_24.pth" ] && echo yes || echo no)"
echo "$reason"

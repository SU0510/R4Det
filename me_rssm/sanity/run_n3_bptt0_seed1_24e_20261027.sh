#!/usr/bin/env bash
# N3/BPTT0 baseline seed replicate (seed 1 vs seed 0) — 24 epochs, GPU 5/6/7.
#
# Frozen before launch: docs/n3_seed_replicate_prereg_20261027.md
#
# This is a calibration run, not a new arm: the config, the source snapshot, the
# starting checkpoint, the data and the schedule are identical to the seed-0
# reference run (fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022).
# The only difference is --seed.  Launched from the frozen source snapshot so
# later workspace edits (for example the IoU-loss non-finite guard) cannot leak
# into the comparison.
#
# Usage:
#   bash me_rssm/sanity/run_n3_bptt0_seed1_24e_20261027.sh [--resume-from CKPT]
set -euo pipefail

SNAP=/data/lurui/source/r4det_b403963_20261022
CFG_REL=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
WD=${WD:-/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027}
TAG=${TAG:-n3_postfix_matched24e_BPTT0_seed1}
SEED=${SEED:-1}
PORT=${PORT:-27411}
CFG=$SNAP/$CFG_REL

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

if (( ${#RESUME_ARGS[@]} == 0 )); then
  if find "$WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
    log "ABORT work dir not clean: $WD"; exit 1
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
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.data.val.samples_per_gpu == 4, cfg.data.val.samples_per_gpu
assert cfg.checkpoint_config.interval == 2, cfg.checkpoint_config.interval
assert str(cfg.load_from).endswith('checkpoints/pretrained_tj4d.pth')
assert cfg.runner.max_epochs == 24
print('contract PASS: N3 BPTT0 ConcatConv, bs2+GA2, val-bs4, ckpt2, pretrained/24e')
PY

grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log 'ABORT runtime entrypoint lacks legacy flag fix'; exit 1; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log 'ABORT numba-jit evaluator missing'; exit 1; }
[[ $(sha256sum "$CFG" | cut -d' ' -f1) == 0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330 ]] \
  || { log 'ABORT config hash differs from the seed-0 reference'; exit 1; }

for _ in $(seq 1 300); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

printf 'b403963099c1f092c95182bc72bbdde9c85e83f1\n' > "$WD/source_commit.txt"
printf 'a6ae2f0bce276ddda119e01865105180d72e7d44\n' > "$WD/source_tree.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" > "$WD/runtime_source.sha256"

SEED="$SEED" PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" "${RESUME_ARGS[@]}" \
  < /dev/null > "${RESUME_LOG:-$WD/train.log}" 2>&1 &
CHILD=$!
echo "$CHILD" > "$WD/launcher.pid"
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=off,jit-eval) bptt=0 seq_len=3 seed=$SEED snapshot=$SNAP config=$CFG_REL work_dir=$WD pgid=$CHILD port=$PORT resume=${RESUME_ARGS[*]:-none}"

reason=""
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "${RESUME_LOG:-$WD/train.log}"; then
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

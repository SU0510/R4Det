#!/usr/bin/env bash
# Serial N3/BPTT0 post-fix matched-baseline replicates on GPU 5/6/7.
#
# Seeds are run one at a time from the frozen b403963 source snapshot. The only
# intentional recipe deviation from the existing seed0/1/2 baseline is
# data.workers_per_gpu=4 instead of 2, requested to increase dataloader
# throughput. Model, data, optimizer, schedule, checkpointing and evaluation
# contracts remain inherited from the frozen mainline config.
set -euo pipefail

REPO=${REPO:-/home/lurui/workspace/R4Det}
SNAP=${SNAP:-/data/lurui/source/r4det_b403963_20261022}
CFG=${CFG:-$REPO/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_workers4.py}
SUPERVISOR_WD=${SUPERVISOR_WD:-/data/lurui/work_dirs/n3_bptt0_serial_seed3407_42_workers4_20261103}
WD_ROOT=${WD_ROOT:-/data/lurui/work_dirs}
RUN_TAG=${RUN_TAG:-postfix_matched24e}
RUN_DATE=${RUN_DATE:-20261103}
SOURCE_COMMIT=${SOURCE_COMMIT:-b403963099c1f092c95182bc72bbdde9c85e83f1}
SOURCE_TREE=${SOURCE_TREE:-a6ae2f0bce276ddda119e01865105180d72e7d44}
SEEDS=(3407 42)
PORTS=(27431 27432)
if [[ -n ${SEED_LIST:-} ]]; then read -r -a SEEDS <<< "$SEED_LIST"; fi
if [[ -n ${PORT_LIST:-} ]]; then read -r -a PORTS <<< "$PORT_LIST"; fi
[[ ${#SEEDS[@]} -eq ${#PORTS[@]} ]] || { echo "SEED_LIST/PORT_LIST length mismatch" >&2; exit 2; }

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$SNAP:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

mkdir -p "$SUPERVISOR_WD"
SUPERVISOR_LOG="$SUPERVISOR_WD/supervisor.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$SUPERVISOR_LOG"; }
trap 'rc=$?; log "SUPERVISOR_EXIT rc=$rc"; exit $rc' EXIT

[[ -d "$SNAP" ]] || { log "ABORT missing source snapshot: $SNAP"; exit 1; }
[[ -s "$CFG" ]] || { log "ABORT missing config: $CFG"; exit 1; }
[[ -s "$SNAP/checkpoints/pretrained_tj4d.pth" ]] || { log "ABORT missing pretrained checkpoint symlink"; exit 1; }

cd "$SNAP"

CFG="$CFG" python - <<'PYCONTRACT'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ["CFG"])
assert cfg.model.RCFusion.type == "ConcatConvFusion", cfg.model.RCFusion.type
assert cfg.model.img_rpn_head is None and cfg.model.img_roi_head is None
assert int(cfg.model.rssm_bptt_steps) == 0, cfg.model.rssm_bptt_steps
assert int(cfg.model.seq_len) == 3, cfg.model.seq_len
assert int(cfg.data.train.dataset.seq_len) == 3
assert int(cfg.data.val.seq_len) == 3
assert int(cfg.data.test.seq_len) == 3
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.data.workers_per_gpu == 4, cfg.data.workers_per_gpu
assert cfg.optimizer_config.type == "GradientCumulativeOptimizerHook"
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.data.val.samples_per_gpu == 4, cfg.data.val.samples_per_gpu
assert cfg.checkpoint_config.interval == 2, cfg.checkpoint_config.interval
assert str(cfg.load_from).endswith("checkpoints/pretrained_tj4d.pth")
assert cfg.runner.max_epochs == 24
print("contract PASS: N3 BPTT0 ConcatConv, bs2+GA2, workers4, val-bs4, ckpt2, pretrained/24e")
PYCONTRACT

grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log "ABORT runtime entrypoint lacks legacy flag fix"; exit 1; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log "ABORT numba-jit evaluator missing"; exit 1; }
[[ $(git -C "$SNAP" rev-parse HEAD 2>/dev/null || true) == "$SOURCE_COMMIT" ]] \
  || log "WARN source snapshot git HEAD differs; frozen tree provenance will be recorded"

for _ in $(seq 1 300); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done
MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)"
MEMORY="$MEMORY" python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' \
  || { log "ABORT GPU 5/6/7 not idle: $MEMORY MiB"; exit 1; }

printf '%s\n' "$SOURCE_COMMIT" > "$SUPERVISOR_WD/source_commit.txt"
printf '%s\n' "$SOURCE_TREE" > "$SUPERVISOR_WD/source_tree.txt"
sha256sum "$CFG" > "$SUPERVISOR_WD/launch_config.sha256"
log "PREFLIGHT PASS config=$CFG workers=4 seeds=${SEEDS[*]}"

for i in "${!SEEDS[@]}"; do
  seed=${SEEDS[$i]}
  port=${PORTS[$i]}
  wd="$WD_ROOT/fgfull_N3_no2d_igdr_bptt0_${RUN_TAG}_seed${seed}_${RUN_DATE}"

  if [[ -s "$wd/epoch_24.pth" ]]; then
    log "SKIP seed=$seed complete epoch24 present in $wd"
    continue
  fi
  if [[ -s "$wd/launcher.pid" ]] && kill -0 "$(cat "$wd/launcher.pid")" 2>/dev/null; then
    log "ABORT seed=$seed already has a live launcher pid=$(cat "$wd/launcher.pid")"
    exit 1
  fi
  if [[ -d "$wd" ]] && find "$wd" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
    log "ABORT seed=$seed work dir is not clean: $wd"
    exit 1
  fi

  mkdir -p "$wd"
  cp "$CFG" "$wd/launch_config.py"
  printf '%s\n' "$SOURCE_COMMIT" > "$wd/source_commit.txt"
  printf '%s\n' "$SOURCE_TREE" > "$wd/source_tree.txt"
  sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh tools/eval_tools/TJ4D-eval.py "$CFG" > "$wd/runtime_source.sha256"

  SEED="$seed" PORT="$port" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
    --detect-anomaly off --deterministic --work-dir "$wd" \
    < /dev/null > "$wd/train.log" 2>&1 &
  child=$!
  echo "$child" > "$wd/launcher.pid"
  echo "$child" > "$SUPERVISOR_WD/current_launcher.pid"
  echo "$seed" > "$SUPERVISOR_WD/current_seed.txt"
  log "START seed=$seed workers=4 config=$(basename "$CFG") work_dir=$wd pgid=$child port=$port"
  : > "$wd/gpu_telemetry.csv"

  reason=""
  while kill -0 "$child" 2>/dev/null; do
    if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$wd/train.log"; then
      reason=exception
      break
    fi
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
      --format=csv,noheader -i 5,6,7 >> "$wd/gpu_telemetry.csv"
    sleep 30
  done

  if [[ -n "$reason" ]]; then
    log "STOP seed=$seed reason=$reason own_process_group_only=true"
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
  if [[ $rc -eq 0 && -s "$wd/epoch_24.pth" ]]; then
    log "END seed=$seed reason=completed rc=0 epoch24_present=yes"
  else
    log "END seed=$seed reason=failed rc=$rc epoch24_present=$([[ -s "$wd/epoch_24.pth" ]] && echo yes || echo no)"
    exit 64
  fi
done

log "ALL_DONE seeds=${SEEDS[*]} workers=4"

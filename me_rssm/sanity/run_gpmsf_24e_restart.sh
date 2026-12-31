#!/usr/bin/env bash
# Formal 24-epoch GP-MSF restart after the ep1 isolation probes (section 104.19).
#
# Usage: run_gpmsf_24e_restart.sh <config> <work_dir> <expect_active:true|false> \
#                                 <expect_bptt:0|1> <tag>
#
# - starts from the standard inherited checkpoints/pretrained_tj4d.pth init
#   (no best-run checkpoint, no resume state), bs2 + cumulative_iters=2, DDP3 on
#   GPU 5/6/7, seed 0, deterministic, anomaly off, 24-epoch cosine + KL schedule;
# - pre-registered early-AP gate: stop (do NOT restart) if ep1 < 5.0 or ep2 < 10.0
#   Overall_3D_moderate.  Healthy references at the same point: 16.70/17.98 (ep1)
#   and 25.18/31.19 (ep2); the observed collapse signature is <= 0.47 (ep1);
# - only ever signals its own setsid process group; never edits code/config;
#   never restarts a failed run; never touches another user's GPU processes.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

CFG=${1:?config}
WD=${2:?work_dir}
EXPECT_ACTIVE=${3:?expect_active true|false}
EXPECT_BPTT=${4:?expect_bptt 0|1}
TAG=${5:?tag}
GATE_RULES="1:5.0,2:10.0"
LOG="$WD/controller.log"

mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

if find "$WD" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $WD"; exit 1
fi

CFG="$CFG" EXPECT_ACTIVE="$EXPECT_ACTIVE" EXPECT_BPTT="$EXPECT_BPTT" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ["CFG"])
active = os.environ["EXPECT_ACTIVE"].lower() == "true"
bptt = int(os.environ["EXPECT_BPTT"])
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.optimizer_config.type == "GradientCumulativeOptimizerHook"
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.model.RCFusion.type == "GeometryPairedMultiScaleFusion"
assert cfg.model.RCFusion.require_geo is True
assert bool(cfg.model.RCFusion.get("active_cells_only", False)) is active
assert int(cfg.model.get("rssm_bptt_steps", 1)) == bptt
assert str(cfg.load_from).endswith("checkpoints/pretrained_tj4d.pth")
assert cfg.get("resume_from") is None
assert cfg.runner.max_epochs == 24
assert cfg.checkpoint_config.interval == 1
print(f"contract PASS: bs2+GA2 GP-MSF active={active} bptt={bptt} pretrained/24e")
PY

for _ in $(seq 1 150); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" > "$WD/runtime_source.sha256"

setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off \
  --seed 0 --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG config=$CFG work_dir=$WD pgid=$CHILD gate=$GATE_RULES"

reason=""
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)" "$WD/train.log"; then
    reason=exception
    break
  fi
  if python me_rssm/sanity/gpmsf_probe_watch.py gate --work-dir "$WD" --rules "$GATE_RULES" > "$WD/gate.log" 2>&1; then
    :
  else
    code=$?
    if [ "$code" -eq 4 ]; then
      reason=early_ap_gate
      break
    fi
  fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv,noheader -i 5,6,7 >> "$WD/gpu_telemetry.csv"
  sleep 30
done

if [ -n "$reason" ]; then
  log "STOP tag=$TAG reason=$reason (controlled, own process group only)"
  kill -TERM -- "-$CHILD" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$CHILD" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$CHILD" 2>/dev/null || true
fi
wait "$CHILD" 2>/dev/null || true
[ -n "$reason" ] || reason=finished

python me_rssm/sanity/gpmsf_probe_watch.py summary --work-dir "$WD" --name "$TAG" \
  --config "$CFG" --stop-reason "$reason" --out "$WD/final_summary.json" > /dev/null || true
if [ "$reason" = finished ]; then
  [ -s "$WD/epoch_24.pth" ] && log "epoch_24.pth present" || log "WARN epoch_24.pth missing"
  python me_rssm/sanity/gpmsf_run_checks.py curve --work-dir "$WD" --window 12-16 \
    --out "$WD/curve_report.json" >> "$LOG" 2>&1 || log "WARN curve report failed"
  sha256sum --check "$WD/runtime_source.sha256" >> "$LOG" 2>&1 || log "WARN source hash check failed"
fi
log "END tag=$TAG reason=$reason"
echo "$reason"

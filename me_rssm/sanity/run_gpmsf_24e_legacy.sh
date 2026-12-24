#!/usr/bin/env bash
# Formal 24-epoch GP-MSF restart on the LEGACY entrypoint (section 104.20,
# 2026-10-14).  Replacement for run_gpmsf_24e_restart.sh after the entrypoint
# root cause was isolated (see docs/training_runs_full.md 104.20):
#
#   * tools/dist_train.sh  (real `python tools/train_vod.py`, __name__==__main__)
#     reproduces the healthy 2026-10-13 reference trajectory exactly
#     (window 1-50: loss 5.1713 / cls 1.1584 / bbox 1.7661 / gn 13.87
#      vs reference 5.1913 / 1.1585 / 1.7832 / gn 14.61);
#   * every runpy/exec entry (`tools/dist_train_runtime.sh`,
#     me_rssm/sanity/diag_entry_legacy_exec.py) collapses from iteration 2 on
#     (bbox 7.3890 / gn 23.04 at it2 vs 3.2199 / 49.31 for the real script),
#     independently of the anomaly mode and of the fusion file version.
#   => the restart uses the legacy entrypoint and keeps the reference recipe.
#
# Usage: run_gpmsf_24e_legacy.sh <config> <work_dir> <tag>
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

CFG=${1:?config}
WD=${2:?work_dir}
TAG=${3:?tag}
GATE_RULES="1:5.0,2:10.0"
LOG="$WD/controller.log"

mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

if find "$WD" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $WD"; exit 1
fi

CFG="$CFG" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ["CFG"])
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.optimizer_config.type == "GradientCumulativeOptimizerHook"
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.model.RCFusion.type == "GeometryPairedMultiScaleFusion"
assert cfg.model.RCFusion.require_geo is True
assert bool(cfg.model.RCFusion.get("active_cells_only", False)) is False
assert int(cfg.model.get("rssm_bptt_steps", 1)) == 1
assert str(cfg.load_from).endswith("checkpoints/pretrained_tj4d.pth")
assert cfg.get("resume_from") is None
assert cfg.runner.max_epochs == 24
assert cfg.checkpoint_config.interval == 1
print("contract PASS: legacy entrypoint, bs2+GA2 dense GP-MSF bptt=1 pretrained 24e")
PY

for _ in $(seq 1 150); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/dist_train.sh "$CFG" > "$WD/runtime_source.sha256"

setsid bash tools/dist_train.sh "$CFG" 3 \
  --seed 0 --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG entrypoint=legacy config=$CFG work_dir=$WD pgid=$CHILD gate=$GATE_RULES"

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

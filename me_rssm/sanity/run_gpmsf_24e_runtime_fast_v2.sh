#!/usr/bin/env bash
# Formal 24-epoch GP-MSF run on the FIXED runpy entrypoint with anomaly
# detection off (section 104.20.11, 2026-10-15).
#
# Why this is now equivalent to the legacy entrypoint:
#   * root cause of the ep1 collapse (104.20.10) was that spawn dataloader
#     workers re-execute __main__.__file__, and the runpy wrapper never called
#     training_old_version.use_old_version(), so workers silently used the
#     current box3d implementation (TRAINING_OLD_VERSION=False);
#   * tools/train_vod_runtime.py now sets the flag at module top level, which
#     was CPU-verified: worker flags True, box3d behaviour bit-identical to the
#     legacy entry, dataset digests 0/122 different, module constants 0/98.
#   The remaining difference is the deliberate one: anomaly detection off
#   (2.6x faster).  GPU-level confirmation is the ep1/ep2 gate + the it1-50
#   window fingerprint logged by this driver.
#
# Usage: run_gpmsf_24e_runtime_fast_v2.sh <config> <work_dir> <tag> [expected_bptt=1] [seed=0]
# v2 (104.29): identical to v1 except the BPTT contract now REQUIRES the flag
# to be explicit in the resolved config (silent class-signature default refused).
#   expected_bptt is asserted against the resolved config so a BPTT0 run cannot
#   silently be launched as BPTT1 (or vice versa).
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
BPTT=${4:-1}
SEED=${5:-0}
GATE_RULES="1:5.0,2:10.0"
LOG="$WD/controller.log"
ANOMALY=off

mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

if find "$WD" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $WD"; exit 1
fi

CFG="$CFG" EXPECT_BPTT="$BPTT" SEED="$SEED" python - <<'PY'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ["CFG"])
assert os.environ["SEED"].isdigit(), "seed must be a non-negative integer"
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.optimizer_config.type == "GradientCumulativeOptimizerHook"
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.model.RCFusion.type == "GeometryPairedMultiScaleFusion"
assert cfg.model.RCFusion.require_geo is True
assert bool(cfg.model.RCFusion.get("active_cells_only", False)) is False
# 104.29 hardening: the flag must be EXPLICIT in the config.  Historically
# `rssm_bptt_steps` was silently inherited from the class signature default
# (R4Det.py:188, default 1 since 094d663), which made the 2026-08-19
# "history gradient is a net loss" result drift out of the mainline configs.
assert "rssm_bptt_steps" in cfg.model, (
    "rssm_bptt_steps must be set explicitly in the config (no silent default)")
assert int(cfg.model["rssm_bptt_steps"]) == int(os.environ["EXPECT_BPTT"])
assert str(cfg.load_from).endswith("checkpoints/pretrained_tj4d.pth")
assert cfg.get("resume_from") is None
assert cfg.runner.max_epochs == 24
assert cfg.checkpoint_config.interval == 1
print("contract PASS: fixed runtime entrypoint (anomaly off), bs2+GA2 dense GP-MSF "
      "bptt=%s seed=%s pretrained 24e" % (os.environ["EXPECT_BPTT"], os.environ["SEED"]))
PY

# the fixed wrapper must actually carry the legacy flag fix, otherwise abort
grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log "ABORT tools/train_vod_runtime.py lacks the 104.20.11 flag fix"; exit 1; }

for _ in $(seq 1 150); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done

git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" \
  > "$WD/runtime_source.sha256"

SEED="$SEED" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly "$ANOMALY" --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG entrypoint=runtime_fixed(anomaly=$ANOMALY) bptt=$BPTT seed=$SEED config=$CFG work_dir=$WD pgid=$CHILD gate=$GATE_RULES"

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

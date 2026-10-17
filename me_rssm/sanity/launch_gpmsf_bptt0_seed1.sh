#!/usr/bin/env bash
# Prepare + launch the GP-MSF BPTT0 24e **seed1** replicate of
# `gpmsf_formal24e_dense_bptt0_seed0` (training record sections 104.24/104.25).
#
# Strict replicate: the ONLY differences vs seed0 are
#   * --seed 1  (seed0 used --seed 0), and
#   * a fresh work_dir.
# Everything else is delegated to the frozen v2 driver, so the two training
# mandates are enforced at launch time:
#   * anomaly detection OFF   -> runs through tools/dist_train_runtime.sh
#                                (--detect-anomaly off; legacy tools/train_vod.py
#                                hardcodes set_detect_anomaly(True), ~2.6x slower);
#   * numba-jit val eval      -> mmdet3d/core/evaluation/kitti_utils/eval.py ==
#                                tools/eval_tools/TJ4D-eval.py,
#                                sha256 af4079a3beeec967e9c7786ca511693490de653cd28316cce56e3de11e873152;
#                                the train log must show
#                                "USING EVAL TOOLS OF TJ4D DATASET".
#
# Usage: launch_gpmsf_bptt0_seed1.sh [--dry-run]
#   Waits for GPU 5/6/7 to drain (60 s poll, up to WAIT_MIN minutes), then hands
#   off to run_gpmsf_24e_runtime_fast_v2.sh with EXPECT_BPTT=0 and seed=1.
#   Env overrides: CFG WD TAG BPTT SEED WAIT_MIN
set -uo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export PYTHONWARNINGS=ignore

CFG=${CFG:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt0.py}
WD=${WD:-/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed1}
TAG=${TAG:-formal24e_dense_bptt0_seed1}
BPTT=${BPTT:-0}
SEED=${SEED:-1}
WAIT_MIN=${WAIT_MIN:-1440}
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

LOG="$WD.launch.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

log "PREPARE seed1 replicate: cfg=$CFG wd=$WD tag=$TAG bptt=$BPTT seed=$SEED dry_run=$DRY_RUN"

# --- work dir must be clean (the driver re-checks; fail early here too) ----
if [ "$DRY_RUN" != "1" ] && find "$WD" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit 2>/dev/null | grep -q .; then
  log "ABORT work dir not clean: $WD"; exit 1
fi

# --- wait for GPU 5/6/7 to drain (driver only waits 5 min) -----------------
free_gpus() {
  local mem
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 2>/dev/null | paste -sd, -)
  python - "$mem" <<'PY'
import sys
m = [int(v) for v in sys.argv[1].split(',') if v.strip()]
raise SystemExit(0 if len(m) == 3 and max(m) < 1000 else 1)
PY
}
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while :; do
  if free_gpus; then log "GPU 5/6/7 drained"; break; fi
  if [ "$DRY_RUN" = "1" ]; then
    log "GPU 5/6/7 busy (dry-run: not blocking)"; break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    log "ABORT GPU 5/6/7 still occupied after ${WAIT_MIN} min"; exit 1
  fi
  sleep 60
done

if [ "$DRY_RUN" = "1" ]; then
  log "DRY-RUN: would hand off to run_gpmsf_24e_runtime_fast_v2.sh $CFG $WD $TAG $BPTT $SEED"
  exit 0
fi

setsid nohup bash me_rssm/sanity/run_gpmsf_24e_runtime_fast_v2.sh "$CFG" "$WD" "$TAG" "$BPTT" "$SEED" \
  >> "$WD.driver.log" 2>&1 &
DRIVER=$!
log "HANDOFF driver pid=$DRIVER -> $WD (driver log $WD.driver.log, controller $WD/controller.log)"

PGID=""
for _ in $(seq 1 240); do
  PGID=$(grep -oE 'pgid=[0-9]+' "$WD/controller.log" 2>/dev/null | tail -1 | cut -d= -f2)
  [ -n "$PGID" ] && break
  sleep 5
done
if [ -n "$PGID" ]; then log "TRAINER pgid=$PGID"; else log "WARN no pgid in controller.log yet"; fi

#!/usr/bin/env bash
# Auto-chain: when the live BPTT0 + GP-MSF 24e run terminates, launch arm (a)
# BPTT1 + GP-MSF 24e (single-variable fusion comparison against the 43.1449
# baseline `fgfull_N4_no2d_igdr_2x4_24e_seed1`) on the SAME fixed-runtime
# driver, same seed, same pretrained init, anomaly off.
#
# Decision provenance (user instruction 2026-10-15):
#   "跑完直接续接a吧" -> option (a) of docs/training_runs_full.md 104.21.C /
#   104.22.C: BPTT1 + GP-MSF, i.e. the 43.1449 recipe with ONLY the fusion
#   swapped (ConcatConvFusion -> GeometryPairedMultiScaleFusion).
#
# Safety contract
#   * never signals the predecessor (read-only wait);
#   * refuses to launch while GPU 5/6/7 are still occupied;
#   * re-verifies the 104.20.11 spawn/runpy flag fix on CPU (bitwise vs legacy)
#     before launching, so a regression cannot silently start a collapse run;
#   * refuses a dirty work dir and a non-BPTT1 resolved config.
#
# Usage: chain_armA_after_bptt0.sh
#   env overrides: PRED_PGID PRED_DRIVER WD_PREV CFG WD TAG BPTT
set -uo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export PYTHONWARNINGS=ignore

PRED_PGID=${PRED_PGID:-995373}
PRED_DRIVER=${PRED_DRIVER:-995038}
WD_PREV=${WD_PREV:-/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0}

CFG=${CFG:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py}
WD=${WD:-/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0}
TAG=${TAG:-formal24e_armA_bptt1}
BPTT=${BPTT:-1}
DRY_RUN=${DRY_RUN:-0}

WATCH_DIR=/data/lurui/work_dirs/gpmsf_watch
LOG=${LOG:-$WATCH_DIR/armA_chain.log}
STATUS=${STATUS:-$WATCH_DIR/armA_bptt1_status.log}
mkdir -p "$WATCH_DIR"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

log "CHAIN armed: pred_driver=$PRED_DRIVER pred_pgid=$PRED_PGID cfg=$CFG wd=$WD tag=$TAG bptt=$BPTT dry_run=$DRY_RUN"

# ---------------------------------------------------------------- 1. wait ---
while kill -0 "$PRED_DRIVER" 2>/dev/null || kill -0 -- "-$PRED_PGID" 2>/dev/null; do
  sleep 60
done
log "CHAIN predecessor terminated (driver=$PRED_DRIVER pgid=$PRED_PGID)"

# ------------------------------------------------- 2. snapshot predecessor ---
if [ -s "$WD_PREV/epoch_24.pth" ]; then
  log "PRED epoch_24.pth present ($(stat -c%s "$WD_PREV/epoch_24.pth") bytes)"
else
  log "PRED WARN epoch_24.pth missing/incomplete"
fi
[ -f "$WD_PREV/curve_report.json" ] && log "PRED curve_report.json present"
tail -n 5 "$WD_PREV/controller.log" 2>/dev/null | sed 's/^/PRED ctrl: /' >> "$LOG"

# ------------------------------------------------------ 3. GPUs must be free ---
free_gpus() {
  local mem
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 2>/dev/null | paste -sd, -)
  python - "$mem" <<'PY'
import sys
m = [int(v) for v in sys.argv[1].split(',') if v.strip()]
raise SystemExit(0 if m and max(m) < 1000 else 1)
PY
}
if [ "$DRY_RUN" != "1" ]; then
  for _ in $(seq 1 60); do
    if free_gpus; then break; fi
    sleep 30
  done
fi
GPU_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 5,6,7 2>/dev/null | paste -sd, -)
if ! free_gpus && [ "$DRY_RUN" != "1" ]; then
  log "CHAIN ABORT GPU 5/6/7 still occupied after 30 min: $GPU_MEM"
  exit 1
fi
if free_gpus; then log "CHAIN GPU 5/6/7 free (used MiB: $GPU_MEM)";
else log "CHAIN GPU 5/6/7 still busy (used MiB: $GPU_MEM) [dry-run: not blocking]"; fi

# ---------------------------------------------- 4. CPU re-verify flag fix ---
if ! python -W ignore me_rssm/sanity/probe_mp_child_oldver.py --entry tools/train_vod_runtime.py \
        --out /tmp/chain_armA_fixed.json --path0 "$PWD/tools" --attrs > /dev/null 2>&1 \
   || ! python -W ignore me_rssm/sanity/probe_mp_child_oldver.py --entry tools/train_vod.py \
        --out /tmp/chain_armA_legacy.json --path0 "$PWD/tools" --attrs > /dev/null 2>&1; then
  log "CHAIN ABORT spawn-replay probe failed to run"
  exit 1
fi
python - <<'PY' >> "$LOG" 2>&1
import json
f = json.load(open('/tmp/chain_armA_fixed.json'))['fingerprint']
l = json.load(open('/tmp/chain_armA_legacy.json'))['fingerprint']
keys = ['root_flag', 'base_box3d_flag', 'lidar_box3d_flag', 'box_3d_mode_flag']
flags_ok = all(f[k] is True and l[k] is True for k in keys)
sha_f = [f['behaviour'][k]['sha'] for k in ('flip_horizontal', 'rotate', 'translate')]
sha_l = [l['behaviour'][k]['sha'] for k in ('flip_horizontal', 'rotate', 'translate')]
print('CHAIN preflight flags:', {k: (f[k], l[k]) for k in keys})
print('CHAIN preflight box3d sha equal:', sha_f == sha_l, sha_f)
raise SystemExit(0 if (flags_ok and sha_f == sha_l) else 1)
PY
if [ $? -ne 0 ]; then
  log "CHAIN ABORT anti-collapse preflight FAILED (do not launch)"
  exit 1
fi
grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log "CHAIN ABORT tools/train_vod_runtime.py lacks the 104.20.11 flag fix"; exit 1; }

# ------------------------------------------------ 5. config / dir contract ---
BPTT="$BPTT" CFG="$CFG" WD="$WD" python -W ignore - <<'PY' >> "$LOG" 2>&1 || exit 1
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
assert 'rssm_bptt_steps' in cfg.model, (
    'rssm_bptt_steps must be explicit in the config (104.29: no silent default)')
assert int(cfg.model['rssm_bptt_steps']) == int(os.environ['BPTT'])
assert cfg.model.RCFusion.type == 'GeometryPairedMultiScaleFusion'
assert bool(cfg.model.RCFusion.get('active_cells_only', False)) is False
assert cfg.data.samples_per_gpu == 2 and cfg.optimizer_config.cumulative_iters == 2
assert cfg.runner.max_epochs == 24
print('CHAIN config contract PASS: dense GP-MSF bptt=%s bs2+GA2 24e' % os.environ['BPTT'])
PY
if find "$WD" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit 2>/dev/null | grep -q .; then
  log "CHAIN ABORT work dir not clean: $WD"
  exit 1
fi
mkdir -p "$WD"

# --- evaluation-code provenance (AP comparability) -------------------------
# ``kitti_utils/eval.py`` decides the AP numbers of every val.  The live BPTT0
# process imported it at 03:52 UTC (module cached in memory), so its ep1..ep24
# all use the version committed at source_commit.  Any later working-tree edit
# therefore affects ONLY later runs (arm A).  Record both hashes so the record
# is unambiguous, and warn loudly when the tree is dirty.
EVAL_FILES="mmdet3d/core/evaluation/kitti_utils/eval.py tools/eval_tools/TJ4D-eval.py"
{
  echo "# arm A working-tree eval sources at launch ($(date -u +%FT%TZ))"
  sha256sum $EVAL_FILES
  for f in $EVAL_FILES; do
    if git diff --quiet -- "$f"; then echo "$f: clean_vs_HEAD"; else
      echo "$f: DIRTY_vs_HEAD (live-run in-memory version = $(git show "HEAD:$f" | sha256sum | cut -d' ' -f1))"
    fi
  done
} > "$WD/eval_source.sha256" 2>&1
if ! git diff --quiet -- $EVAL_FILES; then
  log "CHAIN WARN eval sources DIRTY vs HEAD -> arm A AP may not be comparable to the live run; see $WD/eval_source.sha256 (fallback: re-evaluate both arms' key checkpoints with one frozen eval)"
else
  log "CHAIN eval sources clean vs HEAD (recorded $WD/eval_source.sha256)"
fi

# ------------------------------------------------------------ 6. launch ---
if [ "$DRY_RUN" = "1" ]; then
  log "CHAIN DRY_RUN: would launch driver with cfg=$CFG wd=$WD tag=$TAG bptt=$BPTT"
  log "CHAIN DRY_RUN complete (no process started)"
  exit 0
fi

setsid nohup bash me_rssm/sanity/run_gpmsf_24e_runtime_fast_v2.sh "$CFG" "$WD" "$TAG" "$BPTT" \
  >> "$WD.driver.log" 2>&1 &
DRIVER=$!
log "CHAIN launched driver pid=$DRIVER -> $WD (driver log $WD.driver.log)"

PGID=""
for _ in $(seq 1 120); do
  PGID=$(grep -oE 'pgid=[0-9]+' "$WD/controller.log" 2>/dev/null | tail -1 | cut -d= -f2)
  [ -n "$PGID" ] && break
  sleep 5
done
if [ -z "$PGID" ]; then
  log "CHAIN WARN no pgid in controller.log yet; not starting watcher"
  exit 1
fi
log "CHAIN armA started pgid=$PGID tag=$TAG"

setsid nohup bash me_rssm/sanity/watch_formal24e_status.sh "$WD" "$STATUS" "$PGID" \
  > /dev/null 2>&1 &
log "CHAIN watcher started pid=$! -> $STATUS"
log "CHAIN DONE (armA running)"

#!/usr/bin/env bash
# Controlled IN-PLACE resume of the live BPTT0 + GP-MSF 24e run so that
# epoch 6..24 are evaluated with the restored-numba-jit eval
# (docs/training_runs_full.md 104.28) while epoch 1..K keep the un-jitted eval
# they were produced with.
#
# Why a restart is needed at all: TJ4DDataset.evaluate() imports
# mmdet3d.core.evaluation.kitti_eval once and Python caches it in sys.modules,
# so the live process keeps the un-jitted module it loaded at ep1 val.  The
# change is metric-neutral - 104.28 proves 81/81 AP keys bitwise identical -
# but it cannot be hot-patched into a running interpreter.
#
# Safety contract
#   * waits read-only for epoch K's CHECKPOINT **and its val record**, so
#     nothing in flight is discarded and no hole appears in the epoch curve;
#   * aborts without touching anything if the predecessor dies first;
#   * kills the arm-A chain watcher FIRST - stopping the training otherwise
#     trips its "predecessor terminated" branch, which would launch arm A on
#     top of the resumed run;
#   * signals ONLY the predecessor driver and its own process group;
#   * resumes through the same fixed runtime entrypoint into the SAME work dir,
#     so epoch_K+1..24 land next to epoch_1..K and the *.log.json curve merges;
#   * re-arms the arm-A chain watcher against the new pgid afterwards.
#
# Usage: DRY_RUN=1 resume_gpmsf_bptt0_jit.sh     # preflight only
#        resume_gpmsf_bptt0_jit.sh               # arm + switch
set -uo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export PYTHONWARNINGS=ignore

WD=${WD:-/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0}
CFG=${CFG:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt0.py}
TAG=${TAG:-formal24e_dense_bptt0_resume_jit}
PRED_DRIVER=${PRED_DRIVER:-995038}
PRED_PGID=${PRED_PGID:-995373}
RESUME_EPOCH=${RESUME_EPOCH:-5}
GATE_RULES=${GATE_RULES:-"6:20.0"}
BPTT=${BPTT:-0}
DRY_RUN=${DRY_RUN:-0}
SKIP_STOP=${SKIP_STOP:-0}
SKIP_PROVENANCE=${SKIP_PROVENANCE:-0}

LOG="$WD/resume_switch.log"
mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
log "SWITCH armed: wd=$WD resume_epoch=$RESUME_EPOCH pred_driver=$PRED_DRIVER pred_pgid=$PRED_PGID dry_run=$DRY_RUN"

val_recorded() {
  python3 - "$WD" "$RESUME_EPOCH" <<'PY'
import glob, json, os, sys
wd, ep = sys.argv[1], int(sys.argv[2])
key = 'pts_bbox/KITTI/Overall_3D_moderate'
for p in sorted(glob.glob(os.path.join(wd, '*.log.json'))):
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('mode') == 'val' and int(r.get('epoch', -1)) == ep and key in r:
            print(r[key])
            raise SystemExit(0)
raise SystemExit(1)
PY
}

# ---------------------------------------------------------------- 1. wait ---
while :; do
  if [ -s "$WD/epoch_${RESUME_EPOCH}.pth" ] && EP_AP=$(val_recorded); then
    log "WAIT satisfied: epoch_${RESUME_EPOCH}.pth on disk and val recorded (Overall_3D_moderate=$EP_AP)"
    break
  fi
  if ! kill -0 "$PRED_DRIVER" 2>/dev/null && ! kill -0 -- "-$PRED_PGID" 2>/dev/null; then
    log "ABORT predecessor already gone before the wait condition was met (no action taken)"
    exit 3
  fi
  sleep 30
done

# ------------------------------------------------- 2. read-only preflight ---
JIT_SHA_EXPECTED=$(sha256sum tools/eval_tools/TJ4D-eval.py | cut -d' ' -f1)
DST_SHA=$(sha256sum mmdet3d/core/evaluation/kitti_utils/eval.py | cut -d' ' -f1)
if [ "$JIT_SHA_EXPECTED" != "$DST_SHA" ]; then
  log "ABORT eval sources out of sync: src=$JIT_SHA_EXPECTED dst=$DST_SHA"; exit 4
fi
grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log "ABORT tools/train_vod_runtime.py lacks the 104.20.11 flag fix"; exit 4; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log "ABORT eval source has no numba jit"; exit 4; }

BPTT="$BPTT" CFG="$CFG" CKPT="$WD/epoch_${RESUME_EPOCH}.pth" python -W ignore - <<'PY' >> "$LOG" 2>&1 || exit 4
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
assert cfg.data.samples_per_gpu == 2, cfg.data.samples_per_gpu
assert cfg.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert cfg.optimizer_config.cumulative_iters == 2
assert cfg.model.RCFusion.type == 'GeometryPairedMultiScaleFusion'
assert cfg.model.RCFusion.require_geo is True
assert bool(cfg.model.RCFusion.get('active_cells_only', False)) is False
assert int(cfg.model.get('rssm_bptt_steps', 1)) == int(os.environ['BPTT'])
assert cfg.runner.max_epochs == 24
assert cfg.checkpoint_config.interval == 1
assert cfg.get('resume_from') is None
print('SWITCH contract PASS: dense GP-MSF bptt=%s bs2+GA2 24e resume from %s'
      % (os.environ['BPTT'], os.environ['CKPT']))
PY
log "PREFLIGHT ok: eval sha=$JIT_SHA_EXPECTED (jit), contract PASS, ckpt=$WD/epoch_${RESUME_EPOCH}.pth ($(stat -c%s "$WD/epoch_${RESUME_EPOCH}.pth") bytes)"

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN: preflight complete, no process touched"
  echo dry_run_ok
  exit 0
fi

# ------------------------------------------------------ 3. chain first! ---
# Discovered at kill time on purpose: a parallel session re-armed this watcher
# at 08:40:20 (pid 1289754) after 1203453, so a hard-coded pid is unsafe and a
# live chain watcher would launch arm A on top of the resumed run.
CHAIN_PIDS=$(pgrep -f "^bash me_rssm/sanity/chain_armA_after_bptt0[.]sh$" | grep -vx "$$" | grep -vx "$PPID" || true)
if [ -n "$CHAIN_PIDS" ]; then
  log "stopping chain watcher(s): $(echo $CHAIN_PIDS | tr '\n' ' ')"
  kill -TERM $CHAIN_PIDS 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 $CHAIN_PIDS 2>/dev/null || break; sleep 0.5
  done
  kill -KILL $CHAIN_PIDS 2>/dev/null || true
  log "chain watcher(s) stopped (must not fire on the coming stop)"
else
  log "WARN no chain watcher running"
fi
OLD_WATCHERS=$(pgrep -f "watch_formal24e_status[.]sh .*gpmsf_formal24e_dense_bptt0_seed0" | grep -vx "$$" | grep -vx "$PPID" || true)
if [ -n "$OLD_WATCHERS" ]; then
  kill -TERM $OLD_WATCHERS 2>/dev/null || true
  log "old status watcher(s) stopped: $(echo $OLD_WATCHERS | tr '\n' ' ')"
fi

# --------------------------------------------------- 4. controlled stop ---
if [ "$SKIP_STOP" = "1" ]; then
  log "SKIP_STOP=1: not signalling any predecessor"
else
  log "stopping predecessor driver=$PRED_DRIVER pgid=$PRED_PGID"
  kill -TERM "$PRED_DRIVER" 2>/dev/null || true
  for _ in $(seq 1 40); do kill -0 "$PRED_DRIVER" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$PRED_DRIVER" 2>/dev/null || true
  kill -TERM -- "-$PRED_PGID" 2>/dev/null || true
  for _ in $(seq 1 90); do kill -0 -- "-$PRED_PGID" 2>/dev/null || break; sleep 0.5; done
  kill -KILL -- "-$PRED_PGID" 2>/dev/null || true
fi
if pgrep -f "^bash me_rssm/sanity/run_gpmsf_24e_runtime_fast[_v2]*[.]sh" >/dev/null 2>&1 \
   || pgrep -f "dist_train_runtime[.]sh" >/dev/null 2>&1; then
  log "ABORT another training driver is still alive"; exit 5
fi
sleep 5
for _ in $(seq 1 150); do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 | paste -sd, -)
  python3 -c "import sys;m=[int(x) for x in '$MEM'.split(',')];sys.exit(0 if max(m)<1000 else 1)" && break
  sleep 2
done
log "GPU 5/6/7 used MiB = $MEM"
python3 -c "import sys;m=[int(x) for x in '$MEM'.split(',')];sys.exit(0 if max(m)<1000 else 1)" \
  || { log "ABORT GPU still occupied: $MEM"; exit 5; }

# ------------------------------------------------ 5. provenance rotation ---
if [ "$SKIP_PROVENANCE" != "1" ]; then
SNAP="$WD/$(basename "$CFG")"
if [ -f "$SNAP" ]; then cp -f "$SNAP" "$WD/config_snapshot.ep1-${RESUME_EPOCH}.py"; log "config snapshot archived as config_snapshot.ep1-${RESUME_EPOCH}.py"; fi
for f in runtime_source.sha256 source_commit.txt; do
  [ -f "$WD/$f" ] && cp -f "$WD/$f" "$WD/${f}.ep1-${RESUME_EPOCH}"
done
git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" \
  > "$WD/runtime_source.sha256"
{
  echo "# eval sources for epoch $((RESUME_EPOCH+1))..24 (in-place resume, $(date -u +%FT%TZ))"
  sha256sum mmdet3d/core/evaluation/kitti_utils/eval.py tools/eval_tools/TJ4D-eval.py
  echo "# epoch 1..$RESUME_EPOCH used the un-jitted HEAD version: $(git show HEAD~2:tools/eval_tools/TJ4D-eval.py | sha256sum | cut -d' ' -f1)"
  echo "# equivalence: docs/eval_jit_equivalence_audit_20261015.json (81/81 AP keys bitwise equal); see training record 104.28"
} > "$WD/eval_source.sha256"
log "provenance rotated (old kept as *.ep1-${RESUME_EPOCH})"
fi

# -------------------------------------------------------- 6. relaunch ---
# The predecessor writes a torch.distributed SIGTERM traceback into train.log
# when it is stopped.  The monitor below greps the whole file, so appending a
# new run to that same file trips reason=exception on the FIRST iteration on
# text that belongs to the previous process.  Rotate instead.
if [ -s "$WD/train.log" ]; then
  mv -f "$WD/train.log" "$WD/train.ep1-${RESUME_EPOCH}.log"
  log "train.log rotated to train.ep1-${RESUME_EPOCH}.log (fresh log for epoch $((RESUME_EPOCH+1))+)"
fi
: > "$WD/train.log"

SEED=0 setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" \
  --resume-from "$WD/epoch_${RESUME_EPOCH}.pth" \
  < /dev/null >> "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG resume=$WD/epoch_${RESUME_EPOCH}.pth entrypoint=runtime_fixed(anomaly=off) pgid=$CHILD gate=$GATE_RULES"

setsid nohup bash me_rssm/sanity/watch_formal24e_status.sh "$WD" \
  /data/lurui/work_dirs/gpmsf_watch/formal24e_bptt0_resume_status.log "$CHILD" \
  > /dev/null 2>&1 &
log "status watcher started pid=$! for pgid=$CHILD"

# --------------------------------------------------- 7. attest + monitor ---
ok=0
for _ in $(seq 1 240); do
  if grep -q "resumed epoch ${RESUME_EPOCH}" "$WD/train.log" 2>/dev/null \
     && grep -q "USING EVAL TOOLS OF TJ4D DATASET" "$WD/train.log" 2>/dev/null; then ok=1; break; fi
  kill -0 "$CHILD" 2>/dev/null || break
  sleep 5
done
if [ "$ok" = "1" ]; then
  log "ATTEST resumed epoch=$RESUME_EPOCH and TJ4D eval tools copied; dst sha=$(sha256sum mmdet3d/core/evaluation/kitti_utils/eval.py | cut -d' ' -f1)"
else
  log "ABORT attest failed (no 'resumed epoch ${RESUME_EPOCH}' / eval-tools line in train.log); tail:"
  tail -n 20 "$WD/train.log" | sed 's/^/ATTEST /' >> "$LOG"
  exit 6
fi

# ------------------------------------------- 7b. re-arm the arm-A chain ---
# Only after the launch is attested healthy: if the launch had failed we must
# not leave a watcher that would start arm A on top of a broken state.
PRED_DRIVER="$CHILD" PRED_PGID="$CHILD" setsid nohup \
  bash me_rssm/sanity/chain_armA_after_bptt0.sh \
  >> /data/lurui/work_dirs/gpmsf_watch/armA_chain_resume.out 2>&1 < /dev/null &
log "arm-A chain re-armed pid=$! for pred_driver=$CHILD pred_pgid=$CHILD"

reason=""
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)" "$WD/train.log"; then
    reason=exception; break
  fi
  if python me_rssm/sanity/gpmsf_probe_watch.py gate --work-dir "$WD" --rules "$GATE_RULES" > "$WD/gate.log" 2>&1; then
    :
  else
    [ "$?" -eq 4 ] && { reason=early_ap_gate; break; }
  fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv,noheader -i 5,6,7 >> "$WD/gpu_telemetry_resume.csv"
  sleep 30
done

if [ -n "$reason" ]; then
  log "STOP tag=$TAG reason=$reason (controlled, own process group only)"
  kill -TERM -- "-$CHILD" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 -- "-$CHILD" 2>/dev/null || break; sleep 0.5; done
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
fi
log "END tag=$TAG reason=$reason"
echo "$reason"

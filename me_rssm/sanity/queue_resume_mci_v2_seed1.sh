#!/usr/bin/env bash
# Queue + IN-PLACE resume of the MCI-v2 seed1 24e run through the FIXED runtime
# entrypoint with anomaly detection OFF.
#
# Why: the seed1 run (started 2026-10-16 09:08 UTC, tools/dist_train.sh) was
# SIGTERM'd during epoch 8 and only legacy epoch_2/4/6 checkpoints survive.  The
# legacy entrypoint hardcodes torch.autograd.set_detect_anomaly(True)
# (tools/train_vod.py:12) -> anomaly ON for the whole run (see docs/todo.md
# "已知偏离" note).  This script resumes the SAME work dir through
# tools/dist_train_runtime.sh --detect-anomaly off.
#
# Semantics are preserved by construction (user constraint: "不要改变语义"):
#   * same config (repo sha256 7153ffc0edb3..., work_dir snapshot untouched);
#   * same seed 1 + --deterministic;
#   * anomaly ON->OFF is speed-only, no numeric change (104.20.12: 5.22->2.02
#     s/iter, data_time unchanged, it2 fingerprints identical, window <3%);
#   * eval is the evidence-proven metric-neutral numba-jit generation
#     (sha af4079a3beee..., 81/81 AP keys bitwise equal, 104.28).
# Resume source = the LATEST checkpoint actually on disk (epoch_6.pth); the run
# died inside epoch 8, so epoch 7 is deterministically re-run.
#
# Waits READ-ONLY for arm A (pgid 2441699, GPUs 5/6/7) to release the GPUs first.
#
# Usage: DRY_RUN=1 queue_resume_mci_v2_seed1.sh   # preflight + plan, no launch
#        queue_resume_mci_v2_seed1.sh             # arm + launch when GPUs free
set -uo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export PYTHONWARNINGS=ignore

WD=${WD:-/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed1}
CFG=${CFG:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_mci.py}
TAG=${TAG:-mci_v2_2x4_24e_seed1_resume_jit}
RESUME_EPOCH=${RESUME_EPOCH:-6}
ARM_PGID=${ARM_PGID:-2441699}
WATCH_LOG=${WATCH_LOG:-/data/lurui/work_dirs/gpmsf_watch/mci_v2_seed1_resume_status.log}
EXPECT_CFG_SHA=${EXPECT_CFG_SHA:-7153ffc0edb30d2e9a2879d2650c7a97546954ad80e28fefb7cc631a187e47c6}
EXPECT_EVAL_SHA=${EXPECT_EVAL_SHA:-af4079a3beeec967e9c7786ca511693490de653cd28316cce56e3de11e873152}
DRY_RUN=${DRY_RUN:-0}

LOG="$WD/resume_switch.log"
mkdir -p "$WD"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
log "QUEUE armed: wd=$WD cfg=$CFG resume_epoch=$RESUME_EPOCH arm_pgid=$ARM_PGID dry_run=$DRY_RUN"

# ------------------------------------------------------------- 0. preflight ---
ck="$WD/epoch_${RESUME_EPOCH}.pth"
[ -s "$ck" ] || { log "ABORT $ck missing"; echo "$ck missing"; exit 3; }
cfg_sha=$(sha256sum "$CFG" | cut -d' ' -f1)
[ "$cfg_sha" = "$EXPECT_CFG_SHA" ] || { log "ABORT config sha=$cfg_sha != $EXPECT_CFG_SHA"; exit 3; }
for f in tools/eval_tools/TJ4D-eval.py mmdet3d/core/evaluation/kitti_utils/eval.py; do
  s=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$s" = "$EXPECT_EVAL_SHA" ] || { log "ABORT $f sha=$s != $EXPECT_EVAL_SHA"; exit 3; }
done
# checkpoint carries model + optimizer + meta(epoch/seed) -> clean mmcv resume
meta=$(python3 - "$ck" <<'PY'
import sys
try:
    import torch
except Exception:
    print("no-torch"); raise SystemExit
ck = torch.load(sys.argv[1], map_location='cpu')
m = ck.get('meta', {})
print(f"epoch={m.get('epoch')} seed={m.get('seed')} "
      f"opt={'optimizer' in ck} sd={'state_dict' in ck}")
PY
)
log "preflight OK: $meta"

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN: would wait for arm pgid $ARM_PGID + GPUs 5/6/7 free, then launch:"
  log "  SEED=1 tools/dist_train_runtime.sh $CFG 3 --detect-anomaly off --deterministic --work-dir $WD --resume-from $ck"
  echo "DRY_RUN preflight passed: $meta"
  echo "plan: SEED=1 bash tools/dist_train_runtime.sh $CFG 3 --detect-anomaly off --deterministic --work-dir $WD --resume-from $ck"
  exit 0
fi

# --------------------------------------------------- 1. wait for the GPUs ---
while :; do
  arm_alive=no
  kill -0 -- "-$ARM_PGID" 2>/dev/null && arm_alive=yes
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    -i 5,6,7 2>/dev/null | awk -F', ' '$2 > 2000 {n++} END {print n+0}')
  if [ "$arm_alive" = "no" ] && [ "$busy" = "0" ]; then break; fi
  sleep 60
done
log "GPUs 5/6/7 free (arm pgid gone, busy=$busy)"

# --------------------------------------------------- 2. provenance rotation ---
# keep a fresh train.log so the status watcher's error grep never sees the
# previous process's SIGTERM traceback.
[ -s "$WD/train.log" ] && mv -f "$WD/train.log" "$WD/train.pre-resume.log"
: > "$WD/train.log"
git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" \
  > "$WD/runtime_source.sha256"
{
  echo "# eval sources for epoch $((RESUME_EPOCH+1))..24 (in-place resume, $(date -u +%FT%TZ))"
  sha256sum mmdet3d/core/evaluation/kitti_utils/eval.py tools/eval_tools/TJ4D-eval.py
} > "$WD/eval_source.sha256"
log "provenance written (source_commit.txt, runtime_source.sha256, eval_source.sha256)"

# ------------------------------------------------------------- 3. launch ---
SEED=1 setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --work-dir "$WD" \
  --resume-from "$ck" \
  < /dev/null >> "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG resume=$ck entrypoint=runtime(anomaly=off) SEED=1 pgid=$CHILD"

setsid nohup bash me_rssm/sanity/watch_formal24e_status.sh "$WD" \
  "$WATCH_LOG" "$CHILD" > /dev/null 2>&1 &
log "status watcher pid=$! -> $WATCH_LOG"

# ------------------------------------------------- 4. attest healthy boot ---
ok=0
for _ in $(seq 1 240); do
  have_eval=no; have_resume=no; have_receipt=no
  grep -q "USING EVAL TOOLS OF TJ4D DATASET" "$WD/train.log" 2>/dev/null && have_eval=yes
  grep -q "resumed epoch ${RESUME_EPOCH}" "$WD/train.log" 2>/dev/null && have_resume=yes
  grep -rq '"detect_anomaly_effective": false' "$WD/runtime_receipts" 2>/dev/null && have_receipt=yes
  if [ "$have_eval" = yes ] && [ "$have_resume" = yes ] && [ "$have_receipt" = yes ]; then ok=1; break; fi
  kill -0 "$CHILD" 2>/dev/null || break
  sleep 5
done
if [ "$ok" = "1" ]; then
  log "ATTEST ok: resumed epoch=$RESUME_EPOCH, TJ4D eval tools copied, anomaly_effective=false"
else
  log "ATTEST incomplete: eval=$have_eval resume=$have_resume receipt_anomaly_off=$have_receipt; tail:"
  tail -n 25 "$WD/train.log" | sed 's/^/ATTEST /' >> "$LOG"
  exit 6
fi

# ------------------------------------------------------- 5. supervise loop ---
reason=""
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)" "$WD/train.log"; then
    reason=exception; break
  fi
  sleep 60
done
if [ -n "$reason" ]; then
  log "STOP tag=$TAG reason=$reason (controlled, own process group only)"
  kill -TERM -- "-$CHILD" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 -- "-$CHILD" 2>/dev/null || break; sleep 0.5; done
  kill -KILL -- "-$CHILD" 2>/dev/null || true
fi
wait "$CHILD" 2>/dev/null || true
[ -n "$reason" ] || reason=finished
if [ "$reason" = finished ]; then
  [ -s "$WD/epoch_24.pth" ] && log "epoch_24.pth present" || log "WARN epoch_24.pth missing"
fi
log "END tag=$TAG reason=$reason"
echo "$reason"

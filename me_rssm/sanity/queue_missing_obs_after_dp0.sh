#!/bin/bash
# One-shot queue: after DP-0's 12e screen finishes on GPU4,
#   1. run the pre-registered ep12 probe of DP-0 (three-point ladder closes),
#   2. run the Missing-Obs 100-iter smoke (S0 gate),
#   3. launch the Missing-Obs 12e screen under its watchdog.
# Never launches if the smoke fails or GPU4 is not actually free.
# Preregistrations: docs/drop_pred_screen_prereg_20261025.md,
#                   docs/missing_obs_prereg_20261026.md
set -u
REPO=/home/lurui/workspace/R4Det
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
DP0_WD=/data/lurui/work_dirs/drop_pred_12e_screen_seed0_20261025
SMOKE_WD=/data/lurui/work_dirs/missing_obs_smoke_gpu4_20261026
WD=/data/lurui/work_dirs/missing_obs_12e_screen_seed0_20261026
QDIR=/data/lurui/work_dirs/missing_obs_queue_20261026
QLOG="$QDIR/queue.log"
mkdir -p "$QDIR" "$SMOKE_WD" "$WD"
cd "$REPO" || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }

log "queue start (pid=$$); waiting for DP-0 ($DP0_WD)"

# ---- 1. wait for DP-0 to finish (final ckpt present AND process gone) ----
# Cap the wait at ~36 h so a silently dead DP-0 cannot leave this queue
# hanging forever; the DP-0 watchdog's own "screen complete" line is an
# accepted alternative signal.
WAITED=0
while true; do
  if [ -f "$DP0_WD/epoch_12.pth" ] \
     && ! pgrep -f "train_vod_runtime.py.*drop_pred" >/dev/null 2>&1; then
    log "DP-0 finished (epoch_12.pth present, no live proc)"
    break
  fi
  if grep -q "screen complete" "$DP0_WD/watchdog.log" 2>/dev/null \
     && ! pgrep -f "train_vod_runtime.py.*drop_pred" >/dev/null 2>&1; then
    log "DP-0 watchdog reported screen complete and no live proc"
    break
  fi
  WAITED=$((WAITED + 1))
  if [ "$WAITED" -gt 432 ]; then
    log "ABORT: DP-0 not finished after ~36 h; nothing launched"; exit 1
  fi
  sleep 300
done

# ---- 2. wait until GPU4 is actually free --------------------------------
for _ in $(seq 1 120); do
  USED=$(nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${USED:-99999}" -lt 2000 ]; then
    log "GPU4 free (${USED} MiB)"; break
  fi
  log "GPU4 still busy (${USED} MiB), re-check in 2 min"; sleep 120
done
USED=$(nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "${USED:-99999}" -ge 2000 ]; then
  log "ABORT: GPU4 never freed (${USED} MiB); nothing launched"; exit 1
fi

# ---- 3. DP-0 ep12 probe (pre-registered three-point ladder) -------------
log "running DP-0 ep12 probe on GPU4"
CUDA_VISIBLE_DEVICES=4 timeout 1800 "$PY" me_rssm/sanity/probe_prior_prediction.py \
  --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py \
  --checkpoint "$DP0_WD/epoch_12.pth" \
  --num-samples 128 --calibration-count 64 \
  --out docs/evidence/drop_pred_prior_prediction_ep12.json \
  > "$QDIR/dp0_ep12_probe.log" 2>&1
log "ep12 probe exit=$? out=docs/evidence/drop_pred_prior_prediction_ep12.json"

# ---- 4. Missing-Obs smoke (S0) ------------------------------------------
log "running missing-obs 100-iter smoke"
CUDA_VISIBLE_DEVICES=4 timeout 5400 "$PY" tools/train_vod_runtime.py \
  --config me_rssm/sanity/missing_obs_smoke_100iter.py \
  --work-dir "$SMOKE_WD" --seed 0 --deterministic --detect-anomaly off \
  --cfg-options data.workers_per_gpu=1 \
  > "$QDIR/missing_obs_smoke.log" 2>&1
SMOKE_RC=$?
log "smoke exit=$SMOKE_RC"
if [ "$SMOKE_RC" -ne 0 ]; then
  log "ABORT: smoke exit $SMOKE_RC; 12e screen NOT launched"; exit 1
fi

# Receipt + health gate (anomaly off, completed, blackout/drop stats present)
"$PY" - "$SMOKE_WD" <<'PYEOF' >> "$QLOG" 2>&1
import glob, json, sys
wd = sys.argv[1]
ok = True
rec = sorted(glob.glob(wd + '/runtime_receipts/*.json'))
if not rec:
    print('CHECK FAIL: no runtime receipt'); ok = False
else:
    d = json.load(open(rec[-1]))
    print('receipt:', {k: d.get(k) for k in
                       ('status', 'exit_code', 'detect_anomaly_effective')})
    if d.get('detect_anomaly_effective') is not False: ok = False
    if d.get('exit_code') not in (0, None) and d.get('status') != 'completed':
        ok = False
logs = sorted(glob.glob(wd + '/*.log.json'))
text = open(logs[-1]).read() if logs else ''
need = ('stat_obs_drop_frac', 'stat_blackout_frac', 'stat_innov_r2')
missing = [k for k in need if k not in text]
print('missing stats:', missing)
if missing: ok = False
rows = [json.loads(l) for l in text.splitlines() if l.strip()]
tr = [r for r in rows if r.get('mode') == 'train']
if not tr:
    print('CHECK FAIL: no train rows'); ok = False
else:
    last = tr[-1]
    for k in need:
        if k not in last: ok = False
    vals = {k: last.get(k) for k in need + ('loss', 'grad_norm')}
    print('last row:', vals)
    for k in ('loss', 'grad_norm'):
        v = last.get(k)
        if v is None or not (v == v) or v in (float('inf'), float('-inf')):
            print('CHECK FAIL: non-finite', k); ok = False
print('SMOKE_GATE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 3)
PYEOF
GATE_RC=$?
if [ "$GATE_RC" -ne 0 ]; then
  log "ABORT: smoke health gate failed (rc=$GATE_RC); 12e screen NOT launched"
  exit 1
fi

# ---- 5. launch the 12e screen under its watchdog -------------------------
USED=$(nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "${USED:-99999}" -ge 2000 ]; then
  log "ABORT: GPU4 occupied again (${USED} MiB) before launch"; exit 1
fi
log "launching missing-obs 12e watchdog"
setsid nohup bash me_rssm/sanity/watch_missing_obs_12e.sh \
  >> "$WD/watchdog.log" 2>&1 &
log "watchdog started pid=$!"
log "queue done"

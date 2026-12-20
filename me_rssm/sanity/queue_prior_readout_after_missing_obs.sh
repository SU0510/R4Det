#!/bin/bash
# One-shot GPU4 queue:
#   MO-1 finish -> MO-1 ep4/ep8/ep12 probes -> PPR 100-iter smoke
#   -> S0 health gate -> PPR 12e watchdog.
# PPR launch is aborted on smoke/GPU failures.  Probe failures are logged and
# preserved but do not block the independent PPR S0 check.
# Preregistrations: docs/missing_obs_prereg_20261026.md
#                   docs/predictive_prior_readout_prereg_20261027.md
set -u
REPO=/home/lurui/workspace/R4Det
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
MO_WD=/data/lurui/work_dirs/missing_obs_12e_screen_seed0_20261026
MO_CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_missing_obs.py
SMOKE_CFG=me_rssm/sanity/prior_readout_smoke_100iter.py
SMOKE_WD=/data/lurui/work_dirs/prior_readout_smoke_gpu4_20261027
PPR_WD=/data/lurui/work_dirs/prior_readout_12e_screen_seed0_20261027
QDIR=/data/lurui/work_dirs/prior_readout_queue_20261027
QLOG="$QDIR/queue.log"
mkdir -p "$QDIR" "$SMOKE_WD" "$PPR_WD" docs/evidence
cd "$REPO" || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$QLOG"; }
gpu4_used() {
  nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits \
    2>/dev/null | tr -d ' '
}

log "queue start (pid=$$); waiting for MO-1 ($MO_WD)"

# ---- 1. wait for MO-1 final checkpoint AND process exit -----------------
WAITED=0
while true; do
  if [ -f "$MO_WD/epoch_12.pth" ] \
     && ! pgrep -f "train_vod_runtime.py.*missing_obs" >/dev/null 2>&1; then
    log "MO-1 finished (epoch_12.pth present, no live proc)"
    break
  fi
  if grep -q "give up" "$MO_WD/watchdog.log" 2>/dev/null \
     && ! pgrep -f "train_vod_runtime.py.*missing_obs" >/dev/null 2>&1; then
    log "ABORT: MO-1 watchdog gave up before epoch_12.pth"; exit 1
  fi
  WAITED=$((WAITED + 1))
  if [ "$WAITED" -gt 432 ]; then
    log "ABORT: MO-1 not finished after ~36 h; nothing launched"
    exit 1
  fi
  sleep 300
done

# ---- 2. wait until GPU4 is actually free --------------------------------
for _ in $(seq 1 120); do
  USED=$(gpu4_used)
  if [ "${USED:-99999}" -lt 2000 ]; then
    log "GPU4 free (${USED} MiB)"
    break
  fi
  log "GPU4 still busy (${USED:-unknown} MiB), re-check in 2 min"
  sleep 120
done
USED=$(gpu4_used)
if [ "${USED:-99999}" -ge 2000 ]; then
  log "ABORT: GPU4 never freed (${USED:-unknown} MiB)"
  exit 1
fi

# ---- 3. close the MO-1 ep4/ep8/ep12 probe ladder ------------------------
PROBE_FAILS=0
for E in 4 8 12; do
  CKPT="$MO_WD/epoch_${E}.pth"
  OUT="docs/evidence/missing_obs_prior_prediction_ep${E}_20261027.json"
  if [ ! -f "$CKPT" ]; then
    log "MO-1 ep${E} probe skipped: checkpoint missing ($CKPT)"
    PROBE_FAILS=$((PROBE_FAILS + 1))
    continue
  fi
  log "running MO-1 ep${E} prior-prediction probe"
  CUDA_VISIBLE_DEVICES=4 timeout 1800 "$PY" \
    me_rssm/sanity/probe_prior_prediction.py \
    --config "$MO_CFG" \
    --checkpoint "$CKPT" \
    --num-samples 128 --calibration-count 64 --spatial-stride 8 \
    --out "$OUT" \
    > "$QDIR/mo_ep${E}_probe.log" 2>&1
  RC=$?
  log "MO-1 ep${E} probe exit=$RC out=$OUT"
  [ "$RC" -ne 0 ] && PROBE_FAILS=$((PROBE_FAILS + 1))
done
log "MO-1 probe failures=$PROBE_FAILS/3 (non-blocking for PPR S0)"

# ---- 4. PPR 100-iter smoke ---------------------------------------------
for _ in $(seq 1 30); do
  USED=$(gpu4_used)
  [ "${USED:-99999}" -lt 2000 ] && break
  log "waiting for probe GPU4 release (${USED:-unknown} MiB)"
  sleep 30
done
USED=$(gpu4_used)
if [ "${USED:-99999}" -ge 2000 ]; then
  log "ABORT: GPU4 busy before PPR smoke (${USED:-unknown} MiB)"
  exit 1
fi

log "running PPR 100-iter smoke"
CUDA_VISIBLE_DEVICES=4 timeout 5400 "$PY" tools/train_vod_runtime.py \
  --config "$SMOKE_CFG" \
  --work-dir "$SMOKE_WD" --seed 0 --deterministic --detect-anomaly off \
  --cfg-options data.workers_per_gpu=1 \
  > "$QDIR/prior_readout_smoke.log" 2>&1
SMOKE_RC=$?
log "PPR smoke exit=$SMOKE_RC"
if [ "$SMOKE_RC" -ne 0 ]; then
  log "ABORT: PPR smoke failed; 12e screen NOT launched"
  exit 1
fi

# Receipt + readout diagnostics + finite optimisation health gate.
"$PY" - "$SMOKE_WD" >> "$QLOG" 2>&1 <<'PYEOF'
import glob
import json
import math
import sys

wd = sys.argv[1]
ok = True
receipts = sorted(glob.glob(wd + '/runtime_receipts/*.json'))
if not receipts:
    print('CHECK FAIL: no runtime receipt')
    ok = False
else:
    receipt = json.load(open(receipts[-1]))
    print('receipt:', {k: receipt.get(k) for k in
                       ('status', 'exit_code', 'detect_anomaly_effective')})
    if receipt.get('status') != 'completed':
        print('CHECK FAIL: receipt status is not completed')
        ok = False
    if receipt.get('exit_code') not in (0, None):
        print('CHECK FAIL: receipt exit_code', receipt.get('exit_code'))
        ok = False
    if receipt.get('detect_anomaly_effective') is not False:
        print('CHECK FAIL: anomaly detection not disabled')
        ok = False

logs = sorted(glob.glob(wd + '/*.log.json'))
if not logs:
    print('CHECK FAIL: no log.json')
    raise SystemExit(3)
rows = [json.loads(line) for line in open(logs[-1]) if line.strip()]
train_rows = [row for row in rows if row.get('mode') == 'train']
if not train_rows:
    print('CHECK FAIL: no train rows')
    raise SystemExit(3)

last = train_rows[-1]
required = (
    'loss', 'grad_norm',
    'stat_prior_readout_raw_rms',
    'stat_prior_readout_residual_rms',
    'stat_prior_readout_feature_rms',
    'stat_prior_readout_ratio',
    'stat_prior_readout_floor_frac',
)
missing = [key for key in required if key not in last]
print('missing stats:', missing)
if missing:
    ok = False

values = {key: last.get(key) for key in required}
print('last PPR diagnostics:', values)
for key in required:
    value = last.get(key)
    if value is None or not math.isfinite(float(value)):
        print('CHECK FAIL: non-finite/missing', key)
        ok = False

if ok:
    raw_rms = float(last['stat_prior_readout_raw_rms'])
    residual_rms = float(last['stat_prior_readout_residual_rms'])
    feature_rms = float(last['stat_prior_readout_feature_rms'])
    ratio = float(last['stat_prior_readout_ratio'])
    floor_frac = float(last['stat_prior_readout_floor_frac'])
    if raw_rms <= 1e-8:
        print('CHECK FAIL: degenerate raw readout RMS')
        ok = False
    if abs(residual_rms - 0.05) > 1e-4:
        print('CHECK FAIL: residual RMS is not normalised to 0.05')
        ok = False
    if feature_rms <= 0.0:
        print('CHECK FAIL: non-positive feature RMS')
        ok = False
    if not (0.01 <= ratio <= 1.0):
        print('CHECK FAIL: uninformative residual/feature ratio', ratio)
        ok = False
    if floor_frac >= 0.5:
        print('CHECK FAIL: RMS floor active on >=50% samples')
        ok = False

print('PPR_SMOKE_GATE', 'PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 3)
PYEOF
GATE_RC=$?
if [ "$GATE_RC" -ne 0 ]; then
    log "ABORT: PPR smoke health gate failed (rc=$GATE_RC); screen NOT launched"
    exit 1
fi

# ---- 5. launch the PPR 12e screen under its watchdog --------------------
for _ in $(seq 1 30); do
  USED=$(gpu4_used)
  [ "${USED:-99999}" -lt 2000 ] && break
  log "waiting for smoke GPU4 release (${USED:-unknown} MiB)"
  sleep 30
done
USED=$(gpu4_used)
if [ "${USED:-99999}" -ge 2000 ]; then
  log "ABORT: GPU4 occupied before PPR launch (${USED:-unknown} MiB)"
  exit 1
fi
log "launching PPR 12e watchdog"
setsid nohup bash me_rssm/sanity/watch_prior_readout_12e.sh \
  >> "$PPR_WD/watchdog_launcher.log" 2>&1 &
log "PPR watchdog started pid=$!"
log "queue done"

#!/bin/bash
# One-shot GPU4 queue:
#   finish current KL-only balanced PPR 12e
#   -> run its frozen ep8/ep12 prediction probes + scale attribution
#   -> run KL-balanced PPR + next-frame predictor smoke/S0
#   -> launch the predictive 12e arm.
#
# Probe negative verdicts do not block this requested next arm.  Probe execution
# failures, missing checkpoints, smoke failures or GPU4 occupancy do block it.
set -uo pipefail

REPO=/home/lurui/workspace/R4Det
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
KL_WD=/data/lurui/work_dirs/balanced_prior_readout_12e_screen_seed0_20261028
KL_CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py
SMOKE_CFG=me_rssm/sanity/balanced_predictive_prior_readout_smoke_100iter.py
SMOKE_WD=/data/lurui/work_dirs/balanced_predictive_prior_readout_smoke_gpu4_20261029
NEW_WD=/data/lurui/work_dirs/balanced_predictive_prior_readout_12e_screen_seed0_20261029
QDIR=/data/lurui/work_dirs/balanced_predictive_prior_readout_queue_20261029
QLOG="$QDIR/queue.log"
LOCK="$QDIR/queue.lock"
mkdir -p "$QDIR" "$SMOKE_WD" "$NEW_WD" docs/evidence
cd "$REPO" || exit 1

exec 9>"$LOCK"
flock -n 9 || exit 0

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

if [ -f "$NEW_WD/LAUNCHED" ]; then
  log "ALREADY_LAUNCHED marker present; queue exiting"
  exit 0
fi
[ -f docs/balanced_predictive_prior_readout_prereg_20261029.md ] || {
  log "ABORT: predictive-PPR preregistration missing"; exit 1; }
[ -f configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout_nextpred.py ] || {
  log "ABORT: predictive-PPR config missing"; exit 1; }

sha256sum -c - >/dev/null 2>&1 <<'HASHES' || {
a617fd954e2b6e24791f59b5a7c219f91d4f862e0257fc392aaec6535121879a  me_rssm/balanced_predictive_prior_readout_rssm.py
17687a846423f77b4a99aa8bc0102da1050725530e6783ea218e239e878eaf0d  configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout_nextpred.py
ac6b4128fdaf562b4b9bf3f9455a54427eb2416fc9804eabb47c5136223c2fb3  me_rssm/sanity/balanced_predictive_prior_readout_smoke_100iter.py
4fd98162a2fad2c34253ed3f599f26383c80c2d5abf7382a2fca05f75c5b8f87  me_rssm/sanity/test_balanced_predictive_prior_readout_rssm.py
79a58fc3cc2c91c166dc2be13b1829b5114e193670f88a36e99c516312703395  me_rssm/sanity/watch_balanced_predictive_prior_readout_12e.sh
HASHES
  log "ABORT: frozen predictive-PPR source hash mismatch"; exit 1; }

gpu4_used() {
  nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader,nounits \
    2>/dev/null | tr -d ' '
}

wait_gpu_free() {
  local label=$1
  local used
  for _ in $(seq 1 120); do
    used=$(gpu4_used)
    if [ "${used:-99999}" -lt 2000 ]; then
      log "GPU4 free before ${label} (${used} MiB)"
      return 0
    fi
    log "GPU4 busy before ${label} (${used:-unknown} MiB); retry in 120s"
    sleep 120
  done
  used=$(gpu4_used)
  log "ABORT: GPU4 not free before ${label} (${used:-unknown} MiB)"
  return 1
}

valid_json() {
  "$PY" - "$1" <<'PY'
import json, sys
try:
    d=json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if isinstance(d, dict) and 'verdict' in d else 1)
PY
}

run_probe_pair() {
  local epoch=$1
  local ckpt="$KL_WD/epoch_${epoch}.pth"
  local pred_out="docs/evidence/balanced_kl_ppr_prior_prediction_ep${epoch}_20261029.json"
  local scale_out="docs/evidence/balanced_kl_ppr_scale_attribution_ep${epoch}_20261029.json"
  local attempt tmp rc
  if [ ! -f "$ckpt" ]; then
    log "ABORT: KL-only checkpoint missing: $ckpt"
    return 1
  fi

  if ! valid_json "$pred_out"; then
    rc=1
    for attempt in 1 2; do
      tmp="${pred_out}.tmp.$$"
      rm -f "$tmp"
      log "KL-only ep${epoch} prediction probe attempt ${attempt}/2"
      CUDA_VISIBLE_DEVICES=4 timeout 1800 "$PY" \
        me_rssm/sanity/probe_prior_prediction.py \
        --config "$KL_CFG" --checkpoint "$ckpt" \
        --num-samples 128 --calibration-count 64 --spatial-stride 8 \
        --out "$tmp" > "$QDIR/kl_ep${epoch}_prediction_probe.log" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ] && valid_json "$tmp"; then
        mv "$tmp" "$pred_out"
        rc=0
        break
      fi
      rm -f "$tmp"
      log "KL-only ep${epoch} prediction probe failed rc=$rc"
      sleep 20
    done
    if [ "$rc" -ne 0 ] || ! valid_json "$pred_out"; then
      log "ABORT: KL-only ep${epoch} prediction probe never completed"
      return 1
    fi
  else
    log "reuse valid KL-only ep${epoch} prediction probe: $pred_out"
  fi

  if ! valid_json "$scale_out"; then
    rc=1
    for attempt in 1 2; do
      tmp="${scale_out}.tmp.$$"
      rm -f "$tmp"
      log "KL-only ep${epoch} scale-attribution probe attempt ${attempt}/2"
      CUDA_VISIBLE_DEVICES=4 timeout 2400 "$PY" \
        me_rssm/sanity/probe_prior_scale_attribution.py \
        --config "$KL_CFG" --checkpoint "$ckpt" \
        --num-samples 128 --calibration-count 64 --spatial-stride 8 \
        --out "$tmp" > "$QDIR/kl_ep${epoch}_scale_attribution.log" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ] && valid_json "$tmp"; then
        mv "$tmp" "$scale_out"
        rc=0
        break
      fi
      rm -f "$tmp"
      log "KL-only ep${epoch} scale attribution failed rc=$rc"
      sleep 20
    done
    if [ "$rc" -ne 0 ] || ! valid_json "$scale_out"; then
      log "ABORT: KL-only ep${epoch} scale attribution never completed"
      return 1
    fi
  else
    log "reuse valid KL-only ep${epoch} scale attribution: $scale_out"
  fi
  return 0
}

log "queue start (pid=$$); waiting for KL-only balanced PPR 12e ($KL_WD)"
WAITED=0
while true; do
  if [ -f "$KL_WD/epoch_12.pth" ] \
     && ! pgrep -f "train_vod_runtime.py.*balanced_prior_readout" >/dev/null 2>&1; then
    log "KL-only balanced PPR finished (epoch_12.pth present, no live process)"
    break
  fi
  if grep -q "give up" "$KL_WD/watchdog.log" 2>/dev/null \
     && ! pgrep -f "train_vod_runtime.py.*balanced_prior_readout" >/dev/null 2>&1; then
    log "ABORT: KL-only watchdog gave up before epoch_12.pth"
    exit 1
  fi
  WAITED=$((WAITED + 1))
  if [ "$WAITED" -gt 432 ]; then
    log "ABORT: KL-only run not finished after ~36 h"
    exit 1
  fi
  sleep 300
done

wait_gpu_free "KL-only ep8/ep12 probes" || exit 1
run_probe_pair 8 || exit 1
run_probe_pair 12 || exit 1

wait_gpu_free "predictive PPR smoke" || exit 1
rm -rf "$SMOKE_WD"
mkdir -p "$SMOKE_WD"
log "running predictive PPR 100-iter smoke"
CUDA_VISIBLE_DEVICES=4 timeout 5400 "$PY" tools/train_vod_runtime.py \
  --config "$SMOKE_CFG" --work-dir "$SMOKE_WD" --seed 0 --deterministic \
  --detect-anomaly off --cfg-options data.workers_per_gpu=1 \
  > "$QDIR/predictive_ppr_smoke.log" 2>&1
SMOKE_RC=$?
log "smoke exit=$SMOKE_RC"
[ "$SMOKE_RC" -ne 0 ] && { log "ABORT: smoke failed"; exit 1; }

"$PY" - "$SMOKE_WD" >> "$QLOG" 2>&1 <<'PYEOF'
import glob, json, math, sys
wd = sys.argv[1]
ok = True
receipts = sorted(glob.glob(wd + '/runtime_receipts/*.json'))
if not receipts:
    print('CHECK FAIL: no runtime receipt'); ok = False
else:
    d = json.load(open(receipts[-1]))
    print('receipt:', {k: d.get(k) for k in
                       ('status', 'exit_code', 'detect_anomaly_effective')})
    if d.get('status') != 'completed': ok = False
    if d.get('exit_code') not in (0, None): ok = False
    if d.get('detect_anomaly_effective') is not False: ok = False

logs = sorted(glob.glob(wd + '/*.log.json'))
if not logs:
    print('CHECK FAIL: no log.json'); raise SystemExit(3)
rows = []
for line in open(logs[-1]):
    try: rows.append(json.loads(line))
    except Exception: pass
train = [r for r in rows if r.get('mode') == 'train']
if not train:
    print('CHECK FAIL: no train rows'); raise SystemExit(3)
last = train[-1]
required = (
    'loss', 'grad_norm', 'loss_rssm_latent', 'loss_rssm_recon',
    'stat_kl_dyn_mean', 'stat_kl_rep_mean', 'stat_pred_loss',
    'stat_prior_readout_raw_rms', 'stat_prior_readout_residual_rms',
    'stat_prior_readout_feature_rms', 'stat_prior_readout_ratio',
    'stat_prior_readout_floor_frac',
)
missing = [k for k in required if k not in last]
print('missing stats:', missing)
if missing: ok = False
for key in required:
    value = last.get(key)
    if value is None or not math.isfinite(float(value)):
        print('CHECK FAIL: missing/non-finite', key); ok = False
if ok:
    checks = {
        'residual_rms': float(last['stat_prior_readout_residual_rms']),
        'raw_rms': float(last['stat_prior_readout_raw_rms']),
        'feature_rms': float(last['stat_prior_readout_feature_rms']),
        'floor_frac': float(last['stat_prior_readout_floor_frac']),
        'pred_loss': float(last['stat_pred_loss']),
        'kl_dyn': float(last['stat_kl_dyn_mean']),
        'kl_rep': float(last['stat_kl_rep_mean']),
    }
    print('gate values:', checks)
    if abs(checks['residual_rms'] - 0.05) > 1e-4: ok = False
    if checks['raw_rms'] <= 1e-8: ok = False
    if checks['feature_rms'] <= 0.0: ok = False
    if checks['floor_frac'] >= 0.5: ok = False
    if checks['pred_loss'] <= 0.0: ok = False
    if checks['kl_dyn'] < 0.0 or checks['kl_rep'] < 0.0: ok = False
print('PREDICTIVE_PPR_SMOKE_GATE', 'PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 3)
PYEOF
GATE_RC=$?
[ "$GATE_RC" -ne 0 ] && { log "ABORT: smoke health gate failed rc=$GATE_RC"; exit 1; }

wait_gpu_free "predictive PPR 12e launch" || exit 1
if [ -f "$NEW_WD/LAUNCHED" ]; then
  log "ALREADY_LAUNCHED marker present; no duplicate launch"
  exit 0
fi
: > "$NEW_WD/LAUNCHED"
log "launching predictive PPR 12e watchdog"
setsid nohup bash me_rssm/sanity/watch_balanced_predictive_prior_readout_12e.sh \
  >> "$NEW_WD/watchdog_launcher.log" 2>&1 < /dev/null &
log "watchdog started pid=$!"
log "queue done"

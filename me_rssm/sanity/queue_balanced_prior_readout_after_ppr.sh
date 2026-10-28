#!/bin/bash
# One-shot GPU4 queue:
#   current PPR 12e finish
#   -> PPR ep8/ep12 frozen prediction probes + scale attribution
#   -> balance-v1 + PPR 100-iter smoke/S0 gate
#   -> balance-v1 + PPR 12e watchdog.
#
# Probe negative verdicts do NOT block the user-requested next arm.  Probe
# execution failures, missing checkpoints, smoke failures or GPU4 occupancy do
# block launch.  Preregistrations:
#   docs/predictive_prior_readout_prereg_20261027.md
#   docs/balanced_prior_readout_prereg_20261028.md
set -uo pipefail

REPO=/home/lurui/workspace/R4Det
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
PPR_WD=/data/lurui/work_dirs/prior_readout_12e_screen_seed0_20261027
PPR_CFG=configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py
SMOKE_CFG=me_rssm/sanity/balanced_prior_readout_smoke_100iter.py
SMOKE_WD=/data/lurui/work_dirs/balanced_prior_readout_smoke_gpu4_20261028
NEW_WD=/data/lurui/work_dirs/balanced_prior_readout_12e_screen_seed0_20261028
QDIR=/data/lurui/work_dirs/ppr_balanced_v1_queue_20261028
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
[ -f docs/balanced_prior_readout_prereg_20261028.md ] || {
  log "ABORT: balanced-PPR preregistration missing"; exit 1; }
[ -f configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py ] || {
  log "ABORT: balanced-PPR config missing"; exit 1; }

sha256sum -c - >/dev/null 2>&1 <<'HASHES' || {
8934e9157317409d9295acb591d2ca4b95b52474f1fd2beff6d591930835ddfe  me_rssm/balanced_prior_readout_rssm.py
dd3414ed5b738360533006bdd1728ae7744537cd34f45e708bf05482c9efac90  configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py
bfe975f2dd22fbed8b90ee7e010ffd5f02c64d4fef2f9a04b4cade07b1c60e50  me_rssm/sanity/balanced_prior_readout_smoke_100iter.py
16631a28f8d1a884f7fb81b6e51200cce75a88f6d7beb0b6b40fb1596a1879e9  me_rssm/sanity/test_balanced_prior_readout_rssm.py
8856de2e259574f3a1f493f9e2905f90531e5c982b9deac60164e11377c22580  me_rssm/sanity/watch_balanced_prior_readout_12e.sh
HASHES
  log "ABORT: frozen balanced-PPR source hash mismatch"; exit 1; }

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
p=sys.argv[1]
try:
    d=json.load(open(p))
except Exception:
    raise SystemExit(1)
if not isinstance(d, dict) or 'verdict' not in d:
    raise SystemExit(1)
raise SystemExit(0)
PY
}

run_probe_pair() {
  local epoch=$1
  local ckpt="$PPR_WD/epoch_${epoch}.pth"
  local pred_out="docs/evidence/ppr_prior_prediction_ep${epoch}_20261028.json"
  local scale_out="docs/evidence/ppr_prior_scale_attribution_ep${epoch}_20261028.json"
  local attempt tmp rc
  if [ ! -f "$ckpt" ]; then
    log "ABORT: PPR checkpoint missing: $ckpt"
    return 1
  fi

  if ! valid_json "$pred_out"; then
    rc=1
    for attempt in 1 2; do
      tmp="${pred_out}.tmp.$$"
      rm -f "$tmp"
      log "PPR ep${epoch} prediction probe attempt ${attempt}/2"
      CUDA_VISIBLE_DEVICES=4 timeout 1800 "$PY" \
        me_rssm/sanity/probe_prior_prediction.py \
        --config "$PPR_CFG" --checkpoint "$ckpt" \
        --num-samples 128 --calibration-count 64 --spatial-stride 8 \
        --out "$tmp" > "$QDIR/ppr_ep${epoch}_prediction_probe.log" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ] && valid_json "$tmp"; then
        mv "$tmp" "$pred_out"
        rc=0
        break
      fi
      rm -f "$tmp"
      log "PPR ep${epoch} prediction probe failed rc=$rc"
      sleep 20
    done
    if [ "$rc" -ne 0 ] || ! valid_json "$pred_out"; then
      log "ABORT: PPR ep${epoch} prediction probe never completed"
      return 1
    fi
  else
    log "reuse valid PPR ep${epoch} prediction probe: $pred_out"
  fi

  if ! valid_json "$scale_out"; then
    rc=1
    for attempt in 1 2; do
      tmp="${scale_out}.tmp.$$"
      rm -f "$tmp"
      log "PPR ep${epoch} scale-attribution probe attempt ${attempt}/2"
      CUDA_VISIBLE_DEVICES=4 timeout 2400 "$PY" \
        me_rssm/sanity/probe_prior_scale_attribution.py \
        --config "$PPR_CFG" --checkpoint "$ckpt" \
        --num-samples 128 --calibration-count 64 --spatial-stride 8 \
        --out "$tmp" > "$QDIR/ppr_ep${epoch}_scale_attribution.log" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ] && valid_json "$tmp"; then
        mv "$tmp" "$scale_out"
        rc=0
        break
      fi
      rm -f "$tmp"
      log "PPR ep${epoch} scale attribution failed rc=$rc"
      sleep 20
    done
    if [ "$rc" -ne 0 ] || ! valid_json "$scale_out"; then
      log "ABORT: PPR ep${epoch} scale attribution never completed"
      return 1
    fi
  else
    log "reuse valid PPR ep${epoch} scale attribution: $scale_out"
  fi
  return 0
}

log "queue start (pid=$$); waiting for PPR 12e ($PPR_WD)"
WAITED=0
while true; do
  if [ -f "$PPR_WD/epoch_12.pth" ] \
     && ! pgrep -f "train_vod_runtime.py.*prior_readout" >/dev/null 2>&1; then
    log "PPR finished (epoch_12.pth present, no live training process)"
    break
  fi
  if grep -q "give up" "$PPR_WD/watchdog.log" 2>/dev/null \
     && ! pgrep -f "train_vod_runtime.py.*prior_readout" >/dev/null 2>&1; then
    log "ABORT: PPR watchdog gave up before epoch_12.pth"
    exit 1
  fi
  WAITED=$((WAITED + 1))
  if [ "$WAITED" -gt 432 ]; then
    log "ABORT: PPR not finished after ~36 h"
    exit 1
  fi
  sleep 300
done

wait_gpu_free "PPR ep8/ep12 probes" || exit 1
run_probe_pair 8 || exit 1
run_probe_pair 12 || exit 1

"$PY" - docs/evidence \
  docs/evidence/ppr_prior_prediction_ep8_20261028.json \
  docs/evidence/ppr_prior_scale_attribution_ep8_20261028.json \
  docs/evidence/ppr_prior_prediction_ep12_20261028.json \
  docs/evidence/ppr_prior_scale_attribution_ep12_20261028.json \
  "$QDIR/ppr_probe_summary_20261028.json" <<'PY'
import json, os, sys
out = sys.argv[-1]
paths = sys.argv[2:-1]
summary = {'source': 'PPR 12e frozen ep8/ep12 probes', 'epochs': {}}
for path in paths:
    d = json.load(open(path))
    epoch = 'ep8' if '_ep8_' in os.path.basename(path) else 'ep12'
    row = summary['epochs'].setdefault(epoch, {})
    key = 'scale_attribution' if 'scale_attribution' in path else 'prediction'
    row[key] = {
        'path': path,
        'verdict': d.get('verdict'),
        'verdict_next_frame': d.get('verdict_next_frame'),
        'verdict_two_step': d.get('verdict_two_step'),
        'checkpoint': d.get('meta', {}).get('checkpoint'),
    }
json.dump(summary, open(out, 'w'), indent=2, sort_keys=True)
print(out)
PY
log "PPR probe summary written: $QDIR/ppr_probe_summary_20261028.json"

wait_gpu_free "balance-v1 + PPR smoke" || exit 1
rm -rf "$SMOKE_WD"
mkdir -p "$SMOKE_WD"
log "running balance-v1 + PPR 100-iter smoke"
CUDA_VISIBLE_DEVICES=4 timeout 5400 "$PY" tools/train_vod_runtime.py \
  --config "$SMOKE_CFG" --work-dir "$SMOKE_WD" --seed 0 --deterministic \
  --detect-anomaly off --cfg-options data.workers_per_gpu=1 \
  > "$QDIR/balanced_prior_readout_smoke.log" 2>&1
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
print('BALANCED_PPR_SMOKE_GATE', 'PASS' if ok else 'FAIL')
raise SystemExit(0 if ok else 3)
PYEOF
GATE_RC=$?
[ "$GATE_RC" -ne 0 ] && { log "ABORT: smoke health gate failed rc=$GATE_RC"; exit 1; }

wait_gpu_free "balance-v1 + PPR 12e launch" || exit 1
if [ -f "$NEW_WD/LAUNCHED" ]; then
  log "ALREADY_LAUNCHED marker present; no duplicate launch"
  exit 0
fi
: > "$NEW_WD/LAUNCHED"
log "launching balance-v1 + PPR 12e watchdog"
setsid nohup bash me_rssm/sanity/watch_balanced_prior_readout_12e.sh \
  >> "$NEW_WD/watchdog_launcher.log" 2>&1 < /dev/null &
log "watchdog started pid=$!"
log "queue done"

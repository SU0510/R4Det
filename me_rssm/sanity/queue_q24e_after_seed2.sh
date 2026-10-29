#!/usr/bin/env bash
# Cron-safe queue: launch the preregistered Q-integration 24e run only after the
# N3/BPTT0 seed2 baseline has completed cleanly and released GPU 5/6/7.
set -uo pipefail

ROOT=/home/lurui/workspace/R4Det
SEED2_WD=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028
Q_WD=/data/lurui/work_dirs/q_integration_matched24e_n3_bptt0_seed0_20261029_r2
RUNNER=$ROOT/me_rssm/sanity/run_q_integration_matched24e_seed0_20261028.sh
PREREG=$ROOT/docs/q_integration_matched24e_prereg_20261028.md
LOCK=/data/lurui/work_dirs/.queue_q24e_after_seed2.lock
LEDGER=$Q_WD/queue.log

mkdir -p "$Q_WD"
exec 9>"$LOCK"
flock -n 9 || exit 0
log() { echo "$(date -u +%FT%TZ) $*" >> "$LEDGER"; }

[[ -f "$PREREG" ]] || { log "ABORT prereg missing"; exit 1; }
[[ -x "$RUNNER" || -f "$RUNNER" ]] || { log "ABORT runner missing"; exit 1; }

if [[ -f "$Q_WD/LAUNCHED" ]]; then
  exit 0
fi

if pgrep -af 'matched24e_seed2_20261028' | grep -v -e queue_q24e_after_seed2.sh -e pgrep -q; then
  [[ -f "$Q_WD/WAITING" ]] || { : > "$Q_WD/WAITING"; log "WAITING seed2 process alive"; }
  exit 0
fi

python3 - "$SEED2_WD" <<'PY'
import glob, json, os, sys
wd=sys.argv[1]
if not os.path.isfile(os.path.join(wd,'epoch_24.pth')):
    raise SystemExit('missing epoch_24.pth')
vals=[]
for path in glob.glob(os.path.join(wd,'*.log.json')):
    with open(path) as f:
        for line in f:
            try: r=json.loads(line)
            except Exception: continue
            if r.get('mode')=='val': vals.append(int(r.get('epoch',0)))
if 24 not in vals:
    raise SystemExit('missing val epoch 24')
receipts=glob.glob(os.path.join(wd,'runtime_receipts','rank_*.json'))
if len(receipts)!=3:
    raise SystemExit('expected 3 receipts, got %d'%len(receipts))
for path in receipts:
    with open(path) as f: r=json.load(f)
    if r.get('status')!='completed' or r.get('exit_code')!=0 or r.get('detect_anomaly_effective') is not False:
        raise SystemExit('receipt not clean: %s'%path)
print('seed2 complete')
PY
rc=$?
if (( rc != 0 )); then
  log "WAITING seed2 incomplete (gate rc=$rc)"
  exit 0
fi

log "GATE OPEN seed2 complete; launching Q 24e"
: > "$Q_WD/LAUNCHED"
setsid nohup bash "$RUNNER" >> "$Q_WD/queue_launch.log" 2>&1 < /dev/null &
launcher=$!
echo "$launcher" > "$Q_WD/queue_launcher.pid"
sleep 15
if kill -0 "$launcher" 2>/dev/null; then
  log "LAUNCHED pid=$launcher"
else
  log "LAUNCH-FAILED pid=$launcher; inspect queue_launch.log"
fi
exit 0

#!/bin/bash
# fw watcher 2026-12-03 (main-thread takeover after subagent budget exhaustion)
# Duties (10-min loop, systemd transient unit, survives session close):
#   1. v2ac-18e health line (unit active + last logged loss finite)
#   2. G5 disp-shuffle probe: fires when a >=ep2 ckpt exists AND GPU6 free
#      (n3 finished); built-in smoke (1 batch) before full 20-batch run
#   3. n3-wbtree settlement draft: Peak-3/Best/curve when its unit exits
# Logs: /data/lurui/work_dirs/fw_watch_20261203.log
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
WS=/home/lurui/workspace/R4Det
V2AC_WD=/data/lurui/work_dirs/v2ac_18e_seed0_20261203
N3_WD=/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree
SNAP=/data/lurui/source/r4det_v2ac_20261203
EV=/home/lurui/workspace/R4Det/docs/evidence
WATCH_LOG=/data/lurui/work_dirs/fw_watch_20261203.log
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
export OMP_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
mkdir -p "$EV/v2ac_g5_20261203" "$EV/n3_settlement_20261203"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$WATCH_LOG"; }

gpu6_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
         -i "$GPU6_UUID" 2>/dev/null || echo 99999)
  [ "${used:-99999}" -lt 2000 ]
}

latest_ckpt() {
  ls -1 "$V2AC_WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1
}

v2ac_health() {
  local st
  st=$(systemctl --user is-active v2ac-18e 2>/dev/null || echo unknown)
  local last_loss
  last_loss=$("$PY" - "$V2AC_WD" <<'EOF'
import glob, json, sys
logs = sorted(glob.glob(sys.argv[1] + '/*.log.json'))
if not logs:
    print('nolog'); raise SystemExit
vals = []
for line in open(logs[-1]):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get('mode') == 'train' and 'loss' in d:
        vals.append(d['loss'])
print(f"{vals[-1]:.4f}" if vals and vals[-1] == vals[-1] else 'nonfinite')
EOF
)
  log "v2ac-health unit=$st last_loss=$last_loss ckpt=$(latest_ckpt || echo none)"
}

n3_settle() {
  [ -f "$EV/n3_settlement_20261203/.done" ] && return 0
  local st
  st=$(systemctl --user is-active fw-n3-wbtree-gpu6 2>/dev/null || echo inactive)
  [ "$st" = "active" ] && return 0
  "$PY" - "$N3_WD" "$EV/n3_settlement_20261203" <<'EOF'
import glob, json, sys, os
wd, ev = sys.argv[1], sys.argv[2]
logs = sorted(glob.glob(wd + '/*.log.json'))
vals = []
for lf in logs:
    for line in open(lf):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('mode') == 'val':
            m = d.get('pts_bbox/KITTI/Overall_3D_moderate')
            if m is not None:
                vals.append((d.get('epoch'), float(m)))
if not vals:
    json.dump(dict(error='no val entries found', work_dir=wd),
              open(os.path.join(ev, 'settlement.json'), 'w'), indent=2)
    raise SystemExit
top3 = sorted(vals, key=lambda t: (t[1], t[0]), reverse=True)[:3]
peak3 = sum(v for _, v in top3) / 3.0
best = max(vals, key=lambda t: (t[1], t[0]))
out = dict(schema='n3_settlement_v1', work_dir=wd,
           n_vals=len(vals), curve=[list(t) for t in vals],
           peak3_mean=round(peak3, 4), peak3_epochs=[e for e, _ in top3],
           best_val=best[1], best_epoch=best[0],
           note='auto-settlement draft by fw_watch_20261203; Peak-3 = '
                'top-3 equal-weight mean per unified criterion v2')
json.dump(out, open(os.path.join(ev, 'settlement.json'), 'w'),
          indent=2, sort_keys=True)
EOF
  touch "$EV/n3_settlement_20261203/.done"
  log "n3-settlement draft written"
}

n3_autopsy() {
  # fire the n3 terminal-state autopsy pipeline once, after settlement
  [ -f "$EV/n3_settlement_20261203/.done" ] || return 0
  [ -f "$EV/n3_autopsy_20261203/.launched" ] && return 0
  mkdir -p "$EV/n3_autopsy_20261203"
  touch "$EV/n3_autopsy_20261203/.launched"
  log "n3-autopsy pipeline launching (nohup, logs under n3_autopsy_20261203/)"
  nohup bash "$WS/tools/n3_autopsy_pipeline_20261203.sh" \
    >> "$EV/n3_autopsy_20261203/pipeline.log" 2>&1 &
}

g5_probe() {
  # per-epoch done flags (2026-12-04): early-epoch run is informational;
  # prereg final gate needs the ep18 ckpt -- re-run per new epoch, skip
  # epochs whose readings already exist
  local ckpt
  ckpt=$(latest_ckpt)
  # gate: need at least ep2 (first ckpt with a completed mechanism epoch)
  [ -n "$ckpt" ] || return 0
  local ep
  ep=$(basename "$ckpt" | sed 's/epoch_\([0-9]*\)\.pth/\1/')
  [ "$ep" -ge 2 ] 2>/dev/null || return 0
  [ -f "$EV/v2ac_g5_20261203/g5_readings_ep${ep}.json" ] && return 0
  gpu6_free || { log "g5-deferred: GPU6 busy (waiting for n3 to finish)"; return 0; }
  log "g5-start smoke epoch=$ep ckpt=$ckpt"
  (cd "$SNAP" && CUDA_VISIBLE_DEVICES="$GPU6_UUID" "$PY" \
    tools/probe_v2ac_disp_shuffle_20261203.py \
    --checkpoint "$ckpt" --batches 1 --max-scan 8 \
    --out "$EV/v2ac_g5_20261203/smoke_g5_ep${ep}.json") \
    >> "$WATCH_LOG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -s "$EV/v2ac_g5_20261203/smoke_g5_ep${ep}.json" ]; then
    log "g5-smoke FAILED rc=$rc (probe left unfinished, no flag; will retry next cycle)"
    return 0
  fi
  local n
  n=$("$PY" -c "import json;d=json.load(open('$EV/v2ac_g5_20261203/smoke_g5_ep${ep}.json'));print(d['n_disp_valid_batches'])" 2>/dev/null || echo 0)
  [ "$n" -ge 1 ] || { log "g5-smoke no disp-valid batch (scan too small); retry next cycle"; return 0; }
  log "g5-smoke ok (records=$n); running full probe"
  (cd "$SNAP" && CUDA_VISIBLE_DEVICES="$GPU6_UUID" "$PY" \
    tools/probe_v2ac_disp_shuffle_20261203.py \
    --checkpoint "$ckpt" --batches 20 --max-scan 400 \
    --out "$EV/v2ac_g5_20261203/g5_readings_ep${ep}.json") \
    >> "$WATCH_LOG" 2>&1 \
    && log "g5-full done epoch=$ep (per-epoch flag = readings file)" \
    || log "g5-full FAILED (will retry next cycle)"
}

log "watcher started (pid $$)"
while true; do
  v2ac_health
  n3_settle
  n3_autopsy
  g5_probe
  sleep 600
done

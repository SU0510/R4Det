#!/usr/bin/env bash
# Long-run status watcher for the formal 24e restart (section 104.20).
#
# Usage: watch_formal24e_status.sh <work_dir> <status_log> [pgid]
#
# Appends one compact line every 5 minutes and one extra line for every new
# validation record, plus any error/OOM/gate event.  Read-only: it never signals
# any process.  Safe to leave running; started with setsid so it survives the
# monitoring shell.
set -uo pipefail
WD=${1:?work_dir}
OUT=${2:?status_log}
PGID=${3:-}
mkdir -p "$(dirname "$OUT")"
K=pts_bbox/KITTI/Overall_3D_moderate
last_val=""
while true; do
  ts=$(date -u +%FT%TZ)
  if [ -f "$WD/train.log" ]; then
    last=$(grep -oE "Epoch \[[0-9]+\]\[[0-9]+/[0-9]+\]" "$WD/train.log" 2>/dev/null | tail -1)
    cls=$(grep -oE "loss_cls: [0-9.]+" "$WD/train.log" 2>/dev/null | tail -1 | awk '{print $2}')
    gn=$(grep -oE "grad_norm: [0-9.]+" "$WD/train.log" 2>/dev/null | tail -1 | awk '{print $2}')
    errs=$(grep -cE "Traceback|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)" "$WD/train.log" 2>/dev/null || echo 0)
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 2>/dev/null | paste -sd, -)
    alive="?"
    if [ -n "$PGID" ]; then
      if kill -0 -- "-$PGID" 2>/dev/null; then alive=yes; else alive=no; fi
    fi
    echo "$ts RUN $last cls=$cls gn=$gn gpu_mem=$mem errs=$errs ctrl_alive=$alive" >> "$OUT"
    # validation events
    val=$(python3 - "$WD" "$K" <<'PY' 2>/dev/null
import glob,json,os,sys
wd,k=sys.argv[1],sys.argv[2]
logs=sorted(glob.glob(os.path.join(wd,'*.log.json')),key=os.path.getmtime)
if not logs: raise SystemExit
rows=[json.loads(l) for l in open(logs[-1]) if l.strip()]
v=[r for r in rows if r.get('mode')=='val' and k in r]
if v:
    r=v[-1]
    print(f"{r['epoch']}:{r[k]:.4f}")
PY
)
    if [ -n "${val:-}" ] && [ "$val" != "$last_val" ]; then
      echo "$ts VAL $val" >> "$OUT"
      last_val="$val"
    fi
  else
    echo "$ts WAIT no-train-log-yet" >> "$OUT"
  fi
  sleep 300
done

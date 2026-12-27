#!/usr/bin/env bash
# Ep1-only single-variable isolation probes for the 104.15/104.18 collapse.
#
# Sequential, DDP3 on GPU 5/6/7, seed 0, deterministic, anomaly off.  Each probe
# starts from the standard inherited checkpoints/pretrained_tj4d.pth init, runs
# exactly one epoch (the 24-epoch schedule is NOT shortened, so the LR/KL phase
# of epoch 1 is identical to the real recipe), then is stopped as soon as its
# epoch-1 val record exists.
#
# Contract audit: me_rssm/sanity/gpmsf_ep1_probe_audit.py (fail-closed).
# This driver only ever signals its own setsid process group; it never touches
# another user's GPU processes, never edits training code and never restarts a
# failed run.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

ROOT=/data/lurui/work_dirs/gpmsf_ep1_probes
CFG_DIR=me_rssm/configs
PREFIX=TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_probe_ep1_
DRIVER_LOG="$ROOT/driver.log"
mkdir -p "$ROOT"

log() { echo "$(date -u +%FT%TZ) $*" >> "$DRIVER_LOG"; }

wait_gpu_idle() {
  for _ in $(seq 1 150); do
    if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
       python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  log "GPU 5/6/7 not idle after 300s"
  return 1
}

run_probe() {
  name=$1
  timeout_min=$2
  cfg="$CFG_DIR/${PREFIX}${name}.py"
  wd="$ROOT/$name"

  if find "$wd" -maxdepth 1 \( -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit 2>/dev/null | grep -q .; then
    log "SKIP $name: work dir not clean ($wd)"
    return 1
  fi
  mkdir -p "$wd"
  wait_gpu_idle
  git rev-parse HEAD > "$wd/source_commit.txt"
  sha256sum tools/train_vod_runtime.py tools/dist_train_runtime.sh "$cfg" > "$wd/runtime_source.sha256"

  start_utc="$(date -u +%FT%TZ)"
  start_s=$(date +%s)
  setsid bash tools/dist_train_runtime.sh "$cfg" 3 --detect-anomaly off \
    --seed 0 --deterministic --work-dir "$wd" \
    < /dev/null > "$wd/train.log" 2>&1 &
  child=$!
  log "START $name pgid=$child cfg=$cfg wd=$wd"
  reason=""
  while kill -0 "$child" 2>/dev/null; do
    if grep -Eqi "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)" "$wd/train.log"; then
      reason=exception
      break
    fi
    if python me_rssm/sanity/gpmsf_probe_watch.py val1 --work-dir "$wd" 2>/dev/null; then
      reason=ep1_done
      break
    fi
    now_s=$(date +%s)
    if [ $(( now_s - start_s )) -gt $(( timeout_min * 60 )) ]; then
      reason=timeout
      break
    fi
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
      --format=csv,noheader -i 5,6,7 >> "$wd/gpu_telemetry.csv"
    sleep 30
  done

  # Stop only this probe's own process group.
  kill -TERM -- "-$child" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$child" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$child" 2>/dev/null || true
  wait "$child" 2>/dev/null || true
  [ -n "$reason" ] || reason=exited
  stop_utc="$(date -u +%FT%TZ)"
  log "STOP $name reason=$reason start=$start_utc stop=$stop_utc"

  python me_rssm/sanity/gpmsf_probe_watch.py summary --work-dir "$wd" \
    --name "$name" --config "$cfg" --stop-reason "$reason" \
    --start-utc "$start_utc" --stop-utc "$stop_utc" \
    --out "$wd/probe_summary.json" > /dev/null
  log "SUMMARY $name $(python -c "import json;d=json.load(open('$wd/probe_summary.json'));print('ep1=%s reason=%s last=%s' % (d['ep1_overall_3d_moderate'], d['stop_reason'], d['last_train']))")"
  echo "=== $name reason=$reason ep1=$(python -c "import json;print(json.load(open('$wd/probe_summary.json'))['ep1_overall_3d_moderate'])")"
}

python me_rssm/sanity/gpmsf_ep1_probe_audit.py > "$ROOT/contract_audit.log" 2>&1 \
  || { log "CONTRACT AUDIT FAILED - aborting"; exit 1; }
log "contract audit PASS; starting probes"

run_probe bs2_active_bptt0 150 || true
run_probe bs2_active_bptt1 150 || true
run_probe bs2_dense_bptt0 240 || true

python - "$ROOT" <<'PY' >> "$DRIVER_LOG" 2>&1
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
out = {}
for summary in sorted(root.glob("*/probe_summary.json")):
    data = json.loads(summary.read_text())
    out[data["name"]] = {
        "ep1_overall_3d_moderate": data["ep1_overall_3d_moderate"],
        "ep1_overall_bev_moderate": (data["ep1_val"] or {}).get("overall_bev", {}).get("moderate") if data["ep1_val"] else None,
        "ep1_overall_2d_moderate": (data["ep1_val"] or {}).get("overall_2d", {}).get("moderate") if data["ep1_val"] else None,
        "stop_reason": data["stop_reason"],
        "last_train": data["last_train"],
        "references": data["references"],
    }
(root / "probes_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print("PROBES_COMBINED_SUMMARY", json.dumps(out, sort_keys=True))
PY
log "PROBES_DONE"
touch "$ROOT/PROBES_DONE"

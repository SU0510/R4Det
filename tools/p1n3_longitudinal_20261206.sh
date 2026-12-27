#!/bin/bash
# n3v3 终态探针 item 1: P1n3 纵向头健康 (ep8/ep14/ep18), 2026-12-06.
# ep8 capture 复用 fw_triage_20261206 已有 p1n3_n3v3_ep8_val.pt（同快照同协议同
# batch-size=2 全量 val）；ep14/ep18 先 2-batch smoke 再全量（AGENTS 规则 8）。
# 只读探针：GPU6 (UUID CVD)，快照盘 git 只读，不启动任何训练。
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
TOOL=/home/lurui/workspace/R4Det/tools/probe_fw_v1_autopsy_20261202.py
SNAP=/data/lurui/source/r4det_n3v3_20261204
CFG=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
WD=/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204
CAP=/data/lurui/work_dirs/n3v3_autopsy_20261206
EV=/home/lurui/workspace/R4Det/docs/evidence/n3v3_autopsy_20261206
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
export CUDA_VISIBLE_DEVICES="$GPU6_UUID"
mkdir -p "$CAP" "$EV"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/p1n3_longitudinal.log"; }
log "p1n3 longitudinal started (pid $$), GPU6 UUID locked"

run_one() {  # run_one <epoch>
  local ep=$1
  local ck="$WD/epoch_${ep}.pth"
  local smoke_pt="$CAP/p1n3_n3v3_ep${ep}_smoke.pt"
  local full_pt="$CAP/p1n3_n3v3_ep${ep}_val.pt"

  # smoke: validate the GPU forward + hooks + analyze chain (AGENTS rule 8)
  # with 2 batches.  NOTE: the val head is near-all-persistent (the ep8 FULL
  # 1019-batch capture holds only 473 negatives), so a dual-class AUC window
  # cannot be expected from a smoke; the gate is n_candidates>0 with a
  # defined reading JSON.  AUC quality is gated on the FULL analyze below.
  log "ep${ep} smoke capture begin (2 batches)"
  (cd "$SNAP" && timeout 3600 "$PY" -u "$TOOL" \
    --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
    --arm-config "$CFG" --ckpt "$ck" --device cuda \
    --out "$smoke_pt" --batches 2 --batch-size 2 --work-dir "$CAP") \
    > "$EV/p1n3_ep${ep}_smoke_capture.log" 2>&1
  [ -s "$smoke_pt" ] || { log "ep${ep} smoke capture FAILED"; return 1; }
  (cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
    --snapshot-root "$SNAP" --p1n3-capture "$smoke_pt" \
    --p1-out "$EV/p1n3_n3v3_ep${ep}_smoke_readings.json") \
    > "$EV/p1n3_ep${ep}_smoke_analyze.log" 2>&1
  "$PY" - "$EV/p1n3_n3v3_ep${ep}_smoke_readings.json" <<EOF || { log "ep${ep} smoke analyze FAILED (no candidates)"; return 1; }
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get('n_candidates', 0) > 0
EOF
  local auc
  auc=$("$PY" -c "import json;d=json.load(open('$EV/p1n3_n3v3_ep${ep}_smoke_readings.json'));print(d.get('auc_overall'))" 2>/dev/null || echo None)
  log "ep${ep} smoke OK (chain validated; smoke auc=$auc may be None on single-class window)"

  # full capture
  log "ep${ep} full capture begin"
  (cd "$SNAP" && timeout 10800 "$PY" -u "$TOOL" \
    --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
    --arm-config "$CFG" --ckpt "$ck" --device cuda \
    --out "$full_pt" --batch-size 2 --work-dir "$CAP") \
    > "$EV/p1n3_ep${ep}_capture.log" 2>&1
  [ -s "$full_pt" ] || { log "ep${ep} full capture FAILED"; return 1; }
  log "ep${ep} full capture done"

  # full analyze
  (cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
    --snapshot-root "$SNAP" --p1n3-capture "$full_pt" \
    --p1-out "$EV/p1n3_n3v3_ep${ep}_readings.json") \
    > "$EV/p1n3_ep${ep}_analyze.log" 2>&1
  "$PY" - "$EV/p1n3_n3v3_ep${ep}_readings.json" <<EOF && log "ep${ep} analyze OK" || { log "ep${ep} analyze FAILED"; return 1; }
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get('n_candidates', 0) > 0 and d.get('auc_overall') is not None
EOF
  return 0
}

# ep8: reuse the existing validated capture, re-analyze into this task's EV dir
if [ -s /data/lurui/work_dirs/fw_triage_20261206/p1n3_n3v3_ep8_val.pt ]; then
  (cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
    --snapshot-root "$SNAP" \
    --p1n3-capture /data/lurui/work_dirs/fw_triage_20261206/p1n3_n3v3_ep8_val.pt \
    --p1-out "$EV/p1n3_n3v3_ep8_readings.json") \
    > "$EV/p1n3_ep8_analyze.log" 2>&1 \
    && log "ep8 analyze OK (reused fw_triage capture)" \
    || log "ep8 analyze FAILED"
else
  run_one 8 || log "ep8 pipeline failed"
fi

run_one 14 || log "ep14 pipeline failed"
run_one 18 || log "ep18 pipeline failed"

log "p1n3 longitudinal finished"
touch "$EV/.p1n3_done"

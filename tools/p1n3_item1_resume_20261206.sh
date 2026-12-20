#!/bin/bash
# item1 续跑 (2026-12-06): ep14 capture 已落盘, 补 analyze + ep18 全链.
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

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/p1n3_longitudinal.log"; }

# ep14 analyze (capture already on disk)
(cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
  --snapshot-root "$SNAP" --p1n3-capture "$CAP/p1n3_n3v3_ep14_val.pt" \
  --p1-out "$EV/p1n3_n3v3_ep14_readings.json") \
  > "$EV/p1n3_ep14_analyze.log" 2>&1
"$PY" -c "import json;d=json.load(open('$EV/p1n3_n3v3_ep14_readings.json'));assert d.get('n_candidates',0)>0 and d.get('auc_overall') is not None" \
  && log "ep14 analyze OK" || { log "ep14 analyze FAILED"; touch "$EV/.p1n3_done"; exit 1; }

# ep18: smoke + full capture + analyze
ck="$WD/epoch_18.pth"
smoke_pt="$CAP/p1n3_n3v3_ep18_smoke.pt"
full_pt="$CAP/p1n3_n3v3_ep18_val.pt"
log "ep18 smoke capture begin (2 batches)"
(cd "$SNAP" && timeout 3600 "$PY" -u "$TOOL" \
  --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
  --arm-config "$CFG" --ckpt "$ck" --device cuda \
  --out "$smoke_pt" --batches 2 --batch-size 2 --work-dir "$CAP") \
  > "$EV/p1n3_ep18_smoke_capture.log" 2>&1
[ -s "$smoke_pt" ] || { log "ep18 smoke capture FAILED"; touch "$EV/.p1n3_done"; exit 1; }
(cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
  --snapshot-root "$SNAP" --p1n3-capture "$smoke_pt" \
  --p1-out "$EV/p1n3_n3v3_ep18_smoke_readings.json") \
  > "$EV/p1n3_ep18_smoke_analyze.log" 2>&1
"$PY" -c "import json;d=json.load(open('$EV/p1n3_n3v3_ep18_smoke_readings.json'));assert d.get('n_candidates',0)>0" \
  && log "ep18 smoke OK (chain validated)" || { log "ep18 smoke analyze FAILED"; touch "$EV/.p1n3_done"; exit 1; }

log "ep18 full capture begin"
(cd "$SNAP" && timeout 10800 "$PY" -u "$TOOL" \
  --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
  --arm-config "$CFG" --ckpt "$ck" --device cuda \
  --out "$full_pt" --batch-size 2 --work-dir "$CAP") \
  > "$EV/p1n3_ep18_capture.log" 2>&1
[ -s "$full_pt" ] || { log "ep18 full capture FAILED"; touch "$EV/.p1n3_done"; exit 1; }
log "ep18 full capture done"

(cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
  --snapshot-root "$SNAP" --p1n3-capture "$full_pt" \
  --p1-out "$EV/p1n3_n3v3_ep18_readings.json") \
  > "$EV/p1n3_ep18_analyze.log" 2>&1
"$PY" -c "import json;d=json.load(open('$EV/p1n3_n3v3_ep18_readings.json'));assert d.get('n_candidates',0)>0 and d.get('auc_overall') is not None" \
  && log "ep18 analyze OK" || log "ep18 analyze FAILED"

log "p1n3 longitudinal finished (continuation)"
touch "$EV/.p1n3_done"

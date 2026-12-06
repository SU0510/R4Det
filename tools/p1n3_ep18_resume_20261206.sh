#!/bin/bash
# item1 ep18 续跑 v2 (2026-12-06): smoke 已于 12:09:30 验证过链路; 全量+analyze+旗.
# 用 setsid 启动本脚本以脱离 wrapper 生命周期.
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
TOOL=/home/lurui/workspace/R4Det/tools/probe_fw_v1_autopsy_20261202.py
SNAP=/data/lurui/source/r4det_n3v3_20261204
CFG=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
WD=/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204
CAP=/data/lurui/work_dirs/n3v3_autopsy_20261206
EV=/home/lurui/workspace/R4Det/docs/evidence/n3v3_autopsy_20261206
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
export CUDA_VISIBLE_DEVICES=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/p1n3_longitudinal.log"; }
log "ep18 full capture begin (resume v2, detached)"
full_pt="$CAP/p1n3_n3v3_ep18_val.pt"
(cd "$SNAP" && timeout 10800 "$PY" -u "$TOOL" \
  --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
  --arm-config "$CFG" --ckpt "$WD/epoch_18.pth" --device cuda \
  --out "$full_pt" --batch-size 2 --work-dir "$CAP") \
  > "$EV/p1n3_ep18_capture.log" 2>&1
if [ ! -s "$full_pt" ]; then
  log "ep18 full capture FAILED"; touch "$EV/.p1n3_done"; exit 1
fi
log "ep18 full capture done"
(cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
  --snapshot-root "$SNAP" --p1n3-capture "$full_pt" \
  --p1-out "$EV/p1n3_n3v3_ep18_readings.json") \
  > "$EV/p1n3_ep18_analyze.log" 2>&1
"$PY" -c "import json;d=json.load(open('$EV/p1n3_n3v3_ep18_readings.json'));assert d.get('n_candidates',0)>0 and d.get('auc_overall') is not None" \
  && log "ep18 analyze OK" || log "ep18 analyze FAILED"
log "p1n3 longitudinal finished (resume v2)"
touch "$EV/.p1n3_done"

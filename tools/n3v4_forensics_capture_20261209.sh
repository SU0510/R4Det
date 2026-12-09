#!/bin/bash
# n3v4 提升空间取证: P-A/P-B/P-C capture 流水 (2026-12-09).
# 4 个 p1n3 capture, GPU6 UUID 锁定, 串行, 每项先 2-batch smoke (AGENTS 规则 8).
#   1. ep18 val 全量   2. ep12 val 全量   3. ep18 train 采样1000  4. ep12 train 采样1000
# 只读探针, 零训练; 快照盘 git 只读; capture .pt 落 work_dirs (>10MB 不入 git).
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
TOOL=/home/lurui/workspace/R4Det/tools/probe_fw_v1_autopsy_20261202.py
SNAP=/data/lurui/source/r4det_n3v4_20261206
CFG=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
WD18=/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206/epoch_18.pth
WD12=/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206/epoch_12.pth
CAP=/data/lurui/work_dirs/n3v4_forensics_20261209
EV=/home/lurui/workspace/R4Det/docs/evidence/n3v4_forensics_20261209
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
export CUDA_VISIBLE_DEVICES="$GPU6_UUID"
mkdir -p "$CAP" "$EV"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/capture_pipeline.log"; }
log "capture pipeline started (pid $$), GPU6 UUID locked"

run_one() {  # run_one <tag> <ckpt> <extra args...>
  local tag=$1; local ck=$2; shift 2
  local smoke_pt="$CAP/p1n3_n3v4_${tag}_smoke.pt"
  local full_pt="$CAP/p1n3_n3v4_${tag}.pt"
  if [ -s "$full_pt" ]; then log "$tag full already exists, skip"; return 0; fi
  log "$tag smoke capture begin"
  (cd "$SNAP" && timeout 3600 "$PY" -u "$TOOL" \
    --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
    --arm-config "$CFG" --ckpt "$ck" --device cuda \
    --out "$smoke_pt" --batches 2 --batch-size 2 --work-dir "$CAP" "$@") \
    > "$EV/cap_${tag}_smoke.log" 2>&1
  [ -s "$smoke_pt" ] || { log "$tag smoke FAILED"; return 1; }
  (cd "$SNAP" && timeout 1800 "$PY" -u "$TOOL" --mode analyze \
    --snapshot-root "$SNAP" --p1n3-capture "$smoke_pt" \
    --p1-out "$EV/p1n3_n3v4_${tag}_smoke_readings.json") \
    > "$EV/cap_${tag}_smoke_analyze.log" 2>&1
  /home/lurui/envs/miniforge3/envs/r4det/bin/python - "$EV/p1n3_n3v4_${tag}_smoke_readings.json" <<'XEOF' || { log "$tag smoke analyze FAILED"; return 1; }
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get('n_candidates', 0) > 0
XEOF
  log "$tag smoke OK"
  log "$tag full capture begin"
  (cd "$SNAP" && timeout 14400 "$PY" -u "$TOOL" \
    --mode capture --probe p1n3 --arm n3 --snapshot-root "$SNAP" \
    --arm-config "$CFG" --ckpt "$ck" --device cuda \
    --out "$full_pt" --batch-size 2 --work-dir "$CAP" "$@") \
    > "$EV/cap_${tag}_full.log" 2>&1
  [ -s "$full_pt" ] || { log "$tag full FAILED"; return 1; }
  log "$tag full done ($(du -m "$full_pt" | cut -f1)MB)"
  return 0
}

run_one ep18_val "$WD18" && log "item1 OK" || log "item1 FAILED"
run_one ep12_val "$WD12" && log "item2 OK" || log "item2 FAILED"
run_one ep18_train1000 "$WD18" --subset 1000 --subset-seed 0 \
  --train-ann "$SNAP/data/TJ4D/TJ4D_infos_train.pkl" \
  && log "item3 OK" || log "item3 FAILED"
run_one ep12_train1000 "$WD12" --subset 1000 --subset-seed 0 \
  --train-ann "$SNAP/data/TJ4D/TJ4D_infos_train.pkl" \
  && log "item4 OK" || log "item4 FAILED"
log "capture pipeline finished"

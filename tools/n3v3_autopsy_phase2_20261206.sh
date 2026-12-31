#!/bin/bash
# n3v3 终态探针 phase 2 (2026-12-06): items 2/3/4, GPU6 串行.
# 前置: 等 item 1 (.p1n3_done 旗) 完成; 全程 GPU6 UUID CVD; 每探针先 smoke.
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
TOOLDIR=/home/lurui/workspace/R4Det/tools
N3V3_SNAP=/data/lurui/source/r4det_n3v3_20261204
FWV1_SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
N3V3_CFG=$N3V3_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
DET_CFG=$N3V3_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py
FWV1_CFG=$FWV1_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py
N3V3_WD=/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204
DET_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128
FWV1_WD=/data/lurui/work_dirs/future_write_v1_18e_20261129
EV=/home/lurui/workspace/R4Det/docs/evidence/n3v3_autopsy_20261206
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
export CUDA_VISIBLE_DEVICES="$GPU6_UUID"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/phase2.log"; }

# ---- gate: item 1 done -------------------------------------------------------
i=0
until [ -f "$EV/.p1n3_done" ] || [ "$i" -ge 240 ]; do sleep 60; i=$((i+1)); done
[ -f "$EV/.p1n3_done" ] || { log "GATE FAILED: item1 not done after 240min"; exit 1; }
log "phase2 started (item1 done)"

# ---- item 2: G5-analog existence shuffle, n3v3 ep14/ep18 ---------------------
for ep in 14 18; do
  ck="$N3V3_WD/epoch_${ep}.pth"
  # smoke: 1 valid call scan window tiny (batches 2, max-scan 4)
  (cd "$N3V3_SNAP" && timeout 2400 "$PY" -u \
    "$TOOLDIR/probe_n3v3_exist_shuffle_20261206.py" \
    --config "$N3V3_CFG" --checkpoint "$ck" \
    --out "$EV/g5n3_ep${ep}_smoke.json" --batches 2 --max-scan 4) \
    > "$EV/g5n3_ep${ep}_smoke.log" 2>&1
  if "$PY" -c "import json;d=json.load(open('$EV/g5n3_ep${ep}_smoke.json'));assert d['n_valid_calls']>=1 or d['batches_scanned']>=1" 2>/dev/null; then
    log "g5n3 ep${ep} smoke OK"
    (cd "$N3V3_SNAP" && timeout 14400 "$PY" -u \
      "$TOOLDIR/probe_n3v3_exist_shuffle_20261206.py" \
      --config "$N3V3_CFG" --checkpoint "$ck" \
      --out "$EV/g5n3_n3v3_ep${ep}_readings.json" \
      --batches 20 --max-scan 400) \
      > "$EV/g5n3_ep${ep}_full.log" 2>&1 \
      && log "g5n3 ep${ep} full OK" || log "g5n3 ep${ep} full FAILED"
  else
    log "g5n3 ep${ep} smoke FAILED"
  fi
done

# ---- item 3: gradient cosine, n3v3 ep14/ep18 + fwv1 ep14/ep18 ----------------
for arm in n3v3 fwv1; do
  if [ "$arm" = n3v3 ]; then SNAP=$N3V3_SNAP; CFG=$N3V3_CFG; WD=$N3V3_WD;
  else SNAP=$FWV1_SNAP; CFG=$FWV1_CFG; WD=$FWV1_WD; fi
  for ep in 14 18; do
    ck="$WD/epoch_${ep}.pth"
    [ -f "$ck" ] || { log "grad $arm ep${ep}: ckpt missing, skip"; continue; }
    (cd "$SNAP" && timeout 3600 "$PY" -u \
      "$TOOLDIR/probe_n3v3_grad_cosine_20261206.py" \
      --snapshot-root "$SNAP" --config "$CFG" --checkpoint "$ck" \
      --out "$EV/grad_cosine_${arm}_ep${ep}_smoke.json" \
      --batches 2 --max-scan 4) \
      > "$EV/grad_${arm}_ep${ep}_smoke.log" 2>&1
    if "$PY" -c "import json;d=json.load(open('$EV/grad_cosine_${arm}_ep${ep}_smoke.json'));assert d['n_valid_batches']>=1" 2>/dev/null; then
      log "grad $arm ep${ep} smoke OK"
      (cd "$SNAP" && timeout 14400 "$PY" -u \
        "$TOOLDIR/probe_n3v3_grad_cosine_20261206.py" \
        --snapshot-root "$SNAP" --config "$CFG" --checkpoint "$ck" \
        --out "$EV/grad_cosine_${arm}_ep${ep}_readings.json" \
        --batches 20 --max-scan 60) \
        > "$EV/grad_${arm}_ep${ep}_full.log" 2>&1 \
        && log "grad $arm ep${ep} full OK" || log "grad $arm ep${ep} full FAILED"
    else
      log "grad $arm ep${ep} smoke FAILED"
    fi
  done
done

# ---- item 4: BEV state readout, n3v3 ep18 vs det ep18 ------------------------
for arm in n3v3 det; do
  if [ "$arm" = n3v3 ]; then CFG=$N3V3_CFG; ck=$N3V3_WD/epoch_18.pth;
  else CFG=$DET_CFG; ck=$DET_WD/epoch_18.pth; fi
  (cd "$N3V3_SNAP" && timeout 3600 "$PY" -u \
    "$TOOLDIR/probe_bev_state_readout_20261206.py" \
    --snapshot-root "$N3V3_SNAP" --config "$CFG" --checkpoint "$ck" \
    --out "$EV/bev_readout_${arm}_ep18_smoke.json" --smoke 6) \
    > "$EV/bev_${arm}_smoke.log" 2>&1
  if "$PY" -c "import json;d=json.load(open('$EV/bev_readout_${arm}_ep18_smoke.json'));assert d['n_frames']>=3" 2>/dev/null; then
    log "bev $arm smoke OK"
    (cd "$N3V3_SNAP" && timeout 14400 "$PY" -u \
      "$TOOLDIR/probe_bev_state_readout_20261206.py" \
      --snapshot-root "$N3V3_SNAP" --config "$CFG" --checkpoint "$ck" \
      --out "$EV/bev_readout_${arm}_ep18_readings.json" --frames 300) \
      > "$EV/bev_${arm}_full.log" 2>&1 \
      && log "bev $arm full OK" || log "bev $arm full FAILED"
  else
    log "bev $arm smoke FAILED"
  fi
done

log "phase2 finished"
touch "$EV/.phase2_done"

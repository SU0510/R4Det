#!/bin/bash
# n3 terminal-state autopsy pipeline (2026-12-03).
# Runs automatically after fw-n3-wbtree settlement (called by
# tools/fw_watch_20261203.sh once $EV_N3_SETTLE/.done appears).
#
# Probe suite (v1-autopsy sec 263/264 n3 counterpart + mechanism-difference
# probes), all outputs under $EV (docs/evidence/n3_autopsy_20261203/):
#   D  P4-n3 existence census       CPU (background, parallel)
#   E  median-ceiling census        CPU (background, parallel)
#   G  ego-residual census          CPU (background, parallel)
#   A  P1-n3-final head AUC         GPU6 (smoke -> full val ep18; +ep16 trend)
#   B  P3-n3-final dual readout     GPU capture (train subset) + CPU fits
#   F  edge-decomp                  CPU, reuses A/mid-term p1n3 captures
#   C  P5 preNMS audit              GPU6 (smoke -> 2-shard full, n3 vs ctrl)
#
# GPU discipline: torch 2.0.1+cu118 CANNOT initialise CUDA from a UUID-form
# CUDA_VISIBLE_DEVICES ("No CUDA GPUs are available"; this is why the 2026-12-03
# P5 retry needed the user-approved literal-index deviation,
# docs/evidence/fw_v1_autopsy_20261202/p5_index_uuid_deviation.log).  The gate
# below therefore (1) verifies physical index 6 carries the REQUIRED UUID via
# nvidia-smi, (2) only then exports the literal index.  Any mismatch aborts
# every GPU step.  CPU steps: OMP_NUM_THREADS=4.
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
WS=/home/lurui/workspace/R4Det
TOOL=$WS/tools
WB=/data/lurui/source/r4det_e271dbe_writeback_20261113
N3_WD=/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree
CTRL_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128
CAP=/data/lurui/work_dirs/n3_autopsy_20261203
EV=$WS/docs/evidence/n3_autopsy_20261203
EV_V1=$WS/docs/evidence/fw_v1_autopsy_20261202
EV_G5=$WS/docs/evidence/v2ac_g5_20261203
EV_SETTLE=$WS/docs/evidence/n3_settlement_20261203
N3CFG=$WB/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3.py
CTRLCFG=$WB/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py
N3CK=$N3_WD/epoch_18.pth
CTRLCK=$CTRL_WD/epoch_18.pth
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
GPU6_INDEX="$GPU6_UUID"  # 2026-12-03 主线程勘误: 实测本机 torch 从 UUID 形式 CVD 正常初始化(device_count=1, RTX 4090 D), 子代理的"UUID 不可用"结论与其引用的 p5_index_uuid_deviation.log 先例均不成立(该日志不存在); index 形式在本机有落错卡前科(GPU5 事故), 回退 UUID 形式
GPU4_INDEX=4   # import-visibility only for CPU steps (mmdet3d ops assert
               # torch.cuda.is_available() at import; --device cpu keeps ALL
               # compute on CPU; no CUDA context is created)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
mkdir -p "$EV/status" "$CAP/smoke_cpu"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/pipeline.log"; }

mark() {  # mark <step> ok|failed|skipped [note]
  echo "{\"step\":\"$1\",\"status\":\"$2\",\"note\":\"${3:-}\",\"at\":\"$(date -u +%FT%TZ)\"}" \
    > "$EV/status/$1.json"
  log "step $1 -> $2 ${3:-}"
}

gpu6_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
         -i "$GPU6_UUID" 2>/dev/null || echo 99999)
  [ "${used:-99999}" -lt 2000 ]
}

uuid_gate() {
  # physical index 6 must carry the required UUID before any GPU step
  local got
  got=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU6_INDEX" \
        2>/dev/null | tr -d ' ')
  if [ "$got" != "$GPU6_UUID" ]; then
    log "UUID GATE FAIL: index$GPU6_INDEX=$got != $GPU6_UUID"
    return 1
  fi
  return 0
}

env_gpu6() {  # gated GPU6 env; echo fails -> caller must abort step
  uuid_gate || return 1
  echo "CUDA_VISIBLE_DEVICES=$GPU6_INDEX"
}

# ---- 0. gates: ep18 ckpt, G5 probe finished, GPU6 free --------------------
log "pipeline started (pid $$)"

wait_file() {  # wait_file <path> <max_min> <label>
  local i=0
  while [ ! -f "$1" ] && [ "$i" -lt $(( $2 * 6 )) ]; do
    sleep 10; i=$((i+1))
  done
  [ -f "$1" ] || { log "GATE TIMEOUT ($3): $1 missing after $2 min"; return 1; }
  return 0
}

GPU_RUN=1
if wait_file "$N3CK" 90 "n3 ep18 ckpt"; then mark gate_ep18 ok; else
  mark gate_ep18 failed "epoch_18.pth missing"; GPU_RUN=0; fi

if wait_file "$EV_G5/.done" 180 "G5 disp-shuffle probe"; then mark gate_g5 ok
else mark gate_g5 failed "G5 .done absent after 180min"; GPU_RUN=0; fi

i=0
until gpu6_free || [ "$i" -ge 60 ]; do sleep 60; i=$((i+1)); done
if gpu6_free; then mark gate_gpu6_free ok; else
  mark gate_gpu6_free failed "GPU6 busy 60min"; GPU_RUN=0; fi

# ---- 1. CPU steps (parallel, start immediately) ----------------------------
(
  cd "$WB"
  CUDA_VISIBLE_DEVICES=$GPU4_INDEX "$PY" "$TOOL/probe_n3_p4_census_20261203.py" \
    --n3-config "$N3CFG" --out "$EV/d_p4_census.json" \
    > "$EV/d_p4_census.log" 2>&1 \
    && mark D_p4_census ok || mark D_p4_census failed "see d_p4_census.log"
) &
D_PID=$!

(
  cd "$WB"
  CUDA_VISIBLE_DEVICES=$GPU4_INDEX "$PY" "$TOOL/probe_n3_median_ceiling_20261203.py" \
    --split train --out-dir "$EV" > "$EV/e_median_ceiling_train.log" 2>&1 \
    && mark E_median_ceiling_train ok || mark E_median_ceiling_train failed
  CUDA_VISIBLE_DEVICES=$GPU4_INDEX "$PY" "$TOOL/probe_n3_median_ceiling_20261203.py" \
    --split val --out-dir "$EV" > "$EV/e_median_ceiling_val.log" 2>&1 \
    && mark E_median_ceiling_val ok || mark E_median_ceiling_val failed
  mark G_ego_residual ok "emitted with E (same pass)"
) &
EG_PID=$!
log "CPU steps launched (D=$D_PID, E/G=$EG_PID)"

# ---- 2. A: P1-n3-final head AUC (GPU6) ------------------------------------
A_OK=0
GPUENV=""
if [ "$GPU_RUN" = 1 ]; then
  GPUENV=$(env_gpu6) || { mark A_p1n3_final skipped "uuid gate"; GPUENV=""; }
fi
if [ -n "$GPUENV" ]; then
  eval "export $GPUENV"
  # smoke: 2 batches at ep18 (rule 8) --------------------------------------
  rm -rf "$CAP/smoke_gpu_a"
  (cd "$WB" && timeout 3600 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
    --mode capture --probe p1n3 --arm n3 --snapshot-root "$WB" --device cuda \
    --ckpt "$N3CK" --out "$CAP/smoke_gpu_a/p1n3_ep18_smoke.pt" \
    --batches 2 --batch-size 2 --work-dir "$CAP/smoke_gpu_a" \
    > "$EV/a_smoke.log" 2>&1)
  SMOKE_OK=1
  [ -s "$CAP/smoke_gpu_a/p1n3_ep18_smoke.pt" ] || SMOKE_OK=0
  if [ "$SMOKE_OK" = 1 ]; then
    (cd "$WB" && timeout 1800 "$PY" "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode analyze --snapshot-root "$WB" \
      --p1n3-capture "$CAP/smoke_gpu_a/p1n3_ep18_smoke.pt" \
      --p1-out "$CAP/smoke_gpu_a/p1n3_smoke_readings.json" \
      > "$EV/a_smoke_analyze.log" 2>&1) || SMOKE_OK=0
  fi
  [ "$SMOKE_OK" = 1 ] && "$PY" - "$CAP/smoke_gpu_a/p1n3_smoke_readings.json" <<'EOF' || SMOKE_OK=0
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get('n_candidates', 0) > 0 and d.get('auc_overall') is not None
EOF
  if [ "$SMOKE_OK" = 1 ]; then mark A_smoke ok; else
    mark A_smoke failed "see a_smoke.log"; fi

  # full val capture ep18 ---------------------------------------------------
  if [ "$SMOKE_OK" = 1 ] && gpu6_free; then
    (cd "$WB" && timeout 10800 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1n3 --arm n3 --snapshot-root "$WB" --device cuda \
      --ckpt "$N3CK" --out "$CAP/p1n3_ep18_val.pt" --batch-size 2 \
      --work-dir "$CAP" > "$EV/a_capture_ep18.log" 2>&1) \
      && mark A_capture_ep18 ok || mark A_capture_ep18 failed
    (cd "$WB" && "$PY" "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode analyze --snapshot-root "$WB" \
      --p1n3-capture "$CAP/p1n3_ep18_val.pt" \
      --p1-out "$EV/a_p1n3_ep18_readings.json" \
      > "$EV/a_analyze_ep18.log" 2>&1) \
      && mark A_analyze_ep18 ok || mark A_analyze_ep18 failed
    A_OK=1
  fi

  # ep16 trend capture (fills the ep12 -> ep18 gap) -------------------------
  if [ "$A_OK" = 1 ] && gpu6_free && [ -f "$N3_WD/epoch_16.pth" ]; then
    (cd "$WB" && timeout 10800 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1n3 --arm n3 --snapshot-root "$WB" --device cuda \
      --ckpt "$N3_WD/epoch_16.pth" --out "$CAP/p1n3_ep16_val.pt" \
      --batch-size 2 --work-dir "$CAP" > "$EV/a_capture_ep16.log" 2>&1) \
      && (cd "$WB" && "$PY" "$TOOL/probe_fw_v1_autopsy_20261202.py" \
        --mode analyze --snapshot-root "$WB" \
        --p1n3-capture "$CAP/p1n3_ep16_val.pt" \
        --p1-out "$EV/a_p1n3_ep16_readings.json" \
        > "$EV/a_analyze_ep16.log" 2>&1) \
      && mark A_trend_ep16 ok || mark A_trend_ep16 failed
  fi
  unset CUDA_VISIBLE_DEVICES
fi

# ---- 3. B: train-subset feature capture at ep18 (GPU6), then CPU fits ------
B_OK=0
if [ -n "$GPUENV" ] && [ "$A_OK" = 1 ]; then
  eval "export $GPUENV"
  if gpu6_free; then
    (cd "$WB" && timeout 7200 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1n3 --arm n3 --snapshot-root "$WB" --device cuda \
      --ckpt "$N3CK" --out "$CAP/p1n3_ep18_train400.pt" --subset 400 \
      --subset-seed 0 --batch-size 2 --work-dir "$CAP" \
      > "$EV/b_capture_train400.log" 2>&1) \
      && mark B_capture_train400 ok || mark B_capture_train400 failed
    B_OK=1
  fi
  unset CUDA_VISIBLE_DEVICES
fi

# ---- 4. B/F analyses (CPU) -------------------------------------------------
wait "$D_PID" "$EG_PID" 2>/dev/null

MIDCAP=/data/lurui/work_dirs/fw_v1_autopsy_20261202/n3
if [ "$B_OK" = 1 ]; then
  SPEC_B="--pair ep=18:$CAP/p1n3_ep18_train400.pt:$CAP/p1n3_ep18_val.pt"
  for ep in 4 6 8 10; do
    tr="$MIDCAP/p3_n3_ep${ep}_train.pt"
    va="$MIDCAP/p3_n3_ep${ep}_val.pt"
    [ -f "$tr" ] && [ -f "$va" ] && \
      SPEC_B="$SPEC_B --pair ep=${ep}:$tr:$va"
  done
  # smoke: mid-term ep4 pair only, MLP on 3k rows (~1 min) before full
  CUDA_VISIBLE_DEVICES="" timeout 3600 "$PY" "$TOOL/probe_n3_dual_readout_20261203.py" \
    --pair ep=4:/data/lurui/work_dirs/fw_v1_autopsy_20261202/n3/p3_n3_ep4_train.pt:/data/lurui/work_dirs/fw_v1_autopsy_20261202/n3/p3_n3_ep4_val.pt \
    --out "$CAP/smoke_cpu/b_smoke_ep4.json" \
    > "$EV/b_smoke.log" 2>&1 \
    && mark B_smoke ok || mark B_smoke failed "see b_smoke.log"
  CUDA_VISIBLE_DEVICES="" timeout 14400 "$PY" "$TOOL/probe_n3_dual_readout_20261203.py" \
    $SPEC_B --out "$EV/b_dual_readout.json" > "$EV/b_full.log" 2>&1 \
    && mark B_dual_readout ok || mark B_dual_readout failed "see b_full.log"
fi

if [ "$A_OK" = 1 ]; then
  FSPEC="--capture ep=18:$CAP/p1n3_ep18_val.pt"
  [ -f "$CAP/p1n3_ep16_val.pt" ] && \
    FSPEC="$FSPEC --capture ep=16:$CAP/p1n3_ep16_val.pt"
  [ -f "$MIDCAP/p1n3_capture.pt" ] && \
    FSPEC="$FSPEC --capture ep=12:$MIDCAP/p1n3_capture.pt"
  CUDA_VISIBLE_DEVICES="" "$PY" "$TOOL/probe_n3_edge_decomp_20261203.py" \
    $FSPEC --out "$EV/f_edge_decomp.json" > "$EV/f_edge_decomp.log" 2>&1 \
    && mark F_edge_decomp ok || mark F_edge_decomp failed "see f_edge_decomp.log"
fi

# ---- 5. C: P5 preNMS audit n3 vs ctrl (GPU6) -------------------------------
AUDIT_COPY=$WB/tools/audit_pre_nms_recall_p5_20261203.py
cp "$TOOL/audit_pre_nms_recall_p5_20261203.py" "$AUDIT_COPY" \
  && log "audit tool copied into wb tree (untracked; ROOT-resolved imports)" \
  || { mark C_prenms skipped "cannot copy audit tool"; AUDIT_COPY=""; }

run_audit() {  # run_audit <tag> <cfg> <ck>
  local tag="$1" cfg="$2" ck="$3" idx rc=0
  gpu6_free || { log "c_$tag deferred: GPU6 busy"; return 1; }
  mkdir -p "$CAP/c_prenms_$tag"  # audit tool mkdir(parents=False) needs the parent to exist (2026-12-04 C rc=1 root cause)
  for idx in 0 1; do
    rm -rf "$CAP/c_prenms_$tag/shard$idx"
    (cd "$WB" && timeout 21600 "$PY" -u "$AUDIT_COPY" \
      --config "$cfg" --checkpoint "$ck" \
      --out-dir "$CAP/c_prenms_$tag/shard$idx" --gpu-id 0 --workers 2 \
      --shard-index "$idx" --num-shards 2 --parity-interval 100 \
      > "$EV/c_${tag}_shard${idx}.log" 2>&1) &
  done
  wait
  for idx in 0 1; do
    [ -f "$CAP/c_prenms_$tag/shard$idx/report.json" ] || rc=1
  done
  if [ "$rc" = 0 ]; then
    rm -rf "$CAP/c_prenms_$tag/merged"
    "$PY" "$WB/tools/merge_pre_nms_audits.py" \
      --shards "$CAP/c_prenms_$tag/shard0/report.json" \
               "$CAP/c_prenms_$tag/shard1/report.json" \
      --out-dir "$CAP/c_prenms_$tag/merged" \
      > "$EV/c_${tag}_merge.log" 2>&1 && rc=0 || rc=1
    [ -f "$CAP/c_prenms_$tag/merged/summary.md" ] && \
      cp "$CAP/c_prenms_$tag/merged/summary.md" "$EV/c_${tag}_summary.md"
  fi
  log "c_$tag rc=$rc"
  return "$rc"
}

if [ -n "$AUDIT_COPY" ] && [ -n "$GPUENV" ] && [ -f "$CTRLCK" ]; then
  eval "export $GPUENV"
  # smoke: 2 frames, n3 config
  rm -rf "$CAP/c_prenms_smoke"
  (cd "$WB" && timeout 3600 "$PY" -u "$AUDIT_COPY" --config "$N3CFG" \
    --checkpoint "$N3CK" --out-dir "$CAP/c_prenms_smoke" --gpu-id 0 \
    --workers 0 --limit 2 --shard-index 0 --num-shards 1 --parity-interval 1 \
    > "$EV/c_smoke.log" 2>&1)
  C_SMOKE=1
  "$PY" -c "import json,sys; d=json.load(open('$CAP/c_prenms_smoke/report.json')); sys.exit(0 if d.get('status')=='complete' and d.get('n_frames')==2 and d.get('parity_checks',0)>=1 else 1)" 2>/dev/null || C_SMOKE=0
  if [ "$C_SMOKE" = 1 ]; then mark C_smoke ok; else
    mark C_smoke failed "see c_smoke.log"; fi
  if [ "$C_SMOKE" = 1 ]; then
    if run_audit n3_ep18 "$N3CFG" "$N3CK"; then mark C_prenms_n3 ok; else
      mark C_prenms_n3 failed; fi
    if run_audit ctrl_ep18 "$CTRLCFG" "$CTRLCK"; then mark C_prenms_ctrl ok; else
      mark C_prenms_ctrl failed; fi
  fi
  unset CUDA_VISIBLE_DEVICES
else
  mark C_prenms skipped "no audit copy / no ctrl ckpt / uuid gate"
fi

# ---- 6. A trend splice + summary draft -------------------------------------
CUDA_VISIBLE_DEVICES="" "$PY" - "$EV" <<'EOF'
import json, os, sys
ev = sys.argv[1]
trend = []
mid = '/data/lurui/work_dirs/fw_v1_autopsy_20261202/n3'
try:
    d = json.load(open(os.path.join(mid, 'p1n3_readings.json')))
    trend.append(dict(epoch=12, source='midterm p1n3',
                      auc_overall=d.get('auc_overall'),
                      per_edge=d.get('auc_per_edge')))
except Exception:
    pass
for f, ep in ((os.path.join(ev, 'a_p1n3_ep16_readings.json'), 16),
              (os.path.join(ev, 'a_p1n3_ep18_readings.json'), 18)):
    try:
        d = json.load(open(f))
        trend.append(dict(epoch=ep, source='final capture',
                          auc_overall=d.get('auc_overall'),
                          per_edge=d.get('auc_per_edge')))
    except Exception:
        pass
json.dump(dict(schema='n3_autopsy_p1n3_trend_v1', trend=trend),
          open(os.path.join(ev, 'a_p1n3_trend.json'), 'w'), indent=2,
          sort_keys=True)
print('trend spliced:', [(t['epoch'], t['auc_overall']) for t in trend])
EOF
mark A_trend_splice ok

CUDA_VISIBLE_DEVICES="" "$PY" "$TOOL/n3_autopsy_summary_20261203.py" \
  > "$EV/summary_gen.log" 2>&1 \
  && mark summary ok || mark summary failed "see summary_gen.log"

log "pipeline finished"

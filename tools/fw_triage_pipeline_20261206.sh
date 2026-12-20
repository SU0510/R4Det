#!/bin/bash
# fw-line triage pipeline (2026-12-06): v2ac 分诊探针 + n3v3 中期门补账.
# 编排-only（零新探针逻辑），全部复用已验证工具：
#   探针1 G5 disp 因果门 @ v2ac ep18 : tools/probe_v2ac_disp_shuffle_20261203.py
#          （ep4/ep6 已跑过，ratio 1.10；从 v2ac 快照根运行；ep18 全量读数写到
#           canonical G5 序列目录 v2ac_g5_20261203/g5_readings_ep18.json，
#           同时使 fw_watch_20261203.sh 的 GPU6 G5 触发按既有 per-epoch 旗跳过）
#   探针2 存在性头 AUC @ v2ac ep18   : tools/probe_fw_v1_autopsy_20261202.py
#          --probe p1（v2ac 头 = v1 存在性语义 + disp 分支；capture 记录头自己的
#           监督标签，语义无关）；调用模式照抄 n3_autopsy_pipeline_20261203.sh
#   探针3 n3v3 ep8 存在性 AUC（中期门 0.65）: 同工具 --probe p1n3（双边 capture，
#          analyze 用 capture 里的头监督标签算 AUC）；标签已是存在性语义，
#          输出 JSON 注明 label_semantics=existence(v3)
# 顺序: 等 v2ac-18e inactive 且 GPU5(显存<2GB) -> ep18 ckpt 落盘 ->
#       smoke 段(G5 b1/scan8; p1 capture b2; p1n3 capture b2) ->
#       全量段(探针1->2->3) -> status/summary JSON -> .done 旗.
# 每步失败不阻断后续（记 failed 继续）；smoke 失败的步骤跳过全量并记原因。
# 快照盘 git 只读；CVD 用物理 GPU5 UUID（本机实测 UUID 形式可用）。
set -u
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
WS=/home/lurui/workspace/R4Det
TOOL=$WS/tools
V2AC_SNAP=/data/lurui/source/r4det_v2ac_20261203
N3V3_SNAP=/data/lurui/source/r4det_n3v3_20261204
V2AC_CFG=$V2AC_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write_v2ac.py
N3V3_CFG=$N3V3_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
V2AC_WD=/data/lurui/work_dirs/v2ac_18e_seed0_20261203
N3V3_WD=/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204
V2AC_CK=$V2AC_WD/epoch_18.pth
N3V3_CK=$N3V3_WD/epoch_8.pth
CAP=/data/lurui/work_dirs/fw_triage_20261206
EV=$WS/docs/evidence/fw_triage_20261206
EV_G5=$WS/docs/evidence/v2ac_g5_20261203   # canonical G5 序列（ep4/ep6 在此）
UNIT=v2ac-18e.service
GPU5_UUID=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
mkdir -p "$EV/status" "$CAP/smoke_g5" "$CAP/smoke_p1" "$CAP/smoke_p1n3"

log() { echo "[$(date -u +%FT%TZ)] $*" >> "$EV/pipeline.log"; }

mark() {  # mark <step> ok|failed|skipped [note]
  echo "{\"step\":\"$1\",\"status\":\"$2\",\"note\":\"${3:-}\",\"at\":\"$(date -u +%FT%TZ)\"}" \
    > "$EV/status/$1.json"
  log "step $1 -> $2 ${3:-}"
}

gpu5_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
         -i "$GPU5_UUID" 2>/dev/null || echo 99999)
  [ "${used:-99999}" -lt 2000 ]
}

wait_file() {  # wait_file <path> <max_min> <label>
  local i=0
  while [ ! -f "$1" ] && [ "$i" -lt $(( $2 * 6 )) ]; do
    sleep 10; i=$((i+1))
  done
  [ -f "$1" ] || { log "GATE TIMEOUT ($3): $1 missing after $2 min"; return 1; }
  return 0
}

auc_ok() {  # auc_ok <readings.json>  (n_candidates>0 且 auc_overall 非空)
  "$PY" - "$1" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get('n_candidates', 0) > 0 and d.get('auc_overall') is not None
EOF
}

GPU_RUN=1
log "pipeline started (pid $$)"

# ---- 0. gates: v2ac-18e inactive -> GPU5 free -> ep18 ckpt ------------------
i=0
until [ "$(systemctl --user is-active "$UNIT" 2>/dev/null)" = "inactive" ] \
      || [ "$i" -ge 720 ]; do sleep 60; i=$((i+1)); done
if [ "$(systemctl --user is-active "$UNIT" 2>/dev/null)" = "inactive" ]; then
  mark gate_v2ac_inactive ok
else
  mark gate_v2ac_inactive failed "unit still active after 720min"; GPU_RUN=0
fi

i=0
until gpu5_free || [ "$i" -ge 360 ]; do sleep 60; i=$((i+1)); done
if gpu5_free; then mark gate_gpu5_free ok; else
  mark gate_gpu5_free failed "GPU5 mem>=2GB for 360min"; GPU_RUN=0; fi

if [ "$GPU_RUN" = 1 ]; then
  if wait_file "$V2AC_CK" 120 "v2ac ep18 ckpt"; then mark gate_ep18_ckpt ok
  else mark gate_ep18_ckpt failed "epoch_18.pth missing"; GPU_RUN=0; fi
else
  mark gate_ep18_ckpt skipped "upstream gate failed"
fi

# ---- 1. smoke 段 -------------------------------------------------------------
S_G5=0; S_P1=0; S_P1N3=0
if [ "$GPU_RUN" = 1 ]; then
  export CUDA_VISIBLE_DEVICES="$GPU5_UUID"

  # S1: G5 smoke（ep18 ckpt, 1 batch / scan 8）
  if [ -f "$V2AC_CK" ] && [ -f "$V2AC_CFG" ]; then
    (cd "$V2AC_SNAP" && PYTHONPATH="$V2AC_SNAP:${PYTHONPATH:-}" timeout 1800 "$PY" -u \
      tools/probe_v2ac_disp_shuffle_20261203.py \
      --checkpoint "$V2AC_CK" --batches 1 --max-scan 8 \
      --out "$CAP/smoke_g5/g5_smoke_ep18.json") \
      > "$EV/s1_g5_smoke.log" 2>&1
    n=$("$PY" -c "import json;d=json.load(open('$CAP/smoke_g5/g5_smoke_ep18.json'));print(d['n_disp_valid_batches'])" 2>/dev/null || echo 0)
    [ "$n" -ge 1 ] && { mark S1_g5_smoke ok; S_G5=1; } || \
      mark S1_g5_smoke failed "n_disp_valid_batches=$n (see s1_g5_smoke.log)"
  else
    mark S1_g5_smoke skipped "v2ac ckpt/config missing on disk"
  fi

  # S2: p1(v2ac) smoke（capture 2 batches + analyze + AUC 断言）
  if [ -f "$V2AC_CK" ] && [ -f "$V2AC_CFG" ]; then
    (cd "$V2AC_SNAP" && timeout 3600 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1 --arm v1 --snapshot-root "$V2AC_SNAP" \
      --arm-config "$V2AC_CFG" --ckpt "$V2AC_CK" --device cuda \
      --out "$CAP/smoke_p1/p1_v2ac_ep18_smoke.pt" --batches 2 --batch-size 2 \
      --work-dir "$CAP/smoke_p1") > "$EV/s2_p1_smoke.log" 2>&1
    if [ -s "$CAP/smoke_p1/p1_v2ac_ep18_smoke.pt" ]; then
      (cd "$V2AC_SNAP" && PYTHONPATH="$V2AC_SNAP:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" timeout 1800 "$PY" \
        "$TOOL/probe_fw_v1_autopsy_20261202.py" --mode analyze \
        --snapshot-root "$V2AC_SNAP" \
        --p1-capture "$CAP/smoke_p1/p1_v2ac_ep18_smoke.pt" \
        --p1-out "$CAP/smoke_p1/p1_v2ac_ep18_smoke_readings.json") \
        > "$EV/s2_p1_smoke_analyze.log" 2>&1 \
        && auc_ok "$CAP/smoke_p1/p1_v2ac_ep18_smoke_readings.json" \
        && { mark S2_p1_smoke ok; S_P1=1; } || \
        mark S2_p1_smoke failed "analyze/assert (see s2_p1_smoke*.log)"
    else
      mark S2_p1_smoke failed "no capture .pt (see s2_p1_smoke.log)"
    fi
  else
    mark S2_p1_smoke skipped "v2ac ckpt/config missing on disk"
  fi

  # S3: p1n3(n3v3 ep8) smoke（capture 2 batches + analyze + AUC 断言）
  if [ -f "$N3V3_CK" ] && [ -f "$N3V3_CFG" ]; then
    (cd "$N3V3_SNAP" && timeout 3600 "$PY" -u "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1n3 --arm n3 --snapshot-root "$N3V3_SNAP" \
      --arm-config "$N3V3_CFG" --ckpt "$N3V3_CK" --device cuda \
      --out "$CAP/smoke_p1n3/p1n3_n3v3_ep8_smoke.pt" --batches 2 --batch-size 2 \
      --work-dir "$CAP/smoke_p1n3") > "$EV/s3_p1n3_smoke.log" 2>&1
    if [ -s "$CAP/smoke_p1n3/p1n3_n3v3_ep8_smoke.pt" ]; then
      (cd "$N3V3_SNAP" && PYTHONPATH="$N3V3_SNAP:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" timeout 1800 "$PY" \
        "$TOOL/probe_fw_v1_autopsy_20261202.py" --mode analyze \
        --snapshot-root "$N3V3_SNAP" \
        --p1n3-capture "$CAP/smoke_p1n3/p1n3_n3v3_ep8_smoke.pt" \
        --p1-out "$CAP/smoke_p1n3/p1n3_n3v3_ep8_smoke_readings.json") \
        > "$EV/s3_p1n3_smoke_analyze.log" 2>&1 \
        && auc_ok "$CAP/smoke_p1n3/p1n3_n3v3_ep8_smoke_readings.json" \
        && { mark S3_p1n3_smoke ok; S_P1N3=1; } || \
        mark S3_p1n3_smoke failed "analyze/assert (see s3_p1n3_smoke*.log)"
    else
      mark S3_p1n3_smoke failed "no capture .pt (see s3_p1n3_smoke.log)"
    fi
  else
    mark S3_p1n3_smoke skipped "n3v3 ckpt/config missing on disk"
  fi
  unset CUDA_VISIBLE_DEVICES
else
  mark S1_g5_smoke skipped "gate failed"
  mark S2_p1_smoke skipped "gate failed"
  mark S3_p1n3_smoke skipped "gate failed"
fi

# ---- 2. 全量段: 探针1 -> 2 -> 3 ----------------------------------------------
# F1: G5 disp 因果门 @ v2ac ep18（--batches 20 --max-scan 400）
if [ "$GPU_RUN" = 1 ] && [ "$S_G5" = 1 ]; then
  if [ -f "$V2AC_CK" ] && [ -f "$V2AC_CFG" ]; then
    (cd "$V2AC_SNAP" && CUDA_VISIBLE_DEVICES="$GPU5_UUID" timeout 14400 "$PY" -u \
      tools/probe_v2ac_disp_shuffle_20261203.py \
      --checkpoint "$V2AC_CK" --batches 20 --max-scan 400 \
      --out "$EV_G5/g5_readings_ep18.json") > "$EV/f1_g5_full.log" 2>&1 \
      && cp "$EV_G5/g5_readings_ep18.json" "$EV/g5_readings_ep18.json" \
      && mark F1_g5_ep18 ok \
      || mark F1_g5_ep18 failed "see f1_g5_full.log"
  else
    mark F1_g5_ep18 skipped "v2ac ckpt/config missing on disk"
  fi
else
  mark F1_g5_ep18 skipped "gate/smoke not ok"
fi

# F2: 存在性头 AUC @ v2ac ep18（p1 全量 val capture + analyze）
if [ "$GPU_RUN" = 1 ] && [ "$S_P1" = 1 ]; then
  if [ -f "$V2AC_CK" ] && [ -f "$V2AC_CFG" ]; then
    (cd "$V2AC_SNAP" && CUDA_VISIBLE_DEVICES="$GPU5_UUID" timeout 10800 "$PY" -u \
      "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1 --arm v1 --snapshot-root "$V2AC_SNAP" \
      --arm-config "$V2AC_CFG" --ckpt "$V2AC_CK" --device cuda \
      --out "$CAP/p1_v2ac_ep18_val.pt" --batch-size 2 \
      --work-dir "$CAP") > "$EV/f2_p1_capture_ep18.log" 2>&1 \
      && mark F2_p1_capture ok || mark F2_p1_capture failed "see f2_p1_capture_ep18.log"
    if [ -s "$CAP/p1_v2ac_ep18_val.pt" ]; then
      (cd "$V2AC_SNAP" && PYTHONPATH="$V2AC_SNAP:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="$GPU5_UUID" timeout 3600 "$PY" \
        "$TOOL/probe_fw_v1_autopsy_20261202.py" --mode analyze \
        --snapshot-root "$V2AC_SNAP" \
        --p1-capture "$CAP/p1_v2ac_ep18_val.pt" \
        --p1-out "$EV/p1_v2ac_ep18_readings.json") \
        > "$EV/f2_p1_analyze_ep18.log" 2>&1 \
        && mark F2_p1_analyze ok || mark F2_p1_analyze failed "see f2_p1_analyze_ep18.log"
    else
      mark F2_p1_analyze skipped "no capture .pt"
    fi
  else
    mark F2_p1_capture skipped "v2ac ckpt/config missing on disk"
    mark F2_p1_analyze skipped "v2ac ckpt/config missing on disk"
  fi
else
  mark F2_p1_capture skipped "gate/smoke not ok"
  mark F2_p1_analyze skipped "gate/smoke not ok"
fi

# F3: n3v3 ep8 存在性 AUC（p1n3 全量 val capture + analyze + 语义注记）
if [ "$GPU_RUN" = 1 ] && [ "$S_P1N3" = 1 ]; then
  if [ -f "$N3V3_CK" ] && [ -f "$N3V3_CFG" ]; then
    (cd "$N3V3_SNAP" && CUDA_VISIBLE_DEVICES="$GPU5_UUID" timeout 10800 "$PY" -u \
      "$TOOL/probe_fw_v1_autopsy_20261202.py" \
      --mode capture --probe p1n3 --arm n3 --snapshot-root "$N3V3_SNAP" \
      --arm-config "$N3V3_CFG" --ckpt "$N3V3_CK" --device cuda \
      --out "$CAP/p1n3_n3v3_ep8_val.pt" --batch-size 2 \
      --work-dir "$CAP") > "$EV/f3_p1n3_capture_ep8.log" 2>&1 \
      && mark F3_p1n3_capture ok || mark F3_p1n3_capture failed "see f3_p1n3_capture_ep8.log"
    if [ -s "$CAP/p1n3_n3v3_ep8_val.pt" ]; then
      (cd "$N3V3_SNAP" && PYTHONPATH="$N3V3_SNAP:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="$GPU5_UUID" timeout 3600 "$PY" \
        "$TOOL/probe_fw_v1_autopsy_20261202.py" --mode analyze \
        --snapshot-root "$N3V3_SNAP" \
        --p1n3-capture "$CAP/p1n3_n3v3_ep8_val.pt" \
        --p1-out "$EV/p1n3_n3v3_ep8_readings.json") \
        > "$EV/f3_p1n3_analyze_ep8.log" 2>&1 \
        && mark F3_p1n3_analyze ok || mark F3_p1n3_analyze failed "see f3_p1n3_analyze_ep8.log"
      if [ -s "$EV/p1n3_n3v3_ep8_readings.json" ]; then
        PYTHONPATH="$N3V3_SNAP:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="" "$PY" - "$EV/p1n3_n3v3_ep8_readings.json" <<'EOF' \
          && mark F3_label_annotation ok || mark F3_label_annotation failed
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d['label_semantics'] = 'existence(v3)'
d['label_note'] = ('n3v3 labels are already existence semantics (n3 median '
                   'split removed); AUC computed from the head supervision '
                   'labels recorded in the capture, valid for existence.')
json.dump(d, open(p, 'w'), indent=2)
print('annotated', p)
EOF
      else
        mark F3_label_annotation skipped "no readings json"
      fi
    else
      mark F3_p1n3_analyze skipped "no capture .pt"
      mark F3_label_annotation skipped "no readings json"
    fi
  else
    mark F3_p1n3_capture skipped "n3v3 ckpt/config missing on disk"
    mark F3_p1n3_analyze skipped "n3v3 ckpt/config missing on disk"
    mark F3_label_annotation skipped "n3v3 ckpt/config missing on disk"
  fi
else
  mark F3_p1n3_capture skipped "gate/smoke not ok"
  mark F3_p1n3_analyze skipped "gate/smoke not ok"
  mark F3_label_annotation skipped "gate/smoke not ok"
fi

# ---- 3. summary.json + .done 旗 ----------------------------------------------
CUDA_VISIBLE_DEVICES="" "$PY" - "$EV" <<'EOF'
import glob, json, os, sys, time
ev = sys.argv[1]
steps = {}
for f in sorted(glob.glob(os.path.join(ev, 'status', '*.json'))):
    d = json.load(open(f))
    steps[d['step']] = d['status']
artifacts = {
    'g5_ep18_full': 'docs/evidence/v2ac_g5_20261203/g5_readings_ep18.json',
    'p1_v2ac_ep18_readings': 'docs/evidence/fw_triage_20261206/p1_v2ac_ep18_readings.json',
    'p1n3_n3v3_ep8_readings': 'docs/evidence/fw_triage_20261206/p1n3_n3v3_ep8_readings.json',
    'pipeline_log': 'docs/evidence/fw_triage_20261206/pipeline.log',
}
summary = dict(
    schema='fw_triage_pipeline_summary_v1',
    generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    pipeline='tools/fw_triage_pipeline_20261206.sh',
    steps=steps, artifacts=artifacts,
    n_failed=sum(1 for v in steps.values() if v == 'failed'),
    n_skipped=sum(1 for v in steps.values() if v == 'skipped'),
)
json.dump(summary, open(os.path.join(ev, 'summary.json'), 'w'), indent=2)
print(json.dumps(summary['steps'], indent=2))
EOF
touch "$EV/.done"
log "pipeline finished (.done written)"

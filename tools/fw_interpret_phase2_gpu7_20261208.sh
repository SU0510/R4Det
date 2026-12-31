#!/bin/bash
# tools/fw_interpret_phase2_gpu7_20261208.sh
#
# GPU7 二阶段解读探针管线（接力 tools/fw_interpret_gpu7_20261208.sh 基础管线）。
# 触发方式：主线程在基础管线完成后手动执行（阻塞式，无自动触发、无等待器）。
#
# 二阶段清单（每项回答的问题）：
#   P1  h2 逐边 AUC 纵向：对运行时存在的全部 h2 偶数 ckpt（有效性 = 文件
#       > 500MB）各跑 full val capture+analyze —— 回答"头健康随训练是升是
#       降、E2 是否在向 0.884 几何上界漂（捷径化）"。判据：E1 AUC >= 0.70
#       门；E2 贴 0.884（>= 0.87）记 near_bound_shortcut_warning（报告，
#       不判停）。
#   P2  h2 existence shuffle 因果门：对最新偶数 ckpt 跑批级目标置换
#       （aligned vs shuffled write loss 比，模板
#       tools/probe_n3v3_exist_shuffle_20261206.py，适配 h2 same_target
#       双边与 **kw 透传；split=train）—— 回答"头在用状态信号还是纯几何
#       复读"（AUC 0.884 对照的因果级补充）。
#   P3  n3v4 逐 epoch 振幅纵向：对运行时存在的 n3v4 {14,16,18} 全部 ckpt
#       各跑 bev_readout，与 n3v3 同 epoch ckpt（ep14/16/18 都在盘）配对、
#       det ep18 终点参照 —— 回答"BN 闭合后 h 振幅 -6.6% 指纹是否消失、
#       随训练是否保持"。
#   P4  n3v4 骨架复验：对 n3v4 最新 ckpt 跑一次穷尽状态审计
#       （probe_stateful_audit，W1/W2 双窗，~10 分钟）—— 回答"修复版骨架
#       在真实权重态下是否仍零漂移"（此前复审用旧 ckpt，终段权重再验）。
#   P5  【明确不做】（后续会话勿当遗漏）：
#         - 读取侧探针（section 274/275 已关闭）；
#         - disp/direction 通道探针（已判死）；
#         - h3 臂任何内容（臂不存在）；
#         - 部署池 dump（C11 线归属另一议题）；
#         - 基础管线已交付解读之外的新内容（本脚本只做上列四项）。
#
# 触发前置（脚本自检，不满足则退出码 3）：
#   1) GPU7（UUID 形式）memory.used < 1000 MiB 连续 3 次（间隔 120s）；
#   2) c3-gpu7.service 与 c3-ep18resume-gpu7.service 均非 active/activating；
#   3) 基础管线 summary.json 存在且 schema = fw_interpret_gpu7_summary_v1。
# ckpt 选择：运行时枚举存在集；【有效性 = 文件 > 500MB】（2026-12-08 教训：
# h2 曾产生 0-byte epoch_12.pth 残骸——崩溃重启序列的截断产物，existence-only
# 枚举会选中并崩；已按规则 5 走 manifest 删除，见
# docs/evidence/cleanup_manifest_20261208_phase2_stale/）。
# 先 smoke 后全量（AGENTS 规则 8）：每个探针先 GPU 单批/小批 smoke 门
# （h2 AUC 1 批 + 断言门；shuffle 2 个双类调用；bev --smoke 2；audit 1 批），
# smoke 过了才进对应全量步。备制期已做 CPU smoke（零 GPU，两探针各 1-2 批，
# 证据 docs/evidence/fw_interpret_20261208/phase2/smoke_*.json）。
# 磁盘门：每个重步骤前读 /data 可用量，要求 >= max(5G, 预估产物 x3)；
# 不足则该步标 skipped_disk 并记原因，不静默。
# FailFast：每步在 `set -e` 子壳执行；失败标 failed 不中断【独立】步骤；
# 退出码 2 = 磁盘门 skipped。结束写 summary.json
# （schema fw_interpret_phase2_summary_v1）+ >10MB 产物 manifest。
# 产物：readings/日志落 docs/evidence/fw_interpret_20261208/phase2/；
# capture .pt（>10MB）落 /data/lurui/work_dirs/fw_interpret_phase2_20261208/
# 不入 git（summary 时登记 manifest）。
# 纪律对账（AGENTS.md）：OMP=4、TMPDIR=/data/lurui/tmp、GPU7 只用 UUID 形式
# CVD、快照 git 只读、时间戳一律 UTC+8。
# 复跑说明：基础管线已对"当时最新 h2 偶数 ckpt + n3v4 ep14/最大"跑过一轮
# AUC/振幅；本脚本的 P1/P3 对更大 ckpt 集自足重跑（ckpt 集可能已增长，
# 且 phase2 需同口径自成序列），重复属有意设计。

set -uo pipefail

PYTHON=/home/lurui/envs/miniforge3/envs/r4det/bin/python
GPU7_UUID=GPU-a29849fe-add2-351c-878e-b6b103bb091e
C3_UNITS="c3-gpu7.service c3-ep18resume-gpu7.service"
CKPT_MIN_BYTES=524288000   # 500 MB: below this an epoch_*.pth is a truncated artifact

WS=/home/lurui/workspace/R4Det
EVID_BASE=$WS/docs/evidence/fw_interpret_20261208
BASE_SUMMARY=$EVID_BASE/summary.json
EVID=$EVID_BASE/phase2
LOGD=$EVID/logs
WORK=/data/lurui/work_dirs/fw_interpret_phase2_20261208
STATUS=$WORK/status

H2_SNAP=/data/lurui/source/r4det_h2_20261206
H2_CFG=$H2_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write_h2.py
H2_WD=/data/lurui/work_dirs/horizon_h2_18e_seed0_20261206
H2_AUC_PROBE=$WS/tools/probe_h2_auc_20261208.py
H2_SHUFFLE_PROBE=$WS/tools/probe_h2_exist_shuffle_20261208.py

N3V4_SNAP=/data/lurui/source/r4det_n3v4_20261206
N3V4_FW_CFG=$N3V4_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
N3V4_DET_CFG=$N3V4_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py
N3V4_WD=/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206
BEV_PROBE=$N3V4_SNAP/tools/probe_bev_state_readout_20261206.py
AUDIT_PROBE=$N3V4_SNAP/tools/probe_stateful_audit_20261206.py

N3V3_SNAP=/data/lurui/source/r4det_n3v3_20261204
N3V3_CFG=$N3V3_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
N3V3_WD=/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204

DET_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TMPDIR=/data/lurui/tmp

mkdir -p "$LOGD" "$WORK" "$STATUS"

now8() { TZ=Asia/Shanghai date '+%F %T %z'; }
log() { echo "[$(now8)] $*" | tee -a "$LOGD/pipeline.log"; }
mark() { # mark <step> <status>
    echo "$2 $(now8)" >> "$STATUS/$1.txt"
}
step_status() {
    [ -f "$STATUS/$1.txt" ] && awk '{print $1}' "$STATUS/$1.txt" | tail -1
}

# /data available GB
data_avail_g() { df -BG --output=avail /data | tail -1 | tr -dc '0-9'; }
# disk_gate <need_gb> -> 0 ok / 1 insufficient (logs the reason)
disk_gate() {
    local need=$1 avail
    avail=$(data_avail_g)
    if [ "${avail:-0}" -lt "$need" ]; then
        log "DISK GATE: /data avail ${avail:-unreadable}G < required ${need}G"
        return 1
    fi
    log "disk gate ok: /data avail ${avail}G >= ${need}G"
    return 0
}

# ckpt_ok <path> -> 0 iff exists AND size >= CKPT_MIN_BYTES
ckpt_ok() {
    [ -f "$1" ] || return 1
    [ "$(stat -c %s "$1")" -ge "$CKPT_MIN_BYTES" ] || return 1
    return 0
}

# ---------------------------------------------------------------------------
# preflight (phase2 preconditions)
# ---------------------------------------------------------------------------

s_preflight() (
    set -e
    local f
    for f in "$H2_SNAP" "$N3V4_SNAP" "$N3V3_SNAP" "$H2_AUC_PROBE" \
             "$H2_SHUFFLE_PROBE" "$BEV_PROBE" "$AUDIT_PROBE" \
             "$H2_CFG" "$N3V4_FW_CFG" "$N3V4_DET_CFG" "$N3V3_CFG"; do
        [ -e "$f" ] || { echo "preflight missing: $f"; exit 1; }
    done
    for f in "$H2_SNAP" "$N3V4_SNAP" "$N3V3_SNAP"; do
        if [ -d "$f/.git" ]; then echo "snapshot has .git: $f"; exit 1; fi
    done
    # base pipeline must have completed (its summary.json present, right schema)
    [ -f "$BASE_SUMMARY" ] || { echo "base pipeline summary missing: $BASE_SUMMARY (run fw_interpret_gpu7_20261208.sh first)"; exit 1; }
    grep -q 'fw_interpret_gpu7_summary_v1' "$BASE_SUMMARY" || \
        { echo "base summary schema mismatch in $BASE_SUMMARY"; exit 1; }
    # bev/audit probe copies in the n3v4 snapshot must match the main repo
    "$PYTHON" - "$WS" "$N3V4_SNAP" <<'PYEOF'
import hashlib, sys
ws, snap = sys.argv[1], sys.argv[2]
for name in ('probe_stateful_audit_20261206.py',
             'probe_bev_state_readout_20261206.py'):
    a = open(f'{ws}/tools/{name}', 'rb').read()
    b = open(f'{snap}/tools/{name}', 'rb').read()
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest(), \
        f'probe copy drift: {name}'
print('probe-copy hashes OK')
PYEOF
    echo "base summary present, schema OK"
    for f in "$N3V3_WD"/epoch_14.pth "$N3V3_WD"/epoch_16.pth \
             "$N3V3_WD"/epoch_18.pth; do
        ckpt_ok "$f" || echo "WARNING: n3v3 pairing anchor missing/undersized: $f"
    done
    echo "preflight OK"
)

# ---------------------------------------------------------------------------
# GPU7 free check (3 consecutive, 120s apart, both C3 units double-confirm)
# ---------------------------------------------------------------------------

s_wait_gpu7() (
    set -e
    consecutive=0
    while true; do
        mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
              -i "$GPU7_UUID" | tr -d ' ') || mem=999999
        units_ok=1
        for u in $C3_UNITS; do
            st=$(systemctl --user is-active "$u" 2>/dev/null || true)
            if [ "$st" = active ] || [ "$st" = activating ]; then
                units_ok=0
            fi
        done
        if [ "${mem:-999999}" -lt 1000 ] && [ "$units_ok" = 1 ]; then
            consecutive=$((consecutive + 1))
        else
            consecutive=0
        fi
        log "gpu7 check: mem=${mem:-unreadable}MiB units_ok=$units_ok consecutive_ok=$consecutive/3"
        if [ "$consecutive" -ge 3 ]; then return 0; fi
        sleep 120
    done
)

# ---------------------------------------------------------------------------
# ckpt selection (runtime enumeration + SIZE validation; results in $WORK)
# ---------------------------------------------------------------------------

select_ckpts() {  # MAIN shell (results persist via files in $WORK)
    local ep f
    # P1: every EXISTING + VALID h2 even ckpt (ascending); latest = max
    : > "$WORK/h2_epochs.txt"
    for ep in 2 4 6 8 10 12 14 16 18; do
        f=$H2_WD/epoch_${ep}.pth
        if ckpt_ok "$f"; then
            echo "$ep" >> "$WORK/h2_epochs.txt"
        elif [ -f "$f" ]; then
            log "WARNING: h2 epoch_${ep}.pth exists but undersized/truncated -> excluded ($(stat -c %s "$f") bytes)"
        fi
    done
    [ -s "$WORK/h2_epochs.txt" ] || { log "FATAL: no valid h2 even ckpt"; return 1; }
    tail -1 "$WORK/h2_epochs.txt" > "$WORK/h2_latest.txt"
    # P3: n3v4 {14,16,18} existing + valid
    : > "$WORK/n3v4_epochs.txt"
    for ep in 14 16 18; do
        f=$N3V4_WD/epoch_${ep}.pth
        if ckpt_ok "$f"; then
            echo "$ep" >> "$WORK/n3v4_epochs.txt"
        elif [ -f "$f" ]; then
            log "WARNING: n3v4 epoch_${ep}.pth undersized/truncated -> excluded"
        fi
    done
    [ -s "$WORK/n3v4_epochs.txt" ] || { log "FATAL: no valid n3v4 ckpt of {14,16,18}"; return 1; }
    tail -1 "$WORK/n3v4_epochs.txt" > "$WORK/n3v4_latest.txt"
    # P3 pairing anchors: n3v3 ep14/16/18 (valid ones only)
    : > "$WORK/n3v3_epochs.txt"
    for ep in 14 16 18; do
        ckpt_ok "$N3V3_WD/epoch_${ep}.pth" && echo "$ep" >> "$WORK/n3v3_epochs.txt"
    done
    # P3 det endpoint: ep18 only (mid ckpts were manifest-cleaned 12-03)
    if ckpt_ok "$DET_WD/epoch_18.pth"; then
        echo 18 > "$WORK/det_epochs.txt"
    else
        : > "$WORK/det_epochs.txt"
        log "WARNING: det ep18 missing/undersized -> det endpoint reference unavailable"
    fi
    log "selected: h2_eps=[$(paste -sd, "$WORK/h2_epochs.txt")] latest=$(cat "$WORK/h2_latest.txt"); n3v4_eps=[$(paste -sd, "$WORK/n3v4_epochs.txt")] latest=$(cat "$WORK/n3v4_latest.txt"); n3v3_pair_eps=[$(paste -sd, "$WORK/n3v3_epochs.txt")] det_eps=[$(paste -sd, "$WORK/det_epochs.txt")]"
    return 0
}

# ---------------------------------------------------------------------------
# GPU smokes (one small gate per probe, before its full step)
# ---------------------------------------------------------------------------

s_smoke_h2_auc() (
    set -e
    local latest
    latest=$(cat "$WORK/h2_latest.txt")
    cd "$H2_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_AUC_PROBE" \
        --mode capture --device cuda --ckpt "$H2_WD/epoch_${latest}.pth" \
        --batches 1 --batch-size 2 --workers 2 \
        --work-dir "$WORK" \
        --out "$WORK/smoke_h2_auc_capture.pt"
    "$PYTHON" "$H2_AUC_PROBE" --mode analyze \
        --capture "$WORK/smoke_h2_auc_capture.pt" \
        --readings-out "$EVID/smoke_h2_auc_readings.json"
    "$PYTHON" - "$EVID/smoke_h2_auc_readings.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
pe = r.get('per_edge', {})
assert r.get('n_batches', 0) >= 1, 'smoke captured no batch'
nb = r.get('n_backward', 0)
skipped = r.get('backward_skipped', [])
# OOM-trap gate: no graph retained across batches (section 288.4: gate =
# backward ran on every graph-carrying batch, or every skipped batch was
# genuinely graph-free under external no_grad)
assert nb >= 1 or all(not s.get('total_requires_grad', True)
                      for s in skipped), 'graph retained without backward'
assert 'e1' in pe and 'e2' in pe, f'edge keys missing: {sorted(pe)}'
assert pe['e1']['n'] + pe['e2']['n'] > 0, 'smoke captured 0 candidates'
assert r.get('dtypes') == ['float32'], f"dtype drift: {r.get('dtypes')}"
print('[smoke-gate] h2 AUC hooks OK:', {k: pe[k]['n'] for k in pe})
PYEOF
)

s_smoke_h2_shuffle() (
    set -e
    local latest
    latest=$(cat "$WORK/h2_latest.txt")
    cd "$H2_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_SHUFFLE_PROBE" \
        --device cuda --checkpoint "$H2_WD/epoch_${latest}.pth" \
        --split train --batches 2 --max-scan 30 --batch-size 2 \
        --work-dir "$WORK" \
        --out "$EVID/smoke_h2_exist_shuffle_gpu.json"
    "$PYTHON" - "$EVID/smoke_h2_exist_shuffle_gpu.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('batches_scanned', 0) >= 1, 'smoke scanned no batch'
assert len(r.get('per_call', [])) >= 1, 'loss hook never fired'
assert r.get('n_valid_calls', 0) >= 1, \
    'no dual-class call in 30 scanned train batches: the shuffled ' \
    'recompute path was never exercised (negatives rarer than expected; ' \
    'raise --max-scan before trusting any full-run ratio)'
assert r.get('defensive_backwards', 0) == 0, \
    'unexpected graph retention on GPU (defensive backward fired)'
print('[smoke-gate] h2 shuffle hooks OK: calls =', len(r['per_call']),
      'dual-class =', r['n_valid_calls'],
      'edges =', sorted({c.get('edge') for c in r['per_call']}))
PYEOF
)

s_smoke_n3v4_bev() (
    set -e
    local latest
    latest=$(cat "$WORK/n3v4_latest.txt")
    cd "$N3V4_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
        --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
        --checkpoint "$N3V4_WD/epoch_${latest}.pth" \
        --out "$EVID/smoke_n3v4_bevreadout.json" \
        --smoke 2
    "$PYTHON" - "$EVID/smoke_n3v4_bevreadout.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('smoke') is True, 'smoke flag not recorded'
assert r.get('n_frames', 0) > 0, 'smoke ran zero frames'
print('[smoke-gate] n3v4 bev readout OK, frames =', r.get('n_frames'))
PYEOF
)

s_smoke_n3v4_audit() (
    set -e
    local latest
    latest=$(cat "$WORK/n3v4_latest.txt")
    cd "$N3V4_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$AUDIT_PROBE" \
        --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
        --checkpoint "$N3V4_WD/epoch_${latest}.pth" \
        --out "$EVID/smoke_n3v4_stateful_audit.json" \
        --device cuda --batches 1 --max-scan 8 --samples-per-gpu 2
    "$PYTHON" - "$EVID/smoke_n3v4_stateful_audit.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('n_audited_batches', 0) >= 1, 'audit audited zero batches'
print('[smoke-gate] n3v4 audit OK: batches =', r['n_audited_batches'],
      'verdict =', r.get('verdict'))
PYEOF
)

# ---------------------------------------------------------------------------
# P1  h2 AUC longitudinal (every valid even ckpt: full val capture + analyze)
# ---------------------------------------------------------------------------

s_h2_longitudinal() (
    set -e
    # est: up to ~9 captures x ~60-120MB -> gate max(5, 3x) = 5G
    disk_gate 5 || { echo "SKIPPED_DISK: P1 h2_longitudinal needs 5G on /data"; exit 2; }
    local ep any_fail=0
    while read -r ep; do
        cd "$H2_SNAP"
        CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_AUC_PROBE" \
            --mode capture --device cuda --ckpt "$H2_WD/epoch_${ep}.pth" \
            --batch-size 2 --workers 4 \
            --work-dir "$WORK" \
            --out "$WORK/h2_auc_ep${ep}_capture.pt" \
            || { echo "P1 ep${ep}: capture FAILED"; any_fail=1; continue; }
        "$PYTHON" "$H2_AUC_PROBE" --mode analyze \
            --capture "$WORK/h2_auc_ep${ep}_capture.pt" \
            --readings-out "$EVID/h2_auc_ep${ep}_readings.json" \
            || { echo "P1 ep${ep}: analyze FAILED"; any_fail=1; continue; }
        echo "P1 ep${ep}: done"
    done < "$WORK/h2_epochs.txt"
    [ "$any_fail" = 0 ] || exit 1
)

# ---------------------------------------------------------------------------
# P2  h2 existence shuffle causal gate (latest even ckpt, split=train)
# ---------------------------------------------------------------------------

s_h2_shuffle() (
    set -e
    # est: readings json only (~MB) -> gate 5G floor
    disk_gate 5 || { echo "SKIPPED_DISK: P2 h2_shuffle needs 5G on /data"; exit 2; }
    local latest
    latest=$(cat "$WORK/h2_latest.txt")
    cd "$H2_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_SHUFFLE_PROBE" \
        --device cuda --checkpoint "$H2_WD/epoch_${latest}.pth" \
        --split train --batches 20 --max-scan 240 --batch-size 2 \
        --work-dir "$WORK" \
        --out "$EVID/h2_exist_shuffle_ep${latest}.json"
    "$PYTHON" - "$EVID/h2_exist_shuffle_ep${latest}.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('n_valid_calls', 0) >= 5, \
    f"too few dual-class calls for a gate read: {r.get('n_valid_calls')}"
assert r.get('mean_aligned') is not None and r.get('mean_shuffled') is not None
print('[gate-check] h2 shuffle calls =', r['n_valid_calls'],
      'aligned =', r['mean_aligned'], 'shuffled =', r['mean_shuffled'],
      'ratio =', r['ratio'])
PYEOF
)

# ---------------------------------------------------------------------------
# P3  n3v4 amplitude longitudinal (n3v4 {14,16,18} x bev_readout,
#     n3v3 same-epoch pairing anchors, det ep18 endpoint reference)
# ---------------------------------------------------------------------------

s_n3v4_amp() (
    set -e
    # est: per readout ~MB json; capture-free -> gate 5G floor
    disk_gate 5 || { echo "SKIPPED_DISK: P3 n3v4_amp needs 5G on /data"; exit 2; }
    local ep any_fail=0
    # n3v4 arm (BN-closure) -- every valid epoch of {14,16,18}
    while read -r ep; do
        cd "$N3V4_SNAP"
        CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
            --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
            --checkpoint "$N3V4_WD/epoch_${ep}.pth" \
            --out "$EVID/n3v4_bevreadout_ep${ep}.json" \
            --frames 300 \
            || { echo "P3 n3v4 ep${ep}: FAILED"; any_fail=1; continue; }
        echo "P3 n3v4 ep${ep}: done"
    done < "$WORK/n3v4_epochs.txt"
    # n3v3 pairing anchors (same epochs on disk; each invocation runs in the
    # n3v3 snapshot so per-process snapshot pinning stays single).  The bev
    # probe copy lives in the n3v4 snapshot (hash-pinned to the main repo);
    # it takes an explicit --snapshot-root, so cwd = n3v3 snapshot +
    # --snapshot-root n3v3 loads n3v3 code/config.
    while read -r ep; do
        cd "$N3V3_SNAP"
        CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
            --snapshot-root "$N3V3_SNAP" --config "$N3V3_CFG" \
            --checkpoint "$N3V3_WD/epoch_${ep}.pth" \
            --out "$EVID/n3v3_bevreadout_ep${ep}.json" \
            --frames 300 \
            || { echo "P3 n3v3 anchor ep${ep}: FAILED"; any_fail=1; continue; }
        echo "P3 n3v3 anchor ep${ep}: done"
    done < "$WORK/n3v3_epochs.txt"
    # det endpoint reference (ep18 only)
    if [ -s "$WORK/det_epochs.txt" ]; then
        cd "$N3V4_SNAP"
        CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
            --snapshot-root "$N3V4_SNAP" --config "$N3V4_DET_CFG" \
            --checkpoint "$DET_WD/epoch_18.pth" \
            --out "$EVID/det_bevreadout_ep18.json" \
            --frames 300 \
            || { echo "P3 det ep18: FAILED"; any_fail=1; }
    fi
    [ "$any_fail" = 0 ] || exit 1
)

# ---------------------------------------------------------------------------
# P4  n3v4 skeleton re-audit on latest weights (exhaustive stateful audit,
#     W1/W2 windows; ~10 min)
# ---------------------------------------------------------------------------

s_n3v4_audit() (
    set -e
    # est: audit json only -> gate 5G floor
    disk_gate 5 || { echo "SKIPPED_DISK: P4 n3v4_audit needs 5G on /data"; exit 2; }
    local latest
    latest=$(cat "$WORK/n3v4_latest.txt")
    cd "$N3V4_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$AUDIT_PROBE" \
        --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
        --checkpoint "$N3V4_WD/epoch_${latest}.pth" \
        --out "$EVID/n3v4_stateful_audit_ep${latest}.json" \
        --device cuda --batches 12 --max-scan 80 --samples-per-gpu 2
    "$PYTHON" - "$EVID/n3v4_stateful_audit_ep${latest}.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('n_audited_batches', 0) >= 1, 'audit audited zero batches'
print('[gate-check] n3v4 audit verdict =', r.get('verdict'),
      'W1 =', len(r.get('W1_write_forward_mutations', [])),
      'W2 =', len(r.get('W2_backward_mutations', [])),
      'leaks =', r.get('leak_buffers'))
PYEOF
)

# ---------------------------------------------------------------------------
# summary + manifest (schema fw_interpret_phase2_summary_v1)
# ---------------------------------------------------------------------------

s_summary() (
    set -e
    "$PYTHON" - "$EVID" "$WORK" "$EVID_BASE" <<'PYEOF'
import glob, json, os, sys, time
evid, work, evid_base = sys.argv[1], sys.argv[2], sys.argv[3]
status_dir = os.path.join(work, 'status')
steps = ['preflight', 'wait_gpu7', 'select_ckpts',
         'smoke_h2_auc', 'smoke_h2_shuffle', 'smoke_n3v4_bev',
         'smoke_n3v4_audit',
         'h2_longitudinal', 'h2_shuffle', 'n3v4_amp', 'n3v4_audit']
step_status = {}
for s in steps:
    p = os.path.join(status_dir, s + '.txt')
    step_status[s] = (open(p).read().strip().splitlines()[-1]
                      if os.path.exists(p) else 'not_run')
failures = [s for s, v in step_status.items() if v.startswith('failed')]
skipped = [s for s, v in step_status.items() if v.startswith('skipped')]

# P1: longitudinal per-ckpt AUC readings (exclude smoke_*)
h2_long = []
paths = [p for p in glob.glob(os.path.join(evid, 'h2_auc_ep*_readings.json'))
         if not os.path.basename(p).startswith('smoke_')]
for p in sorted(paths,
                key=lambda s: int(os.path.basename(s)
                                  .split('_ep')[1].split('_')[0])):
    r = json.load(open(p))
    pe = r.get('per_edge', {})
    ep = int(os.path.basename(p).split('_ep')[1].split('_')[0])
    h2_long.append(dict(
        epoch=ep, readings=os.path.basename(p), ckpt=r.get('ckpt'),
        e1_auc=pe.get('e1', {}).get('auc'),
        e1_gate_pass=pe.get('e1', {}).get('gate_pass'),
        e1_n=pe.get('e1', {}).get('n'),
        e2_auc=pe.get('e2', {}).get('auc'),
        e2_delta_vs_bound=pe.get('e2', {}).get('delta_vs_bound'),
        e2_near_bound_shortcut_warning=pe.get('e2', {}).get(
            'near_bound_shortcut_warning'),
        pooled_auc=r.get('pooled_auc'),
        bn_train_fallback=r.get('bn_train_fallback')))

# P2: shuffle gate (exclude smoke_*)
h2_shuffle = {}
sp = [p for p in glob.glob(os.path.join(evid, 'h2_exist_shuffle_ep*.json'))
      if not os.path.basename(p).startswith('smoke_')]
if sp:
    r = json.load(open(sorted(sp)[-1]))
    h2_shuffle = dict(readings=os.path.basename(sorted(sp)[-1]),
                      ckpt=r.get('checkpoint'), split=r.get('split'),
                      n_valid_calls=r.get('n_valid_calls'),
                      mean_aligned=r.get('mean_aligned'),
                      mean_shuffled=r.get('mean_shuffled'),
                      ratio=r.get('ratio'),
                      per_edge_ratio={k: v.get('ratio')
                                      for k, v in r.get('per_edge', {}).items()})

# P3: amplitude longitudinal with n3v3 pairing + det endpoint
def amp(path):
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    return dict(h_amp_total=r.get('h_amp_total'),
                h_chan_rms_mean=r.get('h_chan_rms_mean'),
                z_amp_total=r.get('z_amp_total'),
                readings=os.path.basename(path))
n3v4 = []
paths = [p for p in glob.glob(os.path.join(evid, 'n3v4_bevreadout_ep*.json'))
         if not os.path.basename(p).startswith('smoke_')]
for p in sorted(paths,
                key=lambda s: int(os.path.basename(s)
                                  .rsplit('ep', 1)[1].split('.')[0])):
    ep = int(os.path.basename(p).rsplit('ep', 1)[1].split('.')[0])
    a = amp(p)
    n3v3 = amp(os.path.join(evid, f'n3v3_bevreadout_ep{ep}.json'))
    det = amp(os.path.join(evid, 'det_bevreadout_ep18.json')) if ep == 18 \
        else None
    delta_n3v3 = (None if not a or not n3v3 or a.get('h_amp_total') is None
                  or n3v3.get('h_amp_total') is None
                  else a['h_amp_total'] - n3v3['h_amp_total'])
    delta_det = (None if not a or not det or a.get('h_amp_total') is None
                 or det.get('h_amp_total') is None
                 else a['h_amp_total'] - det['h_amp_total'])
    n3v4.append(dict(epoch=ep, n3v4=a, n3v3_paired=n3v3,
                     delta_vs_n3v3=delta_n3v3,
                     det_ep18_endpoint=det, delta_vs_det=delta_det))

# P4: audit verdict (exclude smoke_*)
audit = {}
ap = [p for p in glob.glob(os.path.join(evid, 'n3v4_stateful_audit_ep*.json'))
      if not os.path.basename(p).startswith('smoke_')]
if ap:
    r = json.load(open(sorted(ap)[-1]))
    audit = dict(readings=os.path.basename(sorted(ap)[-1]),
                 ckpt=r.get('checkpoint'), verdict=r.get('verdict'),
                 zero_drift_assertion_passed=r.get(
                     'zero_drift_assertion_passed'),
                 n_audited_batches=r.get('n_audited_batches'),
                 W1_mutations=len(r.get('W1_write_forward_mutations', [])),
                 W2_mutations=len(r.get('W2_backward_mutations', [])),
                 leak_buffers=r.get('leak_buffers'))

# manifest of big artifacts (>10MB, never enter git)
big = []
skip_sub = (os.path.join(work, 'status'), os.path.join(work, 'figures_path'))
for root, _, files in os.walk(work):
    if any(root.startswith(s) for s in skip_sub):
        continue
    for fn in files:
        fp = os.path.join(root, fn)
        try:
            sz = os.path.getsize(fp)
        except OSError:
            continue
        if sz > 10 * 1024 * 1024:
            big.append(dict(path=fp, bytes=sz,
                            role='h2_auc_capture' if 'capture' in fn
                            else 'other'))

base_ok = None
try:
    base = json.load(open(os.path.join(evid_base, 'summary.json')))
    base_ok = base.get('ok')
except Exception:
    pass

summary = dict(
    schema='fw_interpret_phase2_summary_v1',
    generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    gpu7_uuid='GPU-a29849fe-add2-351c-878e-b6b103bb091e',
    base_pipeline_summary_ok=base_ok,
    step_status=step_status, failures=failures, skipped=skipped,
    ok=not failures,
    questions=dict(
        p1='h2 head health longitudinal: E1 gate >= 0.70; E2 vs geometry '
           'bound 0.884 (>= 0.87 = near_bound_shortcut_warning)',
        p2='h2 causal gate: aligned << shuffled (ratio >> 1) = state signal '
           'used; ratio ~ 1 = pure-geometry re-read',
        p3='n3v4 amplitude fingerprint: delta_vs_n3v3 per epoch (n3v3 '
           'reference fingerprint was -6.6%); det ep18 endpoint reference',
        p4='n3v4 skeleton zero-drift re-audit on latest weights (W1/W2)'),
    h2_longitudinal=h2_long, h2_shuffle_gate=h2_shuffle,
    n3v4_amplitude=n3v4, n3v4_stateful_audit=audit,
    big_artifacts_manifest=big,
    not_done=['reading-side probes (274/275 closed)', 'disp/direction '
              '(judged dead)', 'h3 (arm does not exist)',
              'deployment pool dump (C11 line, separate topic)'],
    notes=['P1 runs every even h2 ckpt EXISTING AND >500MB at trigger time '
           '(0-byte truncated artifacts excluded after the 2026-12-08 '
           'epoch_12.pth incident, see '
           'cleanup_manifest_20261208_phase2_stale)',
           'P2 split=train (train_step path); class_ids/neg_class_balance '
           'row-fixed under the label permutation (documented caveat in '
           'readings)',
           'P3 pairing: n3v3 anchors only at epochs with a valid n3v3 ckpt '
           '(14/16/18); det endpoint is ep18 only (mid ckpts '
           'manifest-cleaned 12-03)',
           'big capture .pt files live under /data/lurui/work_dirs/'
           'fw_interpret_phase2_20261208 and are NOT committed to git'],
)
out = os.path.join(evid, 'summary.json')
json.dump(summary, open(out, 'w'), indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
PYEOF
)

# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

run_step() { # run_step <name> <fn>
    local name=$1 fn=$2 rc
    log "step $name: start"
    ( set -e; "$fn" ) 2>&1 | tee -a "$LOGD/$name.log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
        mark "$name" succeeded
        log "step $name: succeeded"
        return 0
    elif [ "$rc" -eq 2 ]; then
        mark "$name" skipped_disk
        log "step $name: SKIPPED (disk gate) -- reason in $LOGD/$name.log"
        return 0
    else
        mark "$name" failed
        log "step $name: FAILED (rc=$rc, see $LOGD/$name.log)"
        return 1
    fi
}

fail=0
run_step preflight s_preflight || {
    fail=1
    log "FATAL: preflight failed -- phase2 preconditions unmet (base pipeline done? snapshots/probes present?), exiting"
    exit 3
}

run_step wait_gpu7 s_wait_gpu7 || { fail=1; log "FATAL: GPU7 wait failed"; exit 3; }

if [ "$(step_status wait_gpu7)" = succeeded ]; then
    if select_ckpts; then
        mark select_ckpts succeeded
    else
        mark select_ckpts failed
        fail=1
    fi
else
    mark select_ckpts skipped
fi

if [ "$(step_status select_ckpts)" = succeeded ]; then
    # four independent smoke gates (a failure in one never stops the others)
    run_step smoke_h2_auc s_smoke_h2_auc || fail=1
    run_step smoke_h2_shuffle s_smoke_h2_shuffle || fail=1
    run_step smoke_n3v4_bev s_smoke_n3v4_bev || fail=1
    run_step smoke_n3v4_audit s_smoke_n3v4_audit || fail=1
else
    for s in smoke_h2_auc smoke_h2_shuffle smoke_n3v4_bev smoke_n3v4_audit; do
        mark "$s" skipped
    done
fi

# full steps, each gated on its own smoke (independent of the other arms)
dep() { # dep <smoke_step> <full_step>
    if [ "$(step_status "$1")" = succeeded ]; then
        run_step "$2" "s_$2" || fail=1
    else
        mark "$2" skipped
        log "$2 skipped ($1 not succeeded)"
    fi
}
dep smoke_h2_auc h2_longitudinal
dep smoke_h2_shuffle h2_shuffle
dep smoke_n3v4_bev n3v4_amp
dep smoke_n3v4_audit n3v4_audit

if run_step summary s_summary; then
    log "summary written: $EVID/summary.json"
else
    fail=1
    log "FATAL: summary step failed"
fi

log "phase2 pipeline done: fail=$fail"
exit "$fail"

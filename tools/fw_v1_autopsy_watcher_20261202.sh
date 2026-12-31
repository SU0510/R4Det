#!/bin/bash
# future_write v1 GPU 验证包 + n3 验尸包 自治 watcher（2026-12-02）。
#
# 等待 future-write-v1-18e 训练 unit 终态并满足触发条件后，按序执行：
#   0. 终态结算（Peak-3 / Best / ep12-16 三口径 JSON）
#   1. smoke 门（CPU 全链路；失败整体中止 exit 3）
#   2. P1 写头 AUC（v1 ep18 全量 val）+ P2 四分解剖 + P1-ext（train AUC）
#   3. P3' 冻结特征线性持久性探针（v1 ep2..ep18 单臂趋势 + {ep12,ep18}
#      对照配对；预登记 ep4/9/15 不在盘，偏差经 coordinator 确认）
#   4. P4 训练集负例盘点（纯 CPU）
#   5. P5 pre-NMS 审计 v1 ep18 + 对照 ep18（审计工具带字面 index guard，
#      与 2026-12-02 UUID 锁卡硬约束冲突时跳过并记录原因）
#   6. n3 包（跨卡诊断，n3/对照在 GPU6 训练，捕获在 GPU5）：
#      n3 smoke → P1-n3（逐边+总体 AUC）→ P2-n3（负例四分解剖）
#      → P3-n3（冻结特征线性探针，配对 ckpt 取两盘共同存在的最大
#        ≤ep12 偶数 epoch，无则降级 n3 单臂趋势）→ P4-n3（CPU 盘点）
#      → P5-n3（可选，同 P5 guard 限制）
#   7. summary.md 机器摘要
#
# 硬约束（2026-12-02 用户指令）：GPU0-4 禁止使用；GPU6/7 被在跑训练占用；
# 只允许 GPU5 且全程物理 UUID 锁卡（CUDA_VISIBLE_DEVICES=完整 UUID 字符串，
# 禁止 index 映射）。守卫失败 exit 4，绝不 fallback 其他卡。
# 全程只读（no_grad / eval / dataset census）；不改任何在跑 unit；快照盘
# 零写入零 git 操作；OMP<=4；seed 0。单步失败记录后继续（smoke 除外）。
# 托管：systemd-run --user transient unit fw-v1-autopsy-watcher，
# Restart=no，RuntimeMaxSec=11h。

set -u

WS=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
N3SNAP=/data/lurui/source/r4det_e271dbe_writeback_20261113
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
PROBE="$WS/tools/probe_fw_v1_autopsy_20261202.py"
AUDIT="$SNAP/tools/audit_pre_nms_recall.py"
MERGE="$SNAP/tools/merge_pre_nms_audits.py"
AUDIT_N3="$N3SNAP/tools/audit_pre_nms_recall.py"
MERGE_N3="$N3SNAP/tools/merge_pre_nms_audits.py"

UNIT=future-write-v1-18e
V1DIR=/data/lurui/work_dirs/future_write_v1_18e_20261129
V1LOG="$V1DIR/20261129_132421.log.json"
BASEDIR=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116
N3DIR=/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree
N3CTRLDIR=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128
N3CFG_REL=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3.py

GPU5_UUID_PREFIX=GPU-31776cd7

EVID="$WS/docs/evidence/fw_v1_autopsy_20261202"
CAPDIR=/data/lurui/work_dirs/fw_v1_autopsy_20261202

WAIT_LIMIT_SEC=36000        # 10h waiting budget
DEADLINE=$((SECONDS + WAIT_LIMIT_SEC))

mkdir -p "$EVID" "$CAPDIR"
LOG="$EVID/watcher.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== fw_v1_autopsy watcher start $(date -u '+%F %T') UTC (pid $$) ==="
echo "cwd=$(pwd) EVID=$EVID CAPDIR=$CAPDIR"

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
mkdir -p "$TMPDIR"

STEP_STATUS=""

record_step() {
    echo "[step] $1 exit=$2 ($(date -u '+%F %T'))"
    STEP_STATUS="$STEP_STATUS $1:$2"
}

# ---------------------------------------------------------------------------
# GPU5 hard guard (UUID only; GPU0-4/6/7 forbidden)
# ---------------------------------------------------------------------------
TARGET_UUID=""

gpu5_guard() {  # 0 = ok; sets TARGET_UUID
    local line
    line=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
        | awk -F', ' '$1 + 0 == 5 {print $2}')
    case "$line" in
        "$GPU5_UUID_PREFIX"*) : ;;
        *) echo "[gpu-guard] index5 uuid mismatch: '$line'"; return 1 ;;
    esac
    local n
    n=$(nvidia-smi --id="$line" --query-compute-apps=pid \
        --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
    if [ "$n" -gt 0 ]; then
        echo "[gpu-guard] GPU5 ($line) has $n compute processes"
        return 2   # busy: caller may keep waiting
    fi
    TARGET_UUID="$line"
    return 0
}

env_spotcheck() {  # verify CUDA_VISIBLE_DEVICES propagation via /proc
    local out
    out=$(CUDA_VISIBLE_DEVICES="$TARGET_UUID" "$PY" -c \
        "import os; print(os.environ.get('CUDA_VISIBLE_DEVICES','MISSING'))")
    echo "[gpu-guard] env spotcheck CUDA_VISIBLE_DEVICES=$out (target $TARGET_UUID)"
    [ "$out" = "$TARGET_UUID" ]
}

run_probe() {  # run_probe <logpath> <probe args...>; cwd=snapshot, UUID-pinned
    local logpath="$1"; shift
    local snapshot="$1"; shift
    (
        cd "$snapshot" || exit 9
        CUDA_VISIBLE_DEVICES="$TARGET_UUID" \
            OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp \
            "$PY" -u "$PROBE" "$@"
    ) > "$logpath" 2>&1 &
    local pid=$!
    sleep 5
    if [ -r "/proc/$pid/environ" ]; then
        if tr '\0' '\n' < "/proc/$pid/environ" \
                | grep -q "^CUDA_VISIBLE_DEVICES=$TARGET_UUID$"; then
            echo "[gpu-guard] pid $pid environ verified: $TARGET_UUID"
        else
            echo "[gpu-guard] WARNING pid $pid environ CUDA_VISIBLE_DEVICES mismatch"
        fi
    fi
    wait "$pid"
}

# ---------------------------------------------------------------------------
# Phase A: wait for the training unit terminal state + trigger conditions
# ---------------------------------------------------------------------------
echo "[wait] polling $UNIT (deadline $((WAIT_LIMIT_SEC/3600))h from start)"
while true; do
    st=$(systemctl --user is-active "$UNIT" 2>/dev/null || echo unknown)
    if [ "$st" != "active" ]; then
        echo "[wait] unit state=$st at $(date -u '+%F %T')"
        break
    fi
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
        echo "[wait] TIMEOUT after 10h; unit still active"
        record_step wait 2
        exit 2
    fi
    sleep 60
done

while true; do
    st=$(systemctl --user is-active "$UNIT" 2>/dev/null || echo unknown)
    if [ "$st" = "active" ]; then
        echo "[wait] unit active again (restart); keep waiting"
        sleep 60
        continue
    fi
    ok=1
    if ! gpu5_guard; then
        ok=0
    fi
    if [ ! -f "$V1DIR/epoch_18.pth" ]; then
        echo "[wait] epoch_18.pth not present yet"; ok=0
    fi
    ep18row=$("$PY" - "$V1LOG" <<'PYEOF'
import json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1])]
except Exception:
    print('no'); raise SystemExit
print('yes' if any(r.get('mode') == 'val' and r.get('epoch') == 18
                   for r in rows) else 'no')
PYEOF
)
    if [ "$ep18row" != "yes" ]; then
        echo "[wait] ep18 val row not in log.json yet"; ok=0
    fi
    if [ "$ok" = "1" ]; then
        echo "[wait] all trigger conditions satisfied at $(date -u '+%F %T')"
        break
    fi
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
        echo "[wait] TIMEOUT while waiting trigger conditions"
        record_step wait 2
        exit 2
    fi
    sleep 60
done
record_step wait 0

# post-trigger hard guard: UUID must match; busy is retried within a window,
# anything else (uuid mismatch) aborts immediately with exit 4.
GPU_DEADLINE=$((SECONDS + 28800))
while true; do
    gpu5_guard
    rc=$?
    if [ "$rc" = "0" ]; then
        break
    fi
    if [ "$rc" = "2" ]; then
        if [ "$SECONDS" -ge "$GPU_DEADLINE" ]; then
            echo "[abort] GPU5 busy beyond 8h window"
            record_step gpu_guard 4
            exit 4
        fi
        echo "[gpu-guard] busy; retry in 5 min"
        sleep 300
    else
        echo "[abort] GPU5 UUID guard failed (index5 is not the target GPU)"
        record_step gpu_guard 4
        exit 4
    fi
done
echo "[gpu] locked physical GPU5 uuid $TARGET_UUID"
env_spotcheck || echo "[gpu-guard] WARNING env spotcheck mismatch"

# ---------------------------------------------------------------------------
# Phase B: final settlement (three readings from the val curve)
# ---------------------------------------------------------------------------
SETTLE="$EVID/v1_final_settlement.json"
"$PY" - "$V1LOG" "$SETTLE" <<'PYEOF'
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
val = [(r['epoch'], r['pts_bbox/KITTI/Overall_3D_moderate'])
       for r in rows if r.get('mode') == 'val'
       and 'pts_bbox/KITTI/Overall_3D_moderate' in r]
val.sort(key=lambda t: t[0])
peak3 = sorted(val, key=lambda t: (-t[1], -t[0]))[:3]
peak3_epochs = [e for e, _ in sorted(peak3, key=lambda t: -t[0])]
best = max(val, key=lambda t: (t[1], t[0]))
win = [v for e, v in val if 12 <= e <= 16]
out = dict(
    metric='pts_bbox/KITTI/Overall_3D_moderate',
    n_val_rows=len(val),
    epochs=[e for e, _ in val],
    values=[v for _, v in val],
    peak3_mean=round(sum(v for _, v in peak3) / 3, 4),
    peak3_epochs=peak3_epochs,
    best_val=best[1], best_epoch=best[0],
    ep12_16_mean=round(statistics.mean(win), 4) if win else None,
    ep12_16_median=(round(statistics.median(win), 4) if win else None),
    ep12_16_epochs=[e for e, _ in val if 12 <= e <= 16],
)
json.dump(out, open(sys.argv[2], 'w'), indent=2, sort_keys=True)
print('[settle]', json.dumps({k: out[k] for k in (
    'peak3_mean', 'peak3_epochs', 'best_val', 'best_epoch',
    'ep12_16_mean', 'ep12_16_median')}))
PYEOF
record_step settle $?

# ---------------------------------------------------------------------------
# Phase C: smoke gate (CPU full chain) -- failure aborts (exit 3)
# ---------------------------------------------------------------------------
SMOKE_OUT="$CAPDIR/smoke_cpu"
mkdir -p "$SMOKE_OUT"
(
    cd "$SNAP" || exit 9
    "$PY" -u "$PROBE" --mode smoke --device cpu --batches 2 --batch-size 2 \
        --seed 0 --snapshot-root "$SNAP" \
        --work-dir "$SMOKE_OUT/scratch" --out-dir "$SMOKE_OUT" \
        --v1-ckpt "$V1DIR/epoch_16.pth" --base-ckpt "$BASEDIR/epoch_18.pth"
) > "$EVID/smoke_gate.log" 2>&1
smoke_rc=$?
tail -20 "$EVID/smoke_gate.log"
record_step smoke $smoke_rc
if [ "$smoke_rc" -ne 0 ]; then
    echo "[abort] smoke gate failed (exit $smoke_rc); stopping before GPU work"
    exit 3
fi

# ---------------------------------------------------------------------------
# Phase D: v1 GPU work on locked GPU5
# ---------------------------------------------------------------------------

# ---- P1 (+P2 capture): v1 epoch_18, full val ------------------------------
P1_PT="$CAPDIR/p1_v1_ep18_capture.pt"
run_probe "$EVID/p1_capture.log" "$SNAP" \
    --mode capture --probe p1 --arm v1 \
    --ckpt "$V1DIR/epoch_18.pth" --out "$P1_PT" \
    --batch-size 2 --batches 0 --device cuda --seed 0
record_step p1_capture $?

run_probe "$EVID/p1_analyze.log" "$SNAP" \
    --mode analyze --p1-capture "$P1_PT" \
    --p1-out "$EVID/p1_readings.json" --device cpu --seed 0
record_step p1_p2_analyze $?

# ---- P3' captures ----------------------------------------------------------
P3_SPEC="$CAPDIR/p3_spec.json"
"$PY" - "$CAPDIR" > "$P3_SPEC" <<'PYEOF'
import json, os, sys
cap = sys.argv[1]
v1_dir = '/data/lurui/work_dirs/future_write_v1_18e_20261129'
base_dir = '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116'
spec = []
for ep in (2, 4, 6, 8, 10, 12, 14, 16, 18):
    spec.append(dict(arm='v1', epoch=ep,
                     train_pt=os.path.join(cap, f'p3_v1_ep{ep}_train.pt'),
                     val_pt=os.path.join(cap, f'p3_v1_ep{ep}_val.pt')))
for ep in (12, 18):
    spec.append(dict(arm='base', epoch=ep,
                     train_pt=os.path.join(cap, f'p3_base_ep{ep}_train.pt'),
                     val_pt=os.path.join(cap, f'p3_base_ep{ep}_val.pt')))
print(json.dumps(spec))
PYEOF

"$PY" - "$P3_SPEC" "$V1DIR" "$BASEDIR" "$CAPDIR" > "$CAPDIR/p3_todo.txt" <<'PYEOF'
import json, os, sys
spec = json.load(open(sys.argv[1]))
v1d, based, cap = sys.argv[2], sys.argv[3], sys.argv[4]
for it in spec:
    ck = os.path.join(v1d if it['arm'] == 'v1' else based,
                      f"epoch_{it['epoch']}.pth")
    if not os.path.exists(ck):
        print(f"SKIP {it['arm']} {it['epoch']} (no ckpt)"); continue
    print(f"RUN {it['arm']} {it['epoch']} {ck}")
PYEOF

while read -r tag arm ep ck; do
    [ "$tag" = "RUN" ] || continue
    tr="$CAPDIR/p3_${arm}_ep${ep}_train.pt"
    va="$CAPDIR/p3_${arm}_ep${ep}_val.pt"
    if [ ! -f "$tr" ]; then
        run_probe "$EVID/p3_capture_${arm}_ep${ep}_train.log" "$SNAP" \
            --mode capture --probe p3train --arm "$arm" \
            --ckpt "$ck" --out "$tr" --subset 400 --subset-seed 0 \
            --batch-size 2 --device cuda --seed 0 \
            || { record_step "p3_train_${arm}_ep${ep}" $?; continue; }
        record_step "p3_train_${arm}_ep${ep}" 0
    fi
    if [ ! -f "$va" ]; then
        run_probe "$EVID/p3_capture_${arm}_ep${ep}_val.log" "$SNAP" \
            --mode capture --probe p3val --arm "$arm" \
            --ckpt "$ck" --out "$va" --batches 100 --batch-size 2 \
            --device cuda --seed 0 \
            || { record_step "p3_val_${arm}_ep${ep}" $?; continue; }
        record_step "p3_val_${arm}_ep${ep}" 0
    fi
done < "$CAPDIR/p3_todo.txt"

run_probe "$EVID/p3_analyze.log" "$SNAP" \
    --mode analyze --p3-spec "$P3_SPEC" \
    --p3-out "$EVID/p3_readings.json" --device cpu --seed 0
record_step p3_analyze $?

# ---- P1-ext (train vs val AUC generalization gap, v1 ep18) -----------------
run_probe "$EVID/p1ext_analyze.log" "$SNAP" \
    --mode analyze --p1-capture "$P1_PT" --p1-out "$EVID/p1_readings.json" \
    --train-capture "$CAPDIR/p3_v1_ep18_train.pt" --device cpu --seed 0
record_step p1ext_analyze $?

# ---- P4 (pure CPU full train census) ---------------------------------------
run_probe "$EVID/p4_analyze.log" "$SNAP" \
    --mode analyze --p4 --p4-out "$EVID/p4_readings.json" \
    --device cpu --seed 0
record_step p4_analyze $?

# ---------------------------------------------------------------------------
# Phase E: P5 pre-NMS audits. The audit tool hard-checks that
# CUDA_VISIBLE_DEVICES is literally '5'/'6'/'7' (index form), which conflicts
# with the 2026-12-02 UUID-lock hard constraint; per directive we do NOT use
# index mapping and do NOT modify the snapshot tool -> record skip reason.
# ---------------------------------------------------------------------------
if grep -q "visible not in ('5','6','7')" "$AUDIT" 2>/dev/null; then
    echo "[p5] SKIPPED: audit tool guard requires literal index "
    "CUDA_VISIBLE_DEVICES in {5,6,7}, conflicting with the UUID-lock "
    "hard constraint (2026-12-02); snapshot tool must not be modified."
    record_step p5_v1_ep18 6
    record_step p5_base_ep18 6
else
    run_audit_v1() {
        local tag="$1" cfg="$2" ck="$3"
        local root="$CAPDIR/p5_audit_${tag}"
        local idx sh
        for idx in 0 1; do
            sh="$root/shard$idx"
            rm -rf "$sh"
            (
                cd "$SNAP" || exit 9
                CUDA_VISIBLE_DEVICES="$TARGET_UUID" OMP_NUM_THREADS=4 \
                MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp \
                timeout 5400 "$PY" -u "$AUDIT" --config "$cfg" \
                    --checkpoint "$ck" --out-dir "$sh" --gpu-id 0 \
                    --workers 2 --shard-index "$idx" --num-shards 2 \
                    --parity-interval 100
            ) > "$EVID/p5_${tag}_shard${idx}.log" 2>&1 &
        done
        wait
        merge_audit "$tag" "$root" "$MERGE"
    }
    merge_audit() {
        local tag="$1" root="$2" merge="$3"
        local rc=0 idx
        for idx in 0 1; do
            [ -f "$root/shard$idx/report.json" ] || { rc=1; }
        done
        if [ "$rc" = "0" ]; then
            rm -rf "$root/merged"
            "$PY" "$merge" --shards "$root/shard0/report.json" \
                "$root/shard1/report.json" --out-dir "$root/merged" \
                > "$EVID/p5_${tag}_merge.log" 2>&1 || rc=1
            cp "$root/merged/summary.md" "$EVID/p5_${tag}_summary.md" \
                2>/dev/null
        fi
        record_step "p5_$tag" "$rc"
    }
    [ -f "$V1DIR/epoch_18.pth" ] && \
        run_audit_v1 v1_ep18 "configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py" \
        "$V1DIR/epoch_18.pth" || record_step p5_v1_ep18 5
    [ -f "$BASEDIR/epoch_18.pth" ] && \
        run_audit_v1 base_ep18 "configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py" \
        "$BASEDIR/epoch_18.pth" || record_step p5_base_ep18 5
fi

# ---------------------------------------------------------------------------
# Phase F: n3 package (cross-card diagnostic; n3+control train on GPU6)
# ---------------------------------------------------------------------------
N3EVID="$EVID/n3"
N3CAP="$CAPDIR/n3"
mkdir -p "$N3EVID" "$N3CAP"

latest_even_ckpt() {  # latest_even_ckpt <dir> [max_ep]
    local d="$1" maxep="${2:-18}" e
    for e in $(seq "$maxep" -2 2); do
        [ -f "$d/epoch_$e.pth" ] && { echo "$d/epoch_$e.pth"; return 0; }
    done
    return 1
}

# n3 smoke gate (CPU; failure skips the whole n3 GPU section)
N3CK_SMOKE=$(latest_even_ckpt "$N3DIR" 18 || true)
if [ -z "$N3CK_SMOKE" ]; then
    echo "[n3] no n3 ckpt on disk; skipping n3 package"
    record_step n3_package 7
else
    (
        cd "$N3SNAP" || exit 9
        "$PY" -u "$PROBE" --mode capture --probe p1n3 --device cpu \
            --batches 2 --batch-size 2 --seed 0 --snapshot-root "$N3SNAP" \
            --arm-config "$N3SNAP/$N3CFG_REL" \
            --work-dir "$N3CAP/smoke_scratch" \
            --ckpt "$N3CK_SMOKE" --out "$N3CAP/smoke_p1n3_capture.pt"
    ) > "$EVID/n3_smoke_capture.log" 2>&1
    n3_smoke_rc=$?
    if [ "$n3_smoke_rc" = "0" ]; then
        (
            cd "$N3SNAP" || exit 9
            "$PY" -u "$PROBE" --mode analyze --p1n3-capture \
                "$N3CAP/smoke_p1n3_capture.pt" \
                --p1-out "$N3EVID/smoke_p1n3_readings.json" \
                --snapshot-root "$N3SNAP"
        ) > "$EVID/n3_smoke_analyze.log" 2>&1
        n3_smoke_rc=$?
    fi
    record_step n3_smoke $n3_smoke_rc

    if [ "$n3_smoke_rc" = "0" ]; then
        # ---- P1-n3 (+P2-n3): n3 latest ckpt, full val --------------------
        N3CK=$(latest_even_ckpt "$N3DIR" 18 || true)
        N3EP=$(basename "$N3CK" .pth | sed 's/epoch_//')
        run_probe "$EVID/n3_p1_capture.log" "$N3SNAP" \
            --mode capture --probe p1n3 \
            --arm-config "$N3SNAP/$N3CFG_REL" \
            --ckpt "$N3CK" --out "$N3CAP/p1n3_capture.pt" \
            --batch-size 2 --batches 0 --device cuda --seed 0 \
            --snapshot-root "$N3SNAP"
        record_step p1n3_capture $?
        run_probe "$EVID/n3_p1_analyze.log" "$N3SNAP" \
            --mode analyze --p1n3-capture "$N3CAP/p1n3_capture.pt" \
            --p1-out "$N3EVID/p1n3_readings.json" \
            --snapshot-root "$N3SNAP" --device cpu --seed 0
        record_step p1n3_p2n3_analyze $?

        # ---- P3-n3: paired ckpt = largest even <=12 on BOTH disks -------
        paired_ep=""
        for e in 12 10 8 6 4 2; do
            if [ -f "$N3DIR/epoch_$e.pth" ] && \
               [ -f "$N3CTRLDIR/epoch_$e.pth" ]; then
                paired_ep=$e; break
            fi
        done
        p3n3_spec_entries="[]"
        if [ -n "$paired_ep" ]; then
            echo "[n3] P3-n3 paired epoch = $paired_ep"
            tr="$N3CAP/p3_n3_ep${paired_ep}_train.pt"
            va="$N3CAP/p3_n3_ep${paired_ep}_val.pt"
            trc="$N3CAP/p3_n3ctrl_ep${paired_ep}_train.pt"
            vac="$N3CAP/p3_n3ctrl_ep${paired_ep}_val.pt"
            run_probe "$EVID/n3_p3_train.log" "$N3SNAP" \
                --mode capture --probe p1n3 --train-ann \
                "$N3SNAP/data/TJ4D/TJ4D_infos_train.pkl" \
                --arm-config "$N3SNAP/$N3CFG_REL" \
                --ckpt "$N3DIR/epoch_$paired_ep.pth" --out "$tr" \
                --subset 400 --subset-seed 0 --batch-size 2 \
                --device cuda --seed 0 --snapshot-root "$N3SNAP" \
                || record_step p3n3_train_n3 $?
            [ -f "$tr" ] && record_step p3n3_train_n3 0
            run_probe "$EVID/n3_p3_val.log" "$N3SNAP" \
                --mode capture --probe p1n3 \
                --arm-config "$N3SNAP/$N3CFG_REL" \
                --ckpt "$N3DIR/epoch_$paired_ep.pth" --out "$va" \
                --batches 100 --batch-size 2 --device cuda --seed 0 \
                --snapshot-root "$N3SNAP" \
                || record_step p3n3_val_n3 $?
            [ -f "$va" ] && record_step p3n3_val_n3 0
            # control arm: in-memory head injection (random weights; only
            # features are consumed, head logits discarded)
            run_probe "$EVID/n3_p3_train_ctrl.log" "$N3SNAP" \
                --mode capture --probe p1n3 --arm n3ctrl --train-ann \
                "$N3SNAP/data/TJ4D/TJ4D_infos_train.pkl" \
                --arm-config "$N3SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py" \
                --ckpt "$N3CTRLDIR/epoch_$paired_ep.pth" --out "$trc" \
                --subset 400 --subset-seed 0 --batch-size 2 \
                --device cuda --seed 0 --snapshot-root "$N3SNAP" \
                || record_step p3n3_train_ctrl $?
            [ -f "$trc" ] && record_step p3n3_train_ctrl 0
            run_probe "$EVID/n3_p3_val_ctrl.log" "$N3SNAP" \
                --mode capture --probe p1n3 --arm n3ctrl \
                --arm-config "$N3SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py" \
                --ckpt "$N3CTRLDIR/epoch_$paired_ep.pth" --out "$vac" \
                --batches 100 --batch-size 2 --device cuda --seed 0 \
                --snapshot-root "$N3SNAP" \
                || record_step p3n3_val_ctrl $?
            [ -f "$vac" ] && record_step p3n3_val_ctrl 0
            if [ -f "$tr" ] && [ -f "$va" ] && [ -f "$trc" ] && [ -f "$vac" ]; then
                p3n3_spec_entries=$(printf '%s' "[{\"arm\":\"n3\",\"epoch\":$paired_ep,\"train_pt\":\"$tr\",\"val_pt\":\"$va\"},{\"arm\":\"n3ctrl\",\"epoch\":$paired_ep,\"train_pt\":\"$trc\",\"val_pt\":\"$vac\"}]")
            fi
        else
            echo "[n3] no common paired ckpt (n3 vs control); degrading to "
            "n3 single-arm trend"
        fi
        # single-arm trend: up to 4 most recent even ckpts of n3
        trend_json=""
        count=0
        for e in $(seq 12 -2 2); do
            [ -f "$N3DIR/epoch_$e.pth" ] || continue
            count=$((count + 1))
            [ "$count" -gt 4 ] && break
            tr="$N3CAP/p3_n3_ep${e}_train.pt"
            va="$N3CAP/p3_n3_ep${e}_val.pt"
            if [ ! -f "$tr" ]; then
                run_probe "$EVID/n3_p3_train_ep${e}.log" "$N3SNAP" \
                    --mode capture --probe p1n3 --train-ann \
                    "$N3SNAP/data/TJ4D/TJ4D_infos_train.pkl" \
                    --arm-config "$N3SNAP/$N3CFG_REL" \
                    --ckpt "$N3DIR/epoch_$e.pth" --out "$tr" \
                    --subset 400 --subset-seed 0 --batch-size 2 \
                    --device cuda --seed 0 --snapshot-root "$N3SNAP" \
                    || continue
            fi
            if [ ! -f "$va" ]; then
                run_probe "$EVID/n3_p3_val_ep${e}.log" "$N3SNAP" \
                    --mode capture --probe p1n3 \
                    --arm-config "$N3SNAP/$N3CFG_REL" \
                    --ckpt "$N3DIR/epoch_$e.pth" --out "$va" \
                    --batches 100 --batch-size 2 --device cuda --seed 0 \
                    --snapshot-root "$N3SNAP" \
                    || continue
            fi
            item=$(printf '%s' "{\"arm\":\"n3\",\"epoch\":$e,\"train_pt\":\"$tr\",\"val_pt\":\"$va\"}")
            if [ -z "$trend_json" ]; then
                trend_json="$item"
            else
                trend_json="$trend_json,$item"
            fi
        done
        if [ "$p3n3_spec_entries" = "[]" ] && [ -n "$trend_json" ]; then
            p3n3_spec_entries="[$trend_json]"
        elif [ -n "$trend_json" ] && [ "$p3n3_spec_entries" != "[]" ]; then
            p3n3_spec_entries="$p3n3_spec_entries,$trend_json"
        fi
        if [ "$p3n3_spec_entries" != "[]" ]; then
            echo "$p3n3_spec_entries" > "$N3CAP/p3n3_spec.json"
            run_probe "$EVID/n3_p3_analyze.log" "$N3SNAP" \
                --mode analyze --p3n3-spec "$N3CAP/p3n3_spec.json" \
                --p3-out "$N3EVID/p3n3_readings.json" \
                --snapshot-root "$N3SNAP" --device cpu --seed 0
            record_step p3n3_analyze $?
        else
            record_step p3n3_analyze 8
        fi

        # ---- P4-n3 (CPU census on wb tree pipeline) ----------------------
        (
            cd "$N3SNAP" || exit 9
            "$PY" -u "$PROBE" --mode analyze --p4n3 \
                --p4-out "$N3EVID/p4n3_readings.json" \
                --snapshot-root "$N3SNAP" --device cpu --seed 0
        ) > "$EVID/n3_p4_analyze.log" 2>&1
        record_step p4n3_analyze $?

        # ---- P5-n3 (same audit guard limitation as P5) -------------------
        if grep -q "visible not in ('5','6','7')" "$AUDIT_N3" 2>/dev/null; then
            echo "[p5-n3] SKIPPED: same audit-tool index guard conflict"
            record_step p5n3 6
        else
            record_step p5n3 9   # guard absent but not implemented path
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Phase G: summary.md
# ---------------------------------------------------------------------------
"$PY" - "$EVID" "$STEP_STATUS" <<'PYEOF'
import json, os, sys
import time
evid = sys.argv[1]
steps = sys.argv[2]

def load(name):
    p = os.path.join(evid, name)
    return json.load(open(p)) if os.path.exists(p) else None

lines = ['# fw_v1 GPU autopsy + n3 package 机器摘要（watcher 自动生成 '
         + time.strftime('%Y-%m-%dT%H:%M:%S%z') + '）', '',
         '## 步骤状态（name:exit_code）', '', '`' + steps + '`', '']
s = load('v1_final_settlement.json')
if s:
    lines += ['## v1 终态结算（pts_bbox/KITTI/Overall_3D_moderate）', '',
              '- Peak-3 Mean = **%s**（epochs %s）' % (
                  s['peak3_mean'], s['peak3_epochs']),
              '- Best Val = **%s**（epoch %s）' % (
                  s['best_val'], s['best_epoch']),
              '- ep12-16 稳定性体检：mean %s / median %s（epochs %s）' % (
                  s['ep12_16_mean'], s['ep12_16_median'],
                  s['ep12_16_epochs']), '']
p1 = load('p1_readings.json')
if p1:
    lines += ['## P1 写头 AUC（v1 ep18, val 候选）', '',
              '- n_cand=%s pos=%s neg=%s' % (
                  p1['n_candidates'], p1['n_pos'], p1['n_neg']),
              '- AUC overall = **%s**' % p1['auc_overall']]
    for k, v in p1['auc_per_class'].items():
        lines.append('- AUC %s = %s（n=%s）' % (k, v['auc'], v['n']))
    lines.append('')
p1ext = load('p1ext_readings.json')
if p1ext:
    gap = p1ext.get('generalization_gap') or {}
    lines += ['## P1-ext 泛化差距（train vs val AUC, v1 ep18）', '',
              '- train AUC = %s / val AUC = %s / gap = %s' % (
                  p1ext.get('train_auc_overall'),
                  (p1ext.get('val_auc_overall') or {}).get('auc_overall')
                  if isinstance(p1ext.get('val_auc_overall'), dict)
                  else p1ext.get('val_auc_overall'),
                  gap.get('overall')), '']
p2 = load('p2_readings.json')
if p2:
    lines += ['## P2 负例四分解剖（neg=%s）' % p2['n_neg'], '']
    hdr = list(p2['neg_mode_x_class']
               [list(p2['neg_mode_x_class'])[0]])
    lines.append('|mode|' + '|'.join(hdr) + '|')
    lines.append('|---|' + '---|' * len(hdr))
    for mode, row in p2['neg_mode_x_class'].items():
        lines.append('|' + mode + '|' +
                     '|'.join(str(row[c]) for c in hdr) + '|')
    lines += ['', 'precedence: ' + p2['precedence'], '']
p3 = load('p3_readings.json')
if p3:
    lines += ['## P3\u2032 冻结特征线性持久性探针（v1）', '',
              '|arm|ep|fit_train_auc|val_auc|n_train|n_val|',
              '|---|---|---|---|---|---|']
    for e in p3['entries']:
        lines.append('|%s|%s|%s|%s|%s|%s|' % (
            e['arm'], e['epoch'], e['fit_train_auc'], e['val_auc'],
            e['n_train'], e['n_val']))
    lines += ['', '配对偏差：预登记 ep4/9/15 不在盘（v1 interval=2 偶数 '
              'epoch；对照盘清理后仅 ep12/18）→ 配对集 {12,18} + v1 单臂'
              '偶数全序列趋势（coordinator 批准 2026-12-02）。', '']
p4 = load('p4_readings.json')
if p4:
    lines += ['## P4 训练集负例盘点（pairs=%s neg=%s）' % (
        p4['n_pairs'], p4['n_neg']), '']
    hdr = list(p4['neg_mode_x_class'][list(p4['neg_mode_x_class'])[0]])
    lines.append('|mode|' + '|'.join(hdr) + '|')
    lines.append('|---|' + '---|' * len(hdr))
    for mode, row in p4['neg_mode_x_class'].items():
        lines.append('|' + mode + '|' +
                     '|'.join(str(row[c]) for c in hdr) + '|')
    lines.append('')
p5c = load('p5_v1_vs_base_readings.json')
if p5c:
    lines += ['## P5 pre-NMS 审计对比（v1 ep18 vs base ep18）', '',
              '|class|stage|v1|base|delta|', '|---|---|---|---|---|']
    for cls, stages in p5c['v1_vs_base'].items():
        for st, v in stages.items():
            lines.append('|%s|%s|%s|%s|%s|' % (
                cls, st, v['v1'], v['base'], v['delta']))
    lines.append('')
# ---- n3 package ----
n3 = os.path.join(evid, 'n3')
lines += ['## n3 包（跨卡诊断：n3/对照训练在 GPU6，捕获在 GPU5）', '']
p1n3 = load(os.path.join('n3', 'p1n3_readings.json')) \
    if os.path.exists(os.path.join(n3, 'p1n3_readings.json')) else None
if p1n3:
    lines += ['### P1-n3 双边头 AUC（%s）' % p1n3.get('ckpt'), '',
              '- n_cand=%s pos=%s neg=%s' % (
                  p1n3['n_candidates'], p1n3['n_pos'], p1n3['n_neg']),
              '- AUC pooled = **%s**' % p1n3['auc_overall']]
    for k, v in p1n3['auc_per_edge'].items():
        lines.append('- AUC edge %s = %s（n=%s pos=%s）' % (
            k, v['auc'], v['n'], v['n_pos']))
    lines += ['', 'labels = median-split residual（匹配对相对运动残差中位'
              '分割），非存续标签；keep/kill 门按 §262.5（AUC≈0.5 且 AP '
              '缺口不收窄 → 建议掐停）。', '']
p2n3 = load(os.path.join('n3', 'p2n3_readings.json')) \
    if os.path.exists(os.path.join(n3, 'p2n3_readings.json')) else None
if p2n3:
    lines += ['### P2-n3 负例四分解剖（neg=%s）' % p2n3['n_neg'], '']
    hdr = list(p2n3['neg_mode_x_class'][list(p2n3['neg_mode_x_class'])[0]])
    lines.append('|mode|' + '|'.join(hdr) + '|')
    lines.append('|---|' + '---|' * len(hdr))
    for mode, row in p2n3['neg_mode_x_class'].items():
        lines.append('|' + mode + '|' +
                     '|'.join(str(row[c]) for c in hdr) + '|')
    lines.append('')
p3n3 = load(os.path.join('n3', 'p3n3_readings.json')) \
    if os.path.exists(os.path.join(n3, 'p3n3_readings.json')) else None
if p3n3:
    lines += ['### P3-n3 冻结特征线性持久性探针', '',
              '|arm|ep|fit_train_auc|val_auc|n_train|n_val|',
              '|---|---|---|---|---|---|']
    for e in p3n3['entries']:
        lines.append('|%s|%s|%s|%s|%s|%s|' % (
            e['arm'], e['epoch'], e['fit_train_auc'], e['val_auc'],
            e['n_train'], e['n_val']))
    lines.append('')
p4n3 = load(os.path.join('n3', 'p4n3_readings.json')) \
    if os.path.exists(os.path.join(n3, 'p4n3_readings.json')) else None
if p4n3:
    lines += ['### P4-n3 writeback 树训练集盘点（pairs=%s neg=%s）' % (
        p4n3['n_pairs'], p4n3['n_neg']), '']
    hdr = list(p4n3['neg_mode_x_class'][list(p4n3['neg_mode_x_class'])[0]])
    lines.append('|mode|' + '|'.join(hdr) + '|')
    lines.append('|---|' + '---|' * len(hdr))
    for mode, row in p4n3['neg_mode_x_class'].items():
        lines.append('|' + mode + '|' +
                     '|'.join(str(row[c]) for c in hdr) + '|')
    lines += ['', 'vanished(source GT 未匹配) per class: %s' %
              p4n3.get('vanished_source_gt_per_class'), '']
lines += ['## 大文件落盘位置', '',
          '- captures: `/data/lurui/work_dirs/fw_v1_autopsy_20261202/`'
          '（p1/p3*.pt、n3/ 子目录、p5_audit_*）',
          '- 本目录仅存 readings JSON、日志与 summary']
open(os.path.join(evid, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
print('[summary] written')
PYEOF
record_step summary $?

echo "=== fw_v1_autopsy watcher end $(date -u '+%F %T') steps:$STEP_STATUS ==="
exit 0

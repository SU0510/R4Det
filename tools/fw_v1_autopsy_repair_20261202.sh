#!/bin/bash
# fw_v1_autopsy REPAIR pass (2026-12-02): re-run the v1-chain steps that
# failed in the first watcher run due to the img_metas nesting bug
# (fixed in tools/probe_fw_v1_autopsy_20261202.py at ~17:56 UTC) and the
# compat_cfg import (analyze_p4).  The n3 package is NOT repeated here
# (its steps ran after the fix and either succeeded or recorded their own
# status).  Idempotent: captures that already exist are skipped by the
# probe wrappers below.
set -u
WS=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
PROBE="$WS/tools/probe_fw_v1_autopsy_20261202.py"
V1DIR=/data/lurui/work_dirs/future_write_v1_18e_20261129
BASEDIR=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116
EVID="$WS/docs/evidence/fw_v1_autopsy_20261202"
CAPDIR=/data/lurui/work_dirs/fw_v1_autopsy_20261202
TARGET_UUID_PREFIX=GPU-31776cd7
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
STEP_STATUS=""
record_step() { echo "[repair] $1 exit=$2 ($(date -u '+%F %T'))"; STEP_STATUS="$STEP_STATUS $1:$2"; }

LOG="$EVID/repair.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== repair start $(date -u '+%F %T') ==="

# GPU5 UUID guard (same hard constraint as the watcher)
line=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1+0==5{print $2}')
case "$line" in "$TARGET_UUID_PREFIX"*) TARGET_UUID="$line" ;; *)
    echo "[abort] GPU5 uuid guard failed: '$line'"; exit 4 ;;
esac
n=$(nvidia-smi --id="$line" --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]')
if [ "$n" -gt 0 ]; then
    echo "[abort] GPU5 busy ($n compute procs)"; exit 4
fi
echo "[gpu] locked $TARGET_UUID"

run_probe() {
    local logpath="$1"; shift
    (
        cd "$SNAP" || exit 9
        CUDA_VISIBLE_DEVICES="$TARGET_UUID" "$PY" -u "$PROBE" "$@"
    ) > "$logpath" 2>&1 &
    local pid=$!
    sleep 5
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
            | grep -q "^CUDA_VISIBLE_DEVICES=$TARGET_UUID$"; then
        echo "[gpu-guard] pid $pid environ verified"
    fi
    wait "$pid"
}

# ---- P1 capture + analyze (+P2, +P1ext) ------------------------------------
P1_PT="$CAPDIR/p1_v1_ep18_capture.pt"
if [ ! -f "$P1_PT" ]; then
    run_probe "$EVID/p1_capture.log" \
        --mode capture --probe p1 --arm v1 \
        --ckpt "$V1DIR/epoch_18.pth" --out "$P1_PT" \
        --batch-size 2 --batches 0 --device cuda --seed 0
    record_step p1_capture $?
fi
if [ -f "$P1_PT" ]; then
    run_probe "$EVID/p1_analyze.log" \
        --mode analyze --p1-capture "$P1_PT" \
        --p1-out "$EVID/p1_readings.json" --device cpu --seed 0 \
        --train-capture "$CAPDIR/p3_v1_ep18_train.pt"
    record_step p1_p2_p1ext_analyze $?
fi

# ---- P3' captures (skip existing) ------------------------------------------
P3_SPEC="$CAPDIR/p3_spec.json"
[ -f "$P3_SPEC" ] || "$PY" - "$CAPDIR" > "$P3_SPEC" <<'PYEOF'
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

"$PY" - "$P3_SPEC" "$V1DIR" "$BASEDIR" > "$CAPDIR/p3_todo.txt" <<'PYEOF'
import json, os, sys
spec = json.load(open(sys.argv[1]))
v1d, based = sys.argv[2], sys.argv[3]
for it in spec:
    ck = os.path.join(v1d if it['arm'] == 'v1' else based,
                      f"epoch_{it['epoch']}.pth")
    if not os.path.exists(ck):
        print(f"SKIP {it['arm']} {it['epoch']}"); continue
    print(f"RUN {it['arm']} {it['epoch']} {ck}")
PYEOF

while read -r tag arm ep ck; do
    [ "$tag" = "RUN" ] || continue
    tr="$CAPDIR/p3_${arm}_ep${ep}_train.pt"
    va="$CAPDIR/p3_${arm}_ep${ep}_val.pt"
    if [ ! -f "$tr" ]; then
        run_probe "$EVID/p3_capture_${arm}_ep${ep}_train.log" \
            --mode capture --probe p3train --arm "$arm" \
            --ckpt "$ck" --out "$tr" --subset 400 --subset-seed 0 \
            --batch-size 2 --device cuda --seed 0 \
            || { record_step "p3_train_${arm}_ep${ep}" $?; continue; }
        record_step "p3_train_${arm}_ep${ep}" 0
    fi
    if [ ! -f "$va" ]; then
        run_probe "$EVID/p3_capture_${arm}_ep${ep}_val.log" \
            --mode capture --probe p3val --arm "$arm" \
            --ckpt "$ck" --out "$va" --batches 100 --batch-size 2 \
            --device cuda --seed 0 \
            || { record_step "p3_val_${arm}_ep${ep}" $?; continue; }
        record_step "p3_val_${arm}_ep${ep}" 0
    fi
done < "$CAPDIR/p3_todo.txt"

run_probe "$EVID/p3_analyze.log" \
    --mode analyze --p3-spec "$P3_SPEC" \
    --p3-out "$EVID/p3_readings.json" --device cpu --seed 0
record_step p3_analyze $?

# ---- P4 (CPU; the watcher's attempt predates the compat_cfg fix) -----------
if [ ! -f "$EVID/p4_readings.json" ]; then
    run_probe "$EVID/p4_analyze.log" \
        --mode analyze --p4 --p4-out "$EVID/p4_readings.json" \
        --device cpu --seed 0
    record_step p4_analyze $?
fi

# ---------------------------------------------------------------------------
# n3 package repair: P1-n3 full-val capture crashed at ~batch 620 on the
# DataLoader worker fd-transfer bug (fixed: workers=0); its analyze and the
# P3-n3 analyze failed on the spec-file-path bug (fixed).  The n3 trend
# captures (ep10/8/6/4/(2) train+val) already exist on disk.
# ---------------------------------------------------------------------------
N3SNAP=/data/lurui/source/r4det_e271dbe_writeback_20261113
N3DIR=/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree
N3CFG_REL=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3.py
N3EVID="$EVID/n3"
N3CAP="$CAPDIR/n3"
mkdir -p "$N3EVID" "$N3CAP"

N3CK=$(for e in $(seq 12 -2 2); do [ -f "$N3DIR/epoch_$e.pth" ] && { echo "$N3DIR/epoch_$e.pth"; break; }; done)
if [ -n "$N3CK" ] && [ ! -f "$N3CAP/p1n3_capture.pt" ]; then
    run_probe "$EVID/n3_p1_capture.log" \
        --mode capture --probe p1n3 \
        --arm-config "$N3SNAP/$N3CFG_REL" \
        --ckpt "$N3CK" --out "$N3CAP/p1n3_capture.pt" \
        --batch-size 2 --batches 0 --device cuda --seed 0 \
        --snapshot-root "$N3SNAP"
    record_step p1n3_capture $?
fi
if [ -f "$N3CAP/p1n3_capture.pt" ]; then
    run_probe "$EVID/n3_p1_analyze.log" \
        --mode analyze --p1n3-capture "$N3CAP/p1n3_capture.pt" \
        --p1-out "$N3EVID/p1n3_readings.json" \
        --snapshot-root "$N3SNAP" --device cpu --seed 0
    record_step p1n3_p2n3_analyze $?
fi

# P3-n3 analyze on existing trend captures (spec = existing files)
p3n3_entries=""
for e in 12 10 8 6 4 2; do
    tr="$N3CAP/p3_n3_ep${e}_train.pt"
    va="$N3CAP/p3_n3_ep${e}_val.pt"
    [ -f "$tr" ] && [ -f "$va" ] || continue
    item="{\"arm\":\"n3\",\"epoch\":$e,\"train_pt\":\"$tr\",\"val_pt\":\"$va\"}"
    if [ -z "$p3n3_entries" ]; then p3n3_entries="$item"; else
        p3n3_entries="$p3n3_entries,$item"; fi
done
if [ -n "$p3n3_entries" ]; then
    printf '[%s]' "$p3n3_entries" > "$N3CAP/p3n3_spec.json"
    run_probe "$EVID/n3_p3_analyze.log" \
        --mode analyze --p3n3-spec "$N3CAP/p3n3_spec.json" \
        --p3-out "$N3EVID/p3n3_readings.json" \
        --snapshot-root "$N3SNAP" --device cpu --seed 0
    record_step p3n3_analyze $?
fi

# ---- P4-n3 (rerun if missing) ----------------------------------------------
if [ ! -f "$N3EVID/p4n3_readings.json" ]; then
    (
        cd "$N3SNAP" || exit 9
        "$PY" -u "$PROBE" --mode analyze --p4n3 \
            --p4-out "$N3EVID/p4n3_readings.json" \
            --snapshot-root "$N3SNAP" --device cpu --seed 0
    ) > "$EVID/n3_p4_analyze.log" 2>&1
    record_step p4n3_analyze $?
fi

echo "=== repair end $(date -u '+%F %T') steps:$STEP_STATUS ==="
exit 0

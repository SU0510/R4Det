#!/bin/bash
# P5 preNMS audit retry (2026-12-03). Read-only execution of the laca-tree
# audit tool; fixes the prior FileNotFoundError by pre-creating parent dirs.
# GPU discipline: index<->UUID check before every launch phase; audit tool
# hard-requires literal index CUDA_VISIBLE_DEVICES in {5,6,7}; user-approved
# deviation logged in p5_index_uuid_deviation.log (index 5 == required UUID).
# GPUs 0-4/6/7 never touched. OMP<=4. Smoke (2 frames) before full runs.
set -u
WS=/home/lurui/workspace/R4Det
REPO=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
AUDIT="$REPO/tools/audit_pre_nms_recall_p5_20261203.py"
MERGE="$SNAP/tools/merge_pre_nms_audits.py"
CAPDIR=/data/lurui/work_dirs/fw_v1_autopsy_20261202
EVID="$WS/docs/evidence/fw_v1_autopsy_20261202"
V1CFG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py
BASECFG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py
V1CK=/data/lurui/work_dirs/future_write_v1_18e_20261129/epoch_18.pth
BASECK=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116/epoch_18.pth
REQ_UUID=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745

uuid_gate() {
    local got
    got=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 5 | tr -d ' ')
    if [ "$got" != "$REQ_UUID" ]; then
        echo "[$(date -u +%FT%TZ)] UUID GATE FAIL: index5=$got != $REQ_UUID" >> "$EVID/p5_retry_20261203.log"
        exit 4
    fi
    echo "[$(date -u +%FT%TZ)] UUID gate OK: index5 == $REQ_UUID (index<->UUID check passed; literal-index deviation per user-approved p5_index_uuid_deviation.log)" >> "$EVID/p5_retry_20261203.log"
}

wait_gpu5_free() {
    # 04:04:52 smoke OOMed on a transient foreign 23GB allocation on GPU5
    # (gone by 04:06); gate on free memory before every launch phase.
    local i used
    for i in $(seq 1 30); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5 | tr -d ' ')
        if [ "$used" -lt 2000 ]; then
            echo "[$(date -u +%FT%TZ)] GPU5 free (${used} MiB used)" >> "$EVID/p5_retry_20261203.log"
            return 0
        fi
        echo "[$(date -u +%FT%TZ)] GPU5 busy (${used} MiB used), waiting" >> "$EVID/p5_retry_20261203.log"
        sleep 60
    done
    echo "[$(date -u +%FT%TZ)] GPU5 still busy after 30min - abort" >> "$EVID/p5_retry_20261203.log"
    exit 4
}

run_shards() {  # tag cfg ck
    local tag="$1" cfg="$2" ck="$3" idx
    for idx in 0 1; do
        (
            cd "$SNAP" || exit 9
            CUDA_VISIBLE_DEVICES=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            TMPDIR=/data/lurui/tmp PYTHONPATH=$SNAP:$SNAP/tools:\
            timeout 21600 "$PY" -u "$AUDIT" --config "$cfg" \
                --checkpoint "$ck" \
                --out-dir "$CAPDIR/p5_audit_${tag}/shard${idx}" \
                --gpu-id 0 --workers 2 \
                --shard-index "$idx" --num-shards 2 --parity-interval 100
        ) > "$EVID/p5_${tag}_shard${idx}.log" 2>&1 &
    done
    wait
    local rc=0
    for idx in 0 1; do
        [ -f "$CAPDIR/p5_audit_${tag}/shard${idx}/report.json" ] || rc=1
    done
    if [ "$rc" = 0 ]; then
        rm -rf "$CAPDIR/p5_audit_${tag}/merged"
        "$PY" "$MERGE" \
            --shards "$CAPDIR/p5_audit_${tag}/shard0/report.json" \
                     "$CAPDIR/p5_audit_${tag}/shard1/report.json" \
            --out-dir "$CAPDIR/p5_audit_${tag}/merged" \
            > "$EVID/p5_${tag}_merge.log" 2>&1 || rc=1
        cp "$CAPDIR/p5_audit_${tag}/merged/summary.md" \
           "$EVID/p5_${tag}_summary.md" 2>/dev/null
    fi
    echo "[$(date -u +%FT%TZ)] p5_${tag} rc=$rc" >> "$EVID/p5_retry_20261203.log"
    return "$rc"
}

uuid_gate
wait_gpu5_free

# Checkpoint note (2026-12-03): v1 epoch_18.pth contains one extra key
# pts_bbox_head.sgcb_refiner._kpt_units (saved by the training-time module
# registration; current sgcb_head.py registers it persistent=False). Its
# value is bit-identical to the constant _KEYPOINT_LOCAL_UNITS the model
# re-registers at construction, so the derived stripped copy below is
# value-preserving; the audit tool's own bit-exact load gate verifies all
# remaining keys. src sha256 4352f9d1...b50cd -> dst f6545b28...40361.
# Base ckpt has no such key and is audited from the original path.
V1CK_AUDIT=/data/lurui/tmp/p5_retry_20261203/epoch_18_kptstripped.pth

# ---- smoke: 2 frames, v1 config -------------------------------------------
rm -rf "$CAPDIR/p5_audit_smoke_v1/smoke"
(
    cd "$SNAP" || exit 9
    CUDA_VISIBLE_DEVICES=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    TMPDIR=/data/lurui/tmp PYTHONPATH=$SNAP:$SNAP/tools:\
    timeout 3600 "$PY" -u "$AUDIT" --config "$V1CFG" --checkpoint "$V1CK_AUDIT" \
        --out-dir "$CAPDIR/p5_audit_smoke_v1/smoke" --gpu-id 0 \
        --workers 0 --limit 2 --shard-index 0 --num-shards 1 \
        --parity-interval 1
) > "$EVID/p5_smoke_v1.log" 2>&1
if ! "$PY" -c "import json,sys; d=json.load(open('$CAPDIR/p5_audit_smoke_v1/smoke/report.json')); sys.exit(0 if d.get('status')=='complete' and d.get('n_frames')==2 and d.get('parity_checks',0)>=1 else 1)" 2>/dev/null; then
    echo "[$(date -u +%FT%TZ)] SMOKE FAIL - aborting before full audit" >> "$EVID/p5_retry_20261203.log"
    exit 5
fi
echo "[$(date -u +%FT%TZ)] smoke PASS (2 frames, parity ok)" >> "$EVID/p5_retry_20261203.log"

# ---- full audits: v1 then base --------------------------------------------
uuid_gate
wait_gpu5_free
if run_shards v1_ep18 "$V1CFG" "$V1CK_AUDIT"; then
    echo "[$(date -u +%FT%TZ)] v1_ep18 audit complete" >> "$EVID/p5_retry_20261203.log"
else
    echo "[$(date -u +%FT%TZ)] v1_ep18 audit FAILED" >> "$EVID/p5_retry_20261203.log"
fi

uuid_gate
wait_gpu5_free
if run_shards base_ep18 "$BASECFG" "$BASECK"; then
    echo "[$(date -u +%FT%TZ)] base_ep18 audit complete" >> "$EVID/p5_retry_20261203.log"
else
    echo "[$(date -u +%FT%TZ)] base_ep18 audit FAILED" >> "$EVID/p5_retry_20261203.log"
fi
echo "[$(date -u +%FT%TZ)] P5 retry done" >> "$EVID/p5_retry_20261203.log"

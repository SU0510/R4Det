#!/bin/bash
# fw_v1_autopsy FINISH pass (2026-12-03): the three remaining items after
# §263 (user re-ran v1 readings with the analysis fixes, commit 6bb791a).
#  1. n3 P1 full-val capture re-run (last attempt died at ~batch 620 on the
#     DataLoader worker fd-transfer bug; probe now loads single-process,
#     workers=0) + P1-n3/P2-n3 analyze (per-edge AUC).
#  2. P5 unlock: the audit tool hard-checks CUDA_VISIBLE_DEVICES against the
#     literal indices '5'/'6'/'7'.  User-approved resolution (2026-12-03):
#     the intent of the UUID constraint is RELIABLE mapping, not the literal
#     string -- so we FIRST verify with nvidia-smi that index5's UUID equals
#     the target GPU-31776cd7-... and log the check (timestamp+UUID) as the
#     deviation note, THEN launch the audit with CUDA_VISIBLE_DEVICES=5.
#     v1 ep18 + control ep18, 2 shards each, §259.4 evidence layout.
#  3. p3n3 analyze retry (spec-path bug fixed; trend captures exist).
#  Then regenerate summary.md with ALL readings (v1 + n3 + P5).
set -u
WS=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
N3SNAP=/data/lurui/source/r4det_e271dbe_writeback_20261113
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
PROBE="$WS/tools/probe_fw_v1_autopsy_20261202.py"
AUDIT="$SNAP/tools/audit_pre_nms_recall.py"
MERGE="$SNAP/tools/merge_pre_nms_audits.py"
V1DIR=/data/lurui/work_dirs/future_write_v1_18e_20261129
BASEDIR=/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116
N3DIR=/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree
N3CFG_REL=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3.py
EVID="$WS/docs/evidence/fw_v1_autopsy_20261202"
CAPDIR=/data/lurui/work_dirs/fw_v1_autopsy_20261202
N3EVID="$EVID/n3"; N3CAP="$CAPDIR/n3"
GPU5_UUID_PREFIX=GPU-31776cd7
mkdir -p "$EVID" "$N3EVID" "$N3CAP"
LOG="$EVID/finish.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== finish start $(date -u '+%F %T') ==="
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=/data/lurui/tmp
STEP_STATUS=""
record_step() { echo "[step] $1 exit=$2 ($(date -u '+%F %T'))"; STEP_STATUS="$STEP_STATUS $1:$2"; }

# --- GPU5 guard: index5 UUID must equal the target, GPU must be free -------
line=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1+0==5{print $2}')
case "$line" in "$GPU5_UUID_PREFIX"*) TARGET_UUID="$line" ;; *)
    echo "[abort] index5 uuid mismatch: '$line'"; exit 4 ;;
esac
n=$(nvidia-smi --id="$line" --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]')
[ "$n" -gt 0 ] && { echo "[abort] GPU5 busy"; exit 4; }
echo "[gpu] index5 UUID verified = $TARGET_UUID ($(date -u '+%F %T'))"

run_probe() {
    local logpath="$1" snapshot="$2"; shift 2
    (
        cd "$snapshot" || exit 9
        CUDA_VISIBLE_DEVICES="$TARGET_UUID" "$PY" -u "$PROBE" "$@"
    ) > "$logpath" 2>&1 &
    local pid=$!
    sleep 5
    tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
        | grep -q "^CUDA_VISIBLE_DEVICES=$TARGET_UUID$" \
        && echo "[gpu-guard] pid $pid environ verified" \
        || echo "[gpu-guard] WARNING pid $pid environ mismatch"
    wait "$pid"
}

# ---------------------------------------------------------------------------
# Task 1: n3 P1 full-val capture + P1-n3/P2-n3 analyze
# ---------------------------------------------------------------------------
N3CK=$(for e in $(seq 12 -2 2); do [ -f "$N3DIR/epoch_$e.pth" ] && { echo "$N3DIR/epoch_$e.pth"; break; }; done)
N3EP=$(basename "$N3CK" .pth | sed 's/epoch_//')
echo "[n3] using n3 ckpt $N3CK (ep$N3EP)"
if [ ! -f "$N3CAP/p1n3_capture.pt" ]; then
    run_probe "$EVID/n3_p1_capture.log" "$N3SNAP" \
        --mode capture --probe p1n3 \
        --arm-config "$N3SNAP/$N3CFG_REL" \
        --ckpt "$N3CK" --out "$N3CAP/p1n3_capture.pt" \
        --batch-size 2 --batches 0 --device cuda --seed 0 \
        --snapshot-root "$N3SNAP"
    record_step p1n3_capture $?
fi
if [ -f "$N3CAP/p1n3_capture.pt" ]; then
    run_probe "$EVID/n3_p1_analyze.log" "$N3SNAP" \
        --mode analyze --p1n3-capture "$N3CAP/p1n3_capture.pt" \
        --p1-out "$N3EVID/p1n3_readings.json" \
        --snapshot-root "$N3SNAP" --device cpu --seed 0
    record_step p1n3_p2n3_analyze $?
fi

# ---------------------------------------------------------------------------
# Task 3: p3n3 analyze on existing trend captures (spec file path)
# ---------------------------------------------------------------------------
entries=""
for e in 12 10 8 6 4 2; do
    tr="$N3CAP/p3_n3_ep${e}_train.pt"; va="$N3CAP/p3_n3_ep${e}_val.pt"
    [ -f "$tr" ] && [ -f "$va" ] || continue
    item="{\"arm\":\"n3\",\"epoch\":$e,\"train_pt\":\"$tr\",\"val_pt\":\"$va\"}"
    if [ -z "$entries" ]; then entries="$item"; else entries="$entries,$item"; fi
done
if [ -n "$entries" ]; then
    printf '[%s]' "$entries" > "$N3CAP/p3n3_spec.json"
    run_probe "$EVID/n3_p3_analyze.log" "$N3SNAP" \
        --mode analyze --p3n3-spec "$N3CAP/p3n3_spec.json" \
        --p3-out "$N3EVID/p3n3_readings.json" \
        --snapshot-root "$N3SNAP" --device cpu --seed 0
    record_step p3n3_analyze $?
fi
# pairing note: control (gpu6base_det, wb tree) retains only epoch_18 while
# n3 is <=ep12 -> no common paired ckpt; n3-only trend is the current basis.

# ---------------------------------------------------------------------------
# Task 2: P5 pre-NMS audits with the approved index-mapping deviation
# ---------------------------------------------------------------------------
P5_NOTE="$EVID/p5_index_uuid_deviation.log"
{
    echo "P5 deviation note ($(date -u '+%F %T')):"
    echo "  user-approved resolution: verify index<->UUID before launch"
    echo "  nvidia-smi index5 UUID = $TARGET_UUID"
    echo "  matches prefix $GPU5_UUID_PREFIX -> CUDA_VISIBLE_DEVICES=5 used"
    echo "  for the audit tool (literal-index guard), GPUs 0-4/6/7 untouched."
} > "$P5_NOTE"
cat "$P5_NOTE"

run_audit() {  # run_audit <tag> <config> <ckpt>
    local tag="$1" cfg="$2" ck="$3"
    local root="$CAPDIR/p5_audit_${tag}"
    mkdir -p "$root"
    local idx sh
    for idx in 0 1; do
        sh="$root/shard$idx"
        rm -rf "$sh"
        (
            cd "$SNAP" || exit 9
            CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            TMPDIR=/data/lurui/tmp timeout 5400 "$PY" -u "$AUDIT" \
                --config "$cfg" --checkpoint "$ck" --out-dir "$sh" \
                --gpu-id 0 --workers 2 --shard-index "$idx" --num-shards 2 \
                --parity-interval 100
        ) > "$EVID/p5_${tag}_shard${idx}.log" 2>&1 &
    done
    wait
    local rc=0
    for idx in 0 1; do
        [ -f "$root/shard$idx/report.json" ] || { echo "[p5:$tag] shard $idx missing report.json"; rc=1; }
    done
    if [ "$rc" = "0" ]; then
        rm -rf "$root/merged"
        "$PY" "$MERGE" --shards "$root/shard0/report.json" \
            "$root/shard1/report.json" --out-dir "$root/merged" \
            > "$EVID/p5_${tag}_merge.log" 2>&1 || rc=1
        cp "$root/merged/summary.md" "$EVID/p5_${tag}_summary.md" 2>/dev/null
    fi
    record_step "p5_$tag" "$rc"
}

if [ -f "$V1DIR/epoch_18.pth" ]; then
    run_audit v1_ep18 "configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py" "$V1DIR/epoch_18.pth"
fi
if [ -f "$BASEDIR/epoch_18.pth" ]; then
    run_audit base_ep18 "configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py" "$BASEDIR/epoch_18.pth"
fi

# P5 v1-vs-base per-stage comparison
"$PY" - "$CAPDIR/p5_audit_v1_ep18/merged/report.json" \
       "$CAPDIR/p5_audit_base_ep18/merged/report.json" \
       "$EVID/p5_v1_vs_base_readings.json" <<'PYEOF'
import json, sys
try:
    a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
except Exception as exc:
    print('[p5-compare] inputs missing:', exc); sys.exit(0)
stages = ('raw', 'pre_nms', 'score_eligible', 'after_nms', 'post_nms')
out = dict(schema='fw_v1_autopsy_p5cmp_v1',
           note='geometry_mixed coverage per stage; diagnostic, NOT '
                'official moderate recall; v1 ep18 vs control ep18, '
                'literal-index launch after index<->UUID verification')
out['v1_vs_base'] = {}
for cls in ('Pedestrian', 'Cyclist', 'Car', 'Truck'):
    sa = a['aggregate']['by_class'][cls]['stages']
    sb = b['aggregate']['by_class'][cls]['stages']
    out['v1_vs_base'][cls] = {
        s: dict(v1=sa[s]['geometry_mixed'], base=sb[s]['geometry_mixed'],
                delta=(sa[s]['geometry_mixed'] - sb[s]['geometry_mixed']
                       if sa[s]['geometry_mixed'] is not None and
                       sb[s]['geometry_mixed'] is not None else None))
        for s in stages}
json.dump(out, open(sys.argv[3], 'w'), indent=2, sort_keys=True)
print('[p5-compare]', json.dumps(
    {c: out['v1_vs_base'][c]['pre_nms'] for c in out['v1_vs_base']}))
PYEOF
record_step p5_compare $?

echo "=== finish end $(date -u '+%F %T') steps:$STEP_STATUS ==="
exit 0

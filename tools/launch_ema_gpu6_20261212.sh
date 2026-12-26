#!/usr/bin/env bash
# EMA arm protective launch on GPU6 — 2026-12-12.
#
# Prereg: docs/ema_prereg_20261212.md (gates frozen there). Paired design:
# EMAHook (mmcv 1.7.1) touches no RNG, so the raw trajectory must stay
# bit-identical to trunk n3pkg (same GPU6/config/seed); the logged val curve is
# the EMA curve, trunk's recorded raw curve is the control.
# Single variable vs trunk n3pkg: custom_hooks += EMAHook (momentum 0.0002).
#
# fw family protocol: NON-distributed launch (DDP x reentrant checkpoint
# conflict, section 297); --deterministic --seed 0 via the runner; snapshot =
# pure copy of the main repo commit (rule 11; created by cp -a excluding .git
# BEFORE running this script), freshness asserted with require_snapshot_fresh.sh.
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_ema_20261212
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg_ema.py
WORK_DIR=/data/lurui/work_dirs/ema_n3pkg_18e_seed0_gpu6_20261212
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
MAIN=/home/lurui/workspace/R4Det

# snapshot freshness gate (rule 11 section 5)
"$MAIN/tools/require_snapshot_fresh.sh" "$SNAPSHOT" "$MAIN"

# fresh work_dir assertion (never launch into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# target GPU must be actually free (ghost CUDA context guard)
GPU_USED=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F', ' -v u="$GPU6_UUID" '$1==u{print $2}')
if [ "${GPU_USED:-99999}" -gt 2000 ]; then
    echo "REFUSING: GPU6 still holds ${GPU_USED} MiB" >&2
    exit 1
fi
# snapshot sanity
if [ -e "$SNAPSHOT/.git" ]; then
    echo "REFUSING: snapshot still carries .git" >&2
    exit 1
fi
test -x "$SNAPSHOT/tools/run_arm_systemd_nondist.sh"
test -x "$SNAPSHOT/tools/require_snapshot_fresh.sh"
test -f "$SNAPSHOT/$CONFIG"
# the arm variable must be IN the config
grep -q "type='EMAHook'" "$SNAPSHOT/$CONFIG" || {
    echo "REFUSING: config lacks the EMAHook (the arm variable)" >&2
    exit 1
}
grep -q "priority='ABOVE_NORMAL'" "$SNAPSHOT/$CONFIG" || {
    echo "REFUSING: EMAHook lacks priority=ABOVE_NORMAL (must swap before EvalHook)" >&2
    exit 1
}
# the KL scale scheduler must survive the custom_hooks override
grep -q "KLScaleSchedulerHook" "$SNAPSHOT/$CONFIG" || {
    echo "REFUSING: config lost KLScaleSchedulerHook (custom_hooks override)" >&2
    exit 1
}
# parent chain intact and identical to trunk n3pkg except the hook
_BASE_REL=$(grep -oE "_base_ = '\./([^']+)'" "$SNAPSHOT/$CONFIG" | head -1 | sed "s/_base_ = '\.\///;s/'\$//")
_PARENT=$(dirname "$SNAPSHOT/$CONFIG")/"$_BASE_REL"
test -f "$_PARENT" || { echo "REFUSING: parent config missing: $_PARENT" >&2; exit 1; }
grep -q "neg_filter=True" "$_PARENT" || {
    echo "REFUSING: parent is not the trunk n3pkg chain (lacks neg_filter=True)" >&2
    exit 1
}
# lineage files must exist at launch time
_LOAD_FROM=$(grep -oE "load_from = '[^']+'" "$SNAPSHOT/$CONFIG" | cut -d"'" -f2 || true)
if [ -n "$_LOAD_FROM" ] && [ ! -f "$_LOAD_FROM" ]; then
    echo "REFUSING: config load_from missing: $_LOAD_FROM" >&2
    exit 1
fi

systemd-run --user --unit=ema-gpu6 \
    --property WorkingDirectory="$SNAPSHOT" \
    --property Environment="CUDA_VISIBLE_DEVICES=$GPU6_UUID" \
    --property Environment="TMPDIR=/data/lurui/tmp" \
    --property Environment="PYTHONPATH=$SNAPSHOT" \
    --property Environment="OMP_NUM_THREADS=8" \
    --property Restart=on-failure \
    --property RestartSec=30s \
    --property StartLimitIntervalSec=600 \
    --property StartLimitBurst=3 \
    "$SNAPSHOT/tools/run_arm_systemd_nondist.sh" "$CONFIG" "$WORK_DIR"

echo "ema-gpu6 transient unit created; post-launch acceptance:"
echo "  systemctl --user status ema-gpu6"
echo "  cat /proc/\$(systemctl --user show ema-gpu6 -p MainPID --value)/cgroup"

#!/usr/bin/env bash
# fw BPTT k=2 arm protective launch on GPU7 — 2026-12-11.
#
# Prereg: docs/fw_bptt2_prereg_20261211.md (gates frozen there):
#   M1 state temporal AUC vs fwnats01 matched control (no regression +
#   rising trajectory); M2 guard ledger re-measurement (det_band input);
#   AP harm line Peak-3 -1.0 vs fwnats01/dkpdet 45.0699; speed gate
#   <= 3.2 s/iter (50-iter smoke); std double-saturation poison sentinel.
# Single variable vs fwnats01: model.rssm_bptt_steps 0 -> 2.
#
# fw family protocol: NON-distributed launch (DDP x reentrant checkpoint
# structural conflict, section 297); --deterministic --seed 0 via the
# runner; snapshot = pure copy of the main repo commit (rule 11; create
# with cp -a excluding .git BEFORE running this script).
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_fwbptt2_20261211
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fwv2ab_freenats01_bptt2_18e.py
WORK_DIR=/data/lurui/work_dirs/fwbptt2_18e_seed0_gpu7_20261211
GPU7_UUID=GPU-a29849fe-add2-351c-878e-b6b103bb091e

# fresh work_dir assertion (never launch into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# target GPU must be actually free (ghost CUDA context guard, section 303)
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 7)
if [ "${GPU_USED:-99999}" -gt 2000 ]; then
    echo "REFUSING: GPU7 still holds ${GPU_USED} MiB (ghost CUDA context?" >&2
    echo "  release with: sudo fuser -k /dev/nvidia7  # or gpu-reset" >&2
    exit 1
fi
# snapshot sanity: no .git pointer, runner+config chain intact
if [ -e "$SNAPSHOT/.git" ]; then
    echo "REFUSING: snapshot still carries .git" >&2
    exit 1
fi
test -x "$SNAPSHOT/tools/run_arm_systemd_nondist.sh"
test -f "$SNAPSHOT/$CONFIG"
# the arm variable must be IN the config
grep -q "rssm_bptt_steps=2" "$SNAPSHOT/$CONFIG" || {
    echo "REFUSING: config lacks rssm_bptt_steps=2 (the arm variable)" >&2
    exit 1
}
# parent chain (freenats01 child -> fwv2ab parent) carries guard/D2/floor
_CFGDIR=$(dirname "$SNAPSHOT/$CONFIG")
_BASE_REL=$(grep -oE "_base_ = '\./([^']+)'" "$SNAPSHOT/$CONFIG" | head -1 | sed "s/_base_ = '\.\///;s/'\$//")
_PARENT="$_CFGDIR/$_BASE_REL"
test -f "$_PARENT" || { echo "REFUSING: parent config missing: $_PARENT" >&2; exit 1; }
grep -q "free_nats=0.1" "$_PARENT" || {
    echo "REFUSING: parent lacks free_nats=0.1 (protocol must match fwnats01)" >&2
    exit 1
}
# guard/D2/hook blocks live in the GRANDPARENT (fwv2ab_24e); resolve one
# more _base_ level (the fwnats01 child only overrides free_nats)
_BASE2_REL=$(grep -oE "_base_ = '\./([^']+)'" "$_PARENT" | head -1 | sed "s/_base_ = '\.\///;s/'\$//")
_GP="$_CFGDIR/$_BASE2_REL"
test -f "$_GP" || { echo "REFUSING: grandparent config missing: $_GP" >&2; exit 1; }
grep -q "class_grad_guard" "$SNAPSHOT/$CONFIG" "$_PARENT" "$_GP" || {
    echo "REFUSING: config chain lacks the guard block" >&2
    exit 1
}
grep -q "miss_weight" "$SNAPSHOT/$CONFIG" "$_PARENT" "$_GP" || {
    echo "REFUSING: config chain lacks the miss_weight block (D2)" >&2
    exit 1
}
grep -q "FWE2CurriculumHook" "$SNAPSHOT/$CONFIG" "$_PARENT" "$_GP" || {
    echo "REFUSING: config chain lacks the curriculum hook" >&2
    exit 1
}
# the live-graph write branch must be in the snapshot fusion + detector
grep -q "accepts_future_write_bptt" \
    "$SNAPSHOT/mmdet3d/models/fusion_layers/rssm_fusion.py" || {
    echo "REFUSING: snapshot rssm_fusion.py lacks the BPTT live-graph branch" >&2
    exit 1
}
grep -q "accepts_future_write_bptt" "$SNAPSHOT/mmdet3d/models/detectors/R4Det.py" || {
    echo "REFUSING: snapshot R4Det.py lacks the BPTT gate lift" >&2
    exit 1
}
test -f "$SNAPSHOT/me_rssm/fw_guard.py" || {
    echo "REFUSING: snapshot lacks me_rssm/fw_guard.py" >&2
    exit 1
}
test -f "$SNAPSHOT/me_rssm/fw_miss_weight.py" || {
    echo "REFUSING: snapshot lacks me_rssm/fw_miss_weight.py" >&2
    exit 1
}
test -f "$SNAPSHOT/mmdet3d/core/hook/fw_curriculum_hook.py" || {
    echo "REFUSING: snapshot lacks the curriculum hook" >&2
    exit 1
}
# config lineage files (load_from etc.) must exist at launch time
_LOAD_FROM=$(grep -oE "load_from = '[^']+'" "$SNAPSHOT/$CONFIG" | cut -d"'" -f2 || true)
if [ -n "$_LOAD_FROM" ] && [ ! -f "$_LOAD_FROM" ]; then
    echo "REFUSING: config load_from missing: $_LOAD_FROM" >&2
    exit 1
fi

systemd-run --user --unit=fwbptt2-gpu7 \
    --property WorkingDirectory="$SNAPSHOT" \
    --property Environment="CUDA_VISIBLE_DEVICES=$GPU7_UUID" \
    --property Environment="TMPDIR=/data/lurui/tmp" \
    --property Environment="PYTHONPATH=$SNAPSHOT" \
    --property Environment="OMP_NUM_THREADS=8" \
    --property Restart=on-failure \
    --property RestartSec=30s \
    --property StartLimitIntervalSec=600 \
    --property StartLimitBurst=3 \
    "$SNAPSHOT/tools/run_arm_systemd_nondist.sh" "$CONFIG" "$WORK_DIR"

echo "fwbptt2-gpu7 transient unit created; run post-launch acceptance:"
echo "  systemctl --user status fwbptt2-gpu7"
echo "  cat /proc/\$(systemctl --user show fwbptt2-gpu7 -p MainPID --value)/cgroup"

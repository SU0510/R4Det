#!/usr/bin/env bash
# FW v2 method arm (A curriculum + B class-gradient guard, 24e) protective
# launch on GPU5 — 2026-12-10.
#
# Prereg: docs/fw_v2_design_20261210.md section 5 (gates frozen there):
#   Peak-3 >= fwv1+1.0 (47.6) = v2 holds; >= fwv1-0.5 = harmless;
#   per-class Cyc repair; mechanism gate = E2 AUC no longer erodes.
# Same-card control: fwv1 46.6240 (GPU5, future_write_v1_18e_20261129).
#
# fw family protocol: NON-distributed launch (DDP x reentrant checkpoint
# structural conflict, section 297); --deterministic --seed 0 via the
# runner; snapshot = pure copy of the main repo commit (rule 11; create
# with cp -a excluding .git BEFORE running this script).
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_freenats01_20261210
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fwv2ab_freenats01_18e.py
WORK_DIR=/data/lurui/work_dirs/fwnats01_18e_seed0_gpu7_20261210
GPU7_UUID=GPU-a29849fe-add2-351c-878e-b6b103bb091e

# fresh work_dir assertion (never launch into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# target GPU must be actually free (a dead-but-held CUDA context from a
# SIGKILLed probe run will OOM every restart until StartLimit trips —
# section 303: nvidia-smi lists the ghost pid, /proc has no such entry)
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 7)
if [ "${GPU_USED:-99999}" -gt 2000 ]; then
    echo "REFUSING: GPU7 still holds ${GPU_USED} MiB (ghost CUDA context?" >&2
    echo "  release with: sudo fuser -k /dev/nvidia5  # or gpu-reset" >&2
    exit 1
fi
# snapshot sanity: no .git pointer, runner+config+guard in place,
# BN wrapper + guard module + curriculum hook present
if [ -e "$SNAPSHOT/.git" ]; then
    echo "REFUSING: snapshot still carries .git" >&2
    exit 1
fi
test -x "$SNAPSHOT/tools/run_arm_systemd_nondist.sh"
test -f "$SNAPSHOT/$CONFIG"
grep -q "_forward_future_write_impl" \
    "$SNAPSHOT/mmdet3d/models/fusion_layers/rssm_fusion.py" || {
    echo "REFUSING: snapshot rssm_fusion.py lacks the BN-closure wrapper" >&2
    exit 1
}
test -f "$SNAPSHOT/me_rssm/fw_guard.py" || {
    echo "REFUSING: snapshot lacks me_rssm/fw_guard.py (component B)" >&2
    exit 1
}
test -f "$SNAPSHOT/me_rssm/fw_miss_weight.py" || {
    echo "REFUSING: snapshot lacks me_rssm/fw_miss_weight.py (component D2)" >&2
    exit 1
}
test -f "$SNAPSHOT/mmdet3d/core/hook/fw_curriculum_hook.py" || {
    echo "REFUSING: snapshot lacks the curriculum hook (component A)" >&2
    exit 1
}
# free_nats arm: the child config only overrides free_nats -- the guard/
# miss_weight/hook blocks live in the PARENT (fwv2ab_24e) via _base_.
grep -q "free_nats=0.1" "$SNAPSHOT/$CONFIG" || {
    echo "REFUSING: config lacks the free_nats=0.1 override (the arm variable)" >&2
    exit 1
}
_CFGDIR=$(dirname "$SNAPSHOT/$CONFIG")
_BASE_REL=$(grep -oE "_base_ = '\./([^']+)'" "$SNAPSHOT/$CONFIG" | head -1 | sed "s/_base_ = '\.\///;s/'\$//")
_PARENT="$_CFGDIR/$_BASE_REL"
test -f "$_PARENT" || { echo "REFUSING: parent config missing: $_PARENT" >&2; exit 1; }
grep -q "class_grad_guard" "$_PARENT" || {
    echo "REFUSING: parent config lacks the guard block" >&2
    exit 1
}
grep -q "miss_weight" "$_PARENT" || {
    echo "REFUSING: parent config lacks the miss_weight block (component D2)" >&2
    exit 1
}
grep -q "FWE2CurriculumHook" "$SNAPSHOT/$CONFIG" "$_PARENT" || {
    echo "REFUSING: config chain lacks the curriculum hook" >&2
    exit 1
}
# config lineage files (load_from etc.) must exist at launch time -- the
# snapshot config may reference workspace paths (§303 caveat: pretrained
# weights are a one-time startup read, but the launch must fail loudly
# rather than train from random init silently)
# || true: the child config may not restate load_from (it lives in the
# base chain) -- an empty result skips the check instead of killing the
# script under pipefail
_LOAD_FROM=$(grep -oE "load_from = '[^']+'" "$SNAPSHOT/$CONFIG" | cut -d"'" -f2 || true)
if [ -n "$_LOAD_FROM" ] && [ ! -f "$_LOAD_FROM" ]; then
    echo "REFUSING: config load_from missing: $_LOAD_FROM" >&2
    exit 1
fi

systemd-run --user --unit=fwnats01-gpu7 \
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

echo "fwnats01-gpu7 transient unit created; run post-launch acceptance:"
echo "  systemctl --user status fwnats01-gpu7"
echo "  cat /proc/\$(systemctl --user show fwnats01-gpu7 -p MainPID --value)/cgroup"

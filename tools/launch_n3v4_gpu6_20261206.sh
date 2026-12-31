#!/usr/bin/env bash
# n3v4 (BN-closure fix arm) protective launch (PREPARED, NOT EXECUTED).
#
# Prereg docs/n3v4_bnclosure_prereg_20261206.md section 10 (v3, 52d4bfe):
# fresh full 18e on GPU6; the ONLY variable vs n3v3 is the rssm_fusion.py
# BN-closure code (main repo commit 8d00793; snapshot = pure copy of that
# code, no .git).  Section 4 item 7 machinery: systemd transient unit
# `n3v4-18e`, GPU6 UUID lock, non-distributed (run_arm_systemd_nondist.sh,
# section 266), TMPDIR pinned, Restart=on-failure/30s, StartLimit 600s/3,
# --deterministic --seed 0, fresh work_dir.  The config is the n3v3 config
# VERBATIM (protocol audit: byte-identical, section 288 item 5).
#
# Prerequisites to re-verify BEFORE executing (main thread's launch order):
#   - loginctl show-user lurui -p Linger = yes
#   - GPU6 free, uuid GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2
#     (nvidia-smi --query-gpu=uuid,memory.used --format=csv)
#   - /data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206 does NOT exist
#   - snapshot self-check smoke PASS (2026-12-06: ep8 ckpt + snapshot code,
#     2 batches / 4 write calls, W1=0 W2=0 zero drift,
#     docs/evidence/n3v4_bnclosure_20261206/n3v4_snapshot_selfcheck_ep8.json)
#
# Run AFTER the main thread's launch order, from any directory (paths are
# absolute; the unit's WorkingDirectory is the n3v4 snapshot root):
#   bash /data/lurui/source/r4det_n3v4_20261206/tools/launch_n3v4_gpu6_20261206.sh
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_n3v4_20261206
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
WORK_DIR=/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2

# fresh work_dir assertion (never launch into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# snapshot sanity: no .git pointer, launcher+runner present, config in place
if [ -e "$SNAPSHOT/.git" ]; then
    echo "REFUSING: snapshot still carries .git" >&2
    exit 1
fi
test -x "$SNAPSHOT/tools/run_arm_systemd_nondist.sh"
test -f "$SNAPSHOT/$CONFIG"
# BN-closure code must be the fixed version (state-neutral wrapper present)
grep -q "_forward_future_write_impl" \
    "$SNAPSHOT/mmdet3d/models/fusion_layers/rssm_fusion.py" || {
    echo "REFUSING: snapshot rssm_fusion.py lacks the BN-closure wrapper" >&2
    exit 1
}

systemd-run --user --unit=n3v4-18e \
    --property WorkingDirectory="$SNAPSHOT" \
    --property Environment="CUDA_VISIBLE_DEVICES=$GPU6_UUID" \
    --property Environment="TMPDIR=/data/lurui/tmp" \
    --property Environment="OMP_NUM_THREADS=8" \
    --property Restart=on-failure \
    --property RestartSec=30s \
    --property StartLimitIntervalSec=600 \
    --property StartLimitBurst=3 \
    "$SNAPSHOT/tools/run_arm_systemd_nondist.sh" "$CONFIG" "$WORK_DIR"

echo "n3v4-18e transient unit created; run the post-launch acceptance:"
echo "  systemctl --user status n3v4-18e"
echo "  cat /proc/\$(systemctl --user show -p MainPID --value n3v4-18e)/cgroup"
echo "  # expect user@1001.service/app.slice/..."
echo "  nvidia-smi --query-gpu=uuid,memory.used --format=csv | grep $GPU6_UUID"

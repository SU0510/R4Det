#!/usr/bin/env bash
# fwv1-h2 protective launch (PREPARED, NOT EXECUTED by the acceptance pass).
#
# Prereg docs/fw_h2_prereg_20261206.md section 4 item 7: systemd transient
# unit `h2-18e`, GPU5 UUID lock, non-distributed (run_arm_systemd_nondist.sh,
# section 266), TMPDIR pinned, Restart=on-failure/30s, StartLimit 600s/3,
# --deterministic --seed 0, fresh work_dir.
#
# Prerequisites (checked, all PASS on 2026-12-06):
#   - loginctl show-user lurui -p Linger = yes
#   - GPU5 free, uuid GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745
#   - /data/lurui/work_dirs/horizon_h2_18e_seed0_20261206 does NOT exist
#
# Run AFTER the main thread's launch order, from any directory (paths are
# absolute; the unit's WorkingDirectory is the h2 snapshot root):
#   bash /data/lurui/source/r4det_h2_20261206/tools/launch_h2_gpu5_20261206.sh
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_h2_20261206
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write_h2.py
WORK_DIR=/data/lurui/work_dirs/horizon_h2_18e_seed0_20261206
GPU5_UUID=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745

# fresh work_dir assertion (never resume into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# snapshot sanity: no .git pointer, launcher present
if [ -e "$SNAPSHOT/.git" ]; then
    echo "REFUSING: snapshot still carries .git" >&2
    exit 1
fi
test -x "$SNAPSHOT/tools/run_arm_systemd_nondist.sh"
test -f "$SNAPSHOT/$CONFIG"

systemd-run --user --unit=h2-18e \
    --property WorkingDirectory="$SNAPSHOT" \
    --property Environment="CUDA_VISIBLE_DEVICES=$GPU5_UUID" \
    --property Environment="TMPDIR=/data/lurui/tmp" \
    --property Environment="OMP_NUM_THREADS=8" \
    --property Restart=on-failure \
    --property RestartSec=30s \
    --property StartLimitIntervalSec=600 \
    --property StartLimitBurst=3 \
    "$SNAPSHOT/tools/run_arm_systemd_nondist.sh" "$CONFIG" "$WORK_DIR"

echo "h2-18e transient unit created; run the post-launch acceptance:"
echo "  systemctl --user status h2-18e"
echo "  cat /proc/\$(systemctl --user show -p MainPID --value h2-18e)/cgroup"
echo "  # expect user@1001.service/app.slice/..."
echo "  nvidia-smi --query-gpu=uuid,memory.used --format=csv | grep $GPU5_UUID"

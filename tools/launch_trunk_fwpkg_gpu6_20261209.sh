#!/usr/bin/env bash
# TRUNK (laca+sgcb+dkp+fw) protective launch on GPU6 — 2026-12-09.
#
# Context: first launch attempt (another session, 05:09 UTC) used the
# dkpdet12e DDP command line and crash-looped 3x on a STRUCTURAL conflict:
# future_write's reentrant checkpoint (_FutureStateCheckpoint.backward,
# rssm_fusion.py:149) runs a second autograd.backward over the shared
# fusion params, which DDP rejects ("marked ready only once").  The fw
# family protocol (fwv1/n3/n3v3, n3v3 prereg §2 / §266 DDP lesson) is
# NON-distributed launch.  This script relaunches with the same runner
# (run_arm_systemd_nondist.sh, copied into this snapshot's tools/).
#
# Prereg: docs/trunk_fwpkg_prereg_20261209.md §5 (unit trunk-fwpkg-gpu6).
# Crashed first attempt preserved at
# /data/lurui/work_dirs/trunk_fwpkg_ddp_crash3x_20261209 (evidence).
#
# Protocol caveat vs prereg §2 ("inherits dkpdet anchor protocol"): the
# launcher differs (nondist vs torch.distributed.launch/pytorch) because
# DDP cannot coexist with the fw reentrant checkpoint; both are single
# process, seed0/deterministic/18e/bs2/GA6/interval1 unchanged.  Recorded
# in the training record.
set -euo pipefail

SNAPSHOT=/data/lurui/source/r4det_n3v4_20261206
CONFIG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py
WORK_DIR=/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209
GPU6_UUID=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2

# fresh work_dir assertion (never launch into a foreign run)
if [ -e "$WORK_DIR" ]; then
    echo "REFUSING: $WORK_DIR already exists" >&2
    exit 1
fi
# snapshot sanity: no .git pointer, runner+config in place, BN wrapper present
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

systemd-run --user --unit=trunk-fwpkg-gpu6 \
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

echo "trunk-fwpkg-gpu6 transient unit created; run post-launch acceptance:"
echo "  systemctl --user status trunk-fwpkg-gpu6"
echo "  cat /proc/\$(systemctl --user show -p MainPID --value trunk-fwpkg-gpu6)/cgroup"
echo "  nvidia-smi --query-gpu=uuid,memory.used --format=csv | grep $GPU6_UUID"

# [SUPERSEDED 2026-11-22] This 6e warm-start screening design was REJECTED by
# the user (false-negative bias of warm-start for geometric head changes: the
# head is bound to the anchor-geometry keypoint input, and 6e tail-LR cannot
# re-adapt). The arm now runs FRESH 18e: see
# configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py
# and docs/sgcb_decodedkp18e_prereg_20261122.md. The aborted launch (ep1[150],
# 2026-11-22 03:47-04:01 UTC) is kept as evidence in its work_dir; this config
# is NOT to be relaunched.
# §230 decoded-kp isolation arm: SGCB keypoint geometry ONLY (ws6e, GPU7).
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py (v1, verbatim).
#
# ISOLATED VARIABLE (single-variable contract): sgcb.keypoints
#   'center_4corners_4mids' -> 'decoded_4corners_4mids'
# The 8 non-centre BEV keypoint offsets come from the decoded footprint
# (w, l, yaw clamped to anchor +-max_delta_size / +-max_delta_yaw) instead
# of the anchor constant mode table; the centre still follows the decoded
# centre exactly as in v1. NOTHING else from the v2 head is taken: no cand
# channel, no decoupled residual, no distill_init, no gate_bias change --
# the three failed v2 predecessors (S211 / S212-ws / S217) bundled all of
# those with the decoded keypoints, so this arm is the isolation test of
# the keypoint repair alone inside the LACA+SGCB symbiotic framework
# (S229.2 interaction +1.68).
#
# Judgement context (docs/sgcb_decodedkp_ws6e_prereg_20261122.md):
# paired baseline = S209 probe re-read on arm epoch_16 = 46.7876
# (Overall_3D_moderate, unified protocol). Pass gate: 6e all-6-val-point
# equal-weight mean >= 47.0876 (+0.30). If this arm merely shifts the
# baseline, the decoded-kp line is CLOSED at final review (no further
# morphologies).
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

import os

# ---- the ONE model change ---------------------------------------------------
# mmcv merges this fragment recursively into the base config; the sgcb
# fragment must carry EXACTLY the keypoints key so every other v1 sgcb
# field (hidden_dims, max_delta_*, loss weights, detach_ctx, chunking) is
# inherited verbatim (asserted post-merge by
# me_rssm/sgcb/test_decoded_kp.py::test_dkp7_ws6e_config_contract).
model = dict(
    pts_bbox_head=dict(
        sgcb=dict(
            keypoints='decoded_4corners_4mids'),
    ),
)

# ---- warm start from the paired anchor ---------------------------------------
# epoch_16 of the laca_sgcb 12e GPU4 run (the S209 paired anchor; the probe
# re-read on this exact weight set gives the 46.7876 baseline).
load_from = '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth'
resume_from = None

# ---- 6-epoch screening schedule ----------------------------------------------
# runner.max_epochs 6 (LR horizon stays the 18e cosine of the base on
# purpose, matching the 12e-run convention: LR at ep k stays comparable
# across arms; the prereg gate reads all 6 val points equal-weight).
runner = dict(max_epochs=6)

# ---- single-GPU effective batch (explicit restatement) ------------------------
# bs2 x GA6 = 12, matching the three-GPU mainline bs2 x GA2 x 3.
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
)
optimizer_config = dict(cumulative_iters=6)

# ---- contract assertions (fail fast at config parse time) ---------------------
_sgcb_frag = model['pts_bbox_head']['sgcb']
assert set(_sgcb_frag.keys()) == {'keypoints'}, (
    'isolation violation: the sgcb fragment must override ONLY keypoints, '
    f'got {sorted(_sgcb_frag.keys())}')
assert _sgcb_frag['keypoints'] == 'decoded_4corners_4mids'
assert load_from == '/data/lurui/work_dirs/' \
    'sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth'
assert runner['max_epochs'] == 6
assert optimizer_config['cumulative_iters'] == 6
assert data['samples_per_gpu'] == 2
assert data['workers_per_gpu'] == 4

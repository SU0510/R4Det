# §230 decoded-kp isolation arm: SGCB keypoint geometry ONLY (fresh 18e, GPU7).
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py (v1, verbatim).
#
# DESIGN CHANGE (2026-11-22, user ruling): the originally planned 6e
# warm-start screening was REJECTED for a false-negative bias -- a geometric
# head change rebinds the head's keypoint geometry input, and a 6e tail-LR
# window on warm-start weights cannot re-adapt (S212-ws's "shift" reading is
# unreliable for geometry changes). This arm therefore trains FRESH for the
# full 18 epochs, exactly the protocol family of the two v1 anchor runs
# (S207 window 46.3990 / S225.3 repro window 45.1484).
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
# (S229.2 interaction +1.6752).
#
# Zero-semantic infrastructure (both previously disclosed):
# * optimizer hook NaNGuardCumulativeOptimizerHook (me_rssm/nan_guard):
#   bit-identical to GradientCumulativeOptimizerHook on finite steps;
#   skips-and-logs non-finite steps instead of poisoning the run.
# * checkpoint_config interval=1 (save-before-val; GPU7 has a val-window
#   SIGKILL history; interval=2 loses the odd epochs' weights).
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb',
                               'me_rssm.nan_guard'])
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

# ---- FRESH training: no load_from override -----------------------------------
# Deliberately NOT set here: the base chain's load_from (official
# pretrained_tj4d.pth) applies, identical to both v1 anchor runs; no
# epoch_16.pth warm start (that design was rejected, see header).
# resume_from stays None; the watchdog owns --resume-from restarts.

# ---- full 18-epoch schedule (base horizon, explicit) --------------------------
runner = dict(max_epochs=18)

# ---- single-GPU effective batch (explicit restatement) ------------------------
# bs2 x GA6 = 12, matching the three-GPU mainline bs2 x GA2 x 3 and both
# v1 anchor runs.
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
)
optimizer_config = dict(
    type='NaNGuardCumulativeOptimizerHook',
    cumulative_iters=6,
)

# ---- per-epoch checkpoints (save-before-val guard) ----------------------------
checkpoint_config = dict(interval=1)

# ---- contract assertions (fail fast at config parse time) ---------------------
_sgcb_frag = model['pts_bbox_head']['sgcb']
assert set(_sgcb_frag.keys()) == {'keypoints'}, (
    'isolation violation: the sgcb fragment must override ONLY keypoints, '
    f'got {sorted(_sgcb_frag.keys())}')
assert _sgcb_frag['keypoints'] == 'decoded_4corners_4mids'
assert runner['max_epochs'] == 18
assert optimizer_config['type'] == 'NaNGuardCumulativeOptimizerHook'
assert optimizer_config['cumulative_iters'] == 6
assert checkpoint_config['interval'] == 1
assert data['samples_per_gpu'] == 2
assert data['workers_per_gpu'] == 4
# fresh-18e arm must not define its own warm start (post-merge check in
# the CPU smoke asserts the merged load_from is the base pretrained_tj4d)
assert 'load_from' not in globals() and 'resume_from' not in globals(), (
    'fresh-18e arm must not override load_from/resume_from')

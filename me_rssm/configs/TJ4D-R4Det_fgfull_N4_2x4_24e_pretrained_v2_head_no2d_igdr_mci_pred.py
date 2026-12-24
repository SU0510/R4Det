# MCI-Pred arm: MCI-v2 + next_frame_predictor.
#
# Hypothesis (me_rssm/sanity §107 probe on MCI-v2 ep16): MCI-v2's next-frame
# prior cal_r2 = 0.3689, BELOW mainline 0.4917 and far below v2 ep8 0.7937.
# The prior is dead for next-frame prediction because MCI lacks
# next_frame_predictor supervision. The gated readout g_r conditions on
# current-frame |innovation| (94.6% common-mode, §68.9e) — no future-
# predictive content. Adding next_frame_predictor gives the prior a direct
# "forecast e_{t+1}" signal, which should make p(z|h) carry usable temporal
# information that the readout gate can then exploit.
#
# Single-variable test: base = MCI-v2 (TJ4D-..._mci.py, which already has
# the Xavier init fix for innovation_mag_conv at mci_rssm.py:390). The ONLY
# structural addition is use_next_frame_predictor=True. No KL balancing,
# no per-cell free-bits (would confound — those are BalancedPredictive's
# variables, tested separately in the v1/v2 screen).
#
# Dreamer V3 LR x KL coordination (official danijar/dreamerv3, configs.yaml):
#   opt: {lr: 4e-5, schedule: const, warmup: 1000, anneal: 0}
#   loss_scales: {dyn: 1.0, rep: 0.1}, free_nats: 1.0
# Dreamer ramps LR (1000-step linear warmup), NOT KL. KL is constant-full
# from step 0. v2 attempted "KL constant-full from ep0" (correct in spirit)
# but never added the LR warmup — the LR x KL coordination was still wrong.
# This config adds BOTH: KL constant-full from ep0 (matches Dreamer) + LR
# linear warmup 1000 iters (Dreamer's exact "warmup: 1000" pattern). R4Det
# base has warmup=None; overriding to warmup='linear', warmup_iters=1000.
#
# pred_weight=3.0 matches v2 (the value that made the predictor learn in v2;
# v1's pred_weight=1.0 left stat_pred_loss at ~0.001 without moving the
# prior).
#
# 24e matched MCI-v2 for direct AP comparison. Single seed 0.
# G2 gate (§107 probe at ep8/ep16): next_frame prior cal_r2 >= 0.70.

import os
import sys

try:
    _cfg_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _cfg_dir = os.path.join(os.getcwd(), 'me_rssm', 'configs')
_repo_root = os.path.abspath(os.path.join(_cfg_dir, '..', '..'))
if not os.path.isdir(os.path.join(_repo_root, 'me_rssm')):
    _p = os.getcwd()
    for _ in range(5):
        if os.path.isdir(os.path.join(_p, 'me_rssm')):
            _repo_root = _p
            break
        _p = os.path.dirname(_p)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import me_rssm  # noqa: E402,F401

_base_ = (
    './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_mci.py'
)

custom_imports = dict(imports=[
    'mmdet3d',
    'mmdet3d.core.hook.kl_scale_scheduler',
    'me_rssm',
])

model = dict(
    temporal_fusion=dict(
        use_next_frame_predictor=True,
        pred_weight=3.0,
    ),
)

# Dreamer V3 coordination: KL constant-full from ep0 (no KL ramp).
# start_epoch=end_epoch=0 => compute_kl_scale returns end_value=1.0 for
# every epoch (epoch >= end_epoch(0) at ep0 already). This overrides the
# base's ep0-10 ramp.
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=0,
        start_value=1.0,
        end_value=1.0,
    ),
]

# Dreamer V3 coordination: LR linear warmup 1000 iters (Dreamer's exact
# "warmup: 1000" pattern). Base has warmup=None; overriding to
# warmup='linear', warmup_iters=1000, warmup_ratio=1e-5 (start at near-zero,
# ramp to base lr over 1000 iters). Cosine decay unchanged.
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=1e-5,
    min_lr_ratio=1e-5,
)

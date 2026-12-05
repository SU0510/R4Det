# ObsDropPredictiveRSSMFusion: observation dropping + KL balancing +
# innovation-target next-frame prediction.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py
#   (the no2d_igdr stack, ConcatConvFusion + MotionAlignedRSSMFusion)
#
# Preregistration: docs/drop_pred_screen_prereg_20261025.md
#
# Bundle over the mainline temporal_fusion (section 107 diagnosis:
# the prior is not load-bearing because the posterior always sees e_t):
#   1. Observation dropping: p=0.25 per (sample, frame), training only.
#      Dropped samples run through the prior; the task losses still
#      apply on dropped frames. Eval never drops.
#   2. KL balancing: L_dyn = KL(sg(q)||p)*1.0 + L_rep = KL(q||sg(p))*0.1,
#      per-element free bits 0.5 nat (mainline kl_raw ~0.4-0.6, so the
#      floor sits at the centre of the measured distribution instead of
#      clamping 99.5% of elements like the mainline 1.0).
#   3. Innovation prediction: g(h_t, mu_p) -> e_{t+1} - sg(e_t),
#      smooth_l1, pred_weight=1.0. Removes the ~82% sample-independent
#      common mode from the regression target (104.37.5).
#
# NO KLScaleSchedulerHook: kl_scale stays 1.0 from step 1. Section
# 107.9: with L_dyn stop-grad the ramp's rationale is void, and the
# ramp pushed prior learning into the LR-decay phase.
#
# 12e mechanism screen on single GPU 4 (bs2 x GA2, effective batch 4).
# AP is NOT comparable with the 3-GPU mainline; the judge is the
# section-107 probe (prior vs persistence on next_frame) at fixed
# checkpoints.

import me_rssm  # noqa: E402,F401  (registers ObsDropPredictiveRSSMFusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py'

_dim_ = 256

model = dict(
    temporal_fusion=dict(
        type='ObsDropPredictiveRSSMFusion',
        in_channels=_dim_,
        out_channels=_dim_,
        kernel_size=3,
        latent_dim=_dim_,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.5,
        min_std=0.1,
        init_std=0.2,
        obs_drop_prob=0.25,
        beta_dyn=1.0,
        beta_rep=0.1,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=1,          # explicit: match the mainline default
)

# ---- 12e schedule (screening, not full 24e) ----
max_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)

# Override the base KLScaleSchedulerHook: kl_scale is constant 1.0.
# (mmcv list values replace the base list entirely.)
custom_hooks = []

# checkpoint every epoch (probe needs ep4/ep8/ep12 weights)
checkpoint_config = dict(interval=1)

# §116 restart lesson: single-card screen + concurrent 3-GPU runs can
# exhaust DataLoader IPC workers; 1 worker is not the data bottleneck.
data = dict(workers_per_gpu=1)
